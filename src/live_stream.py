"""Smooth live video for the dashboard.

A background thread reads the camera and runs pose tracking as fast as it can.
The annotated frames go straight to the browser as an MJPEG stream, so the video
does not wait for the dashboard to redraw.

Privacy: only the newest frame is held, in memory. The server listens on
127.0.0.1 only, each stream has an unguessable address, and the camera is
released if the dashboard stops asking for results.
"""
import secrets
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

from .calibration import CalibrationError, CalibrationSession
from .inference import assess
from .pose_extractor import draw_skeleton

IDLE_TIMEOUT_S = 20.0      # camera is released if the dashboard stops polling this long
IDLE_MESSAGE = "Camera released because the dashboard stopped watching."
MAX_WIDTH = 640          # larger frames are shrunk: faster, same pose quality
JPEG_QUALITY = 75


def open_webcam(index=0):
    """Open the camera asking for 640x480 at 30 fps."""
    # DirectShow starts faster on Windows and honours the MJPG request.
    capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not capture.isOpened():
        capture.release()
        capture = cv2.VideoCapture(index)
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    capture.set(cv2.CAP_PROP_FPS, 30)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # newest frame, not a backlog
    return capture


@dataclass
class Snapshot:
    result: object = None    # latest PoseResult, or None before the first frame
    window: object = None    # [T,15,3] joints, or None if nobody is visible
    fps: float = 0.0
    error: str = None


class LiveStream:
    def __init__(self, capture, extractor_factory, is_file=False,
                 idle_timeout=IDLE_TIMEOUT_S):
        self._capture = capture
        self._factory = extractor_factory
        self._idle_timeout = idle_timeout
        # A video file is played at its own speed rather than as fast as possible.
        source_fps = capture.get(cv2.CAP_PROP_FPS) if is_file else 0
        self._frame_gap = 1.0 / source_fps if source_fps and source_fps > 0 else 0.0
        self._cond = threading.Condition()
        self._snapshot = Snapshot()
        self._jpeg, self._seq = None, 0
        self._stop = threading.Event()
        self._last_poll = time.monotonic()
        # How to score for the colours on the video; set by the dashboard.
        self.scoring = None
        self._calibrating = None        # CalibrationSession while one is running
        self._calibration_outcome = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        extractor, error = None, None
        try:
            extractor = self._factory()
            self._last_poll = time.monotonic()
            fps, previous = 0.0, None
            while not self._stop.is_set():
                started = time.monotonic()
                if started - self._last_poll > self._idle_timeout:
                    error = IDLE_MESSAGE
                    break
                ok, frame = self._capture.read()
                if not ok:
                    error = "Video ended or camera disconnected."
                    break
                h, w = frame.shape[:2]
                if w > MAX_WIDTH:
                    frame = cv2.resize(frame, (MAX_WIDTH, round(h * MAX_WIDTH / w)))
                result = extractor.process(frame)
                window = extractor.buffer.window() if result.joints is not None else None
                overlay = self._coloured_overlay(result, window)
                ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR),
                                       [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                now = time.monotonic()
                if previous is not None:
                    instant = 1.0 / max(now - previous, 1e-6)
                    fps = instant if not fps else 0.9 * fps + 0.1 * instant
                previous = now
                with self._cond:
                    self._snapshot = Snapshot(result, window, fps)
                    self._collect_calibration(now, result)
                    if ok:
                        self._jpeg, self._seq = jpg.tobytes(), self._seq + 1
                    self._cond.notify_all()
                if self._frame_gap:
                    self._stop.wait(max(0.0, self._frame_gap - (time.monotonic() - started)))
        except Exception as exc:  # surface it on the dashboard, not just the console
            error = f"Camera processing failed: {exc}"
        finally:
            self._capture.release()
            if extractor is not None:
                extractor.close()
            with self._cond:
                self._snapshot.error = error
                self._jpeg = None
                self._stop.set()
                self._cond.notify_all()

    def _coloured_overlay(self, result, window):
        """Skeleton coloured by the risk of each body part, if scoring is set."""
        scoring = self.scoring
        if not scoring or window is None or result.points is None:
            return result.overlay
        scoring = dict(scoring)
        use_wrists = scoring.pop("use_wrists", True)
        try:
            scored = assess(window, **scoring, hidden=result.hidden, webcam=True,
                            wrist_angles=result.wrist_angles if use_wrists else None)
        except Exception:
            return result.overlay
        levels = scored["parts"] if scored else {"trunk": None}
        return draw_skeleton(result.frame_rgb.copy(), result.points, levels, result.hidden)

    def _collect_calibration(self, now, result):
        session = self._calibrating
        if session is None or not session.add(now, result):
            return
        self._calibrating = None
        try:
            self._calibration_outcome = (session.finish(), None)
        except CalibrationError as exc:
            self._calibration_outcome = (None, str(exc))

    def start_calibration(self, **timing):
        with self._cond:
            self._calibration_outcome = None
            self._calibrating = CalibrationSession(time.monotonic(), **timing)

    def calibration_message(self):
        """Countdown text while calibrating, else None."""
        with self._cond:
            session = self._calibrating
        return session.message(time.monotonic()) if session else None

    def take_calibration(self):
        """(Calibration, None) or (None, reason) once, after a session ends."""
        with self._cond:
            outcome, self._calibration_outcome = self._calibration_outcome, None
        return outcome

    def snapshot(self):
        """Latest pose result. Calling this also keeps the camera alive."""
        self._last_poll = time.monotonic()
        with self._cond:
            return self._snapshot

    def frames(self):
        """Yield each new JPEG until the stream stops. Slow readers skip frames."""
        seen = 0
        while not self._stop.is_set():
            with self._cond:
                self._cond.wait_for(lambda: self._seq != seen or self._stop.is_set(), 1.0)
                jpeg, changed = self._jpeg, self._seq != seen
                seen = self._seq
            if changed and jpeg is not None:
                yield jpeg

    @property
    def running(self):
        return self._thread.is_alive()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5)


class StreamServer:
    """Serves registered LiveStreams to the browser on this machine."""

    def __init__(self):
        streams = self._streams = {}

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                stream = streams.get(self.path.lstrip("/"))
                if stream is None:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    for jpeg in stream.frames():
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n"
                                         b"Content-Length: %d\r\n\r\n" % len(jpeg))
                        self.wfile.write(jpeg + b"\r\n")
                except OSError:
                    pass  # the browser closed the connection

            def log_message(self, *args):
                pass

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._httpd.daemon_threads = True
        threading.Thread(target=self._httpd.serve_forever, daemon=True).start()

    def register(self, stream):
        """Return the private URL for this stream."""
        token = secrets.token_urlsafe(16)
        self._streams[token] = stream
        return f"http://127.0.0.1:{self._httpd.server_address[1]}/{token}"

    def unregister(self, url):
        self._streams.pop(url.rsplit("/", 1)[-1], None)

    def close(self):
        self._httpd.shutdown()
        self._httpd.server_close()
