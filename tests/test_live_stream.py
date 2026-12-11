"""Uses a fake camera: no real webcam is opened."""
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from src.live_stream import LiveStream, StreamServer
from src.pose_extractor import PoseResult, RollingBuffer


class FakeCamera:
    def __init__(self, frames=10 ** 9):
        self.left, self.released = frames, False

    def get(self, prop):
        return 0

    def read(self):
        time.sleep(1 / 60)
        self.left -= 1
        return self.left >= 0, np.zeros((720, 1280, 3), dtype=np.uint8)

    def release(self):
        self.released = True


class FakeExtractor:
    def __init__(self):
        self.buffer = RollingBuffer()
        self.closed = False

    def process(self, frame):
        joints = np.zeros((15, 3))
        self.buffer.push(joints)
        return PoseResult(joints, frame[..., ::-1].copy(), True, True)

    def close(self):
        self.closed = True


def wait_until(condition, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.02)
    return False


def test_runs_much_faster_than_the_dashboard_redraws():
    camera = FakeCamera()
    stream = LiveStream(camera, FakeExtractor)
    assert wait_until(lambda: stream.snapshot().window is not None
                      and len(stream.snapshot().window) == 30)
    assert stream.snapshot().fps > 15
    stream.stop()
    assert camera.released and not stream.running


def test_server_streams_jpegs_only_at_the_private_address():
    server, stream = StreamServer(), LiveStream(FakeCamera(), FakeExtractor)
    url = server.register(stream)
    assert url.startswith("http://127.0.0.1:")
    with urllib.request.urlopen(url, timeout=5) as response:
        assert "multipart/x-mixed-replace" in response.headers["Content-Type"]
        data = response.read(20000)
    assert b"--frame" in data and b"\xff\xd8" in data  # JPEG start marker
    with pytest.raises(urllib.error.HTTPError):
        urllib.request.urlopen(url.rsplit("/", 1)[0] + "/guess", timeout=5)
    server.unregister(url)
    with pytest.raises(urllib.error.HTTPError):
        urllib.request.urlopen(url, timeout=5)
    stream.stop()
    server.close()


def test_camera_is_released_when_nobody_is_watching():
    camera = FakeCamera()
    stream = LiveStream(camera, FakeExtractor, idle_timeout=0.3)
    assert wait_until(lambda: not stream.running)
    assert camera.released
    assert "released" in stream.snapshot().error


def test_end_of_video_is_reported():
    stream = LiveStream(FakeCamera(frames=5), FakeExtractor)
    assert wait_until(lambda: not stream.running)
    assert "ended" in stream.snapshot().error
