"""Find out what limits the webcam frame rate. Nothing is saved.

    python check_camera.py            (stand in view; close the dashboard first)
    python check_camera.py video.mp4  (test with a video file instead)
"""
import sys
import time

import cv2
import numpy as np

from src.live_stream import open_webcam
from src.pose_extractor import PoseExtractor


def measure_capture(capture, n=60):
    """Return (frames per second, frames) for one way of opening the camera."""
    if not capture.isOpened():
        capture.release()
        return 0.0, []
    for _ in range(10):          # let exposure settle
        capture.read()
    frames, start = [], time.perf_counter()
    for _ in range(n):
        ok, frame = capture.read()
        if ok:
            frames.append(frame)
    fps = len(frames) / (time.perf_counter() - start)
    capture.release()
    return fps, frames


def main():
    if len(sys.argv) > 1:
        ways = {"video file": lambda: cv2.VideoCapture(sys.argv[1])}
    else:
        ways = {"dashboard settings": open_webcam,
                "Windows default": lambda: cv2.VideoCapture(0)}

    results = {}
    for name, opener in ways.items():
        results[name] = measure_capture(opener())
        print(f"Camera alone, {name}: {results[name][0]:.0f} fps", flush=True)

    fps, frames = max(results.values(), key=lambda r: r[0])
    if not frames:
        print("Could not read the camera. Close other apps that use it.")
        return
    brightness = float(np.mean([f.mean() for f in frames]))
    print(f"Picture brightness: {brightness:.0f} / 255")

    extractor = PoseExtractor()
    extractor.process(frames[0])  # first call loads the model
    found, start = 0, time.perf_counter()
    for frame in frames:
        found += extractor.process(frame).joints is not None
    pose_fps = len(frames) / (time.perf_counter() - start)
    extractor.close()
    print(f"Pose tracking alone: {pose_fps:.0f} fps (person found in {found}/{len(frames)} frames)")


if __name__ == "__main__":
    main()
