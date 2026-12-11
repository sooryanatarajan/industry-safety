"""OpenCV + MediaPipe pose -> 15-joint rolling 30-frame buffer.

Privacy: frames are processed in memory and dropped. This module has no code
that writes an image or video to disk or sends it anywhere.
"""
import sys
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from . import skeleton as sk

# MediaPipe's nose sits further forward of the shoulders than CP3D's head joint.
MEDIAPIPE_NECK_NEUTRAL_DEG = 25.0
MIN_VISIBILITY = 0.5
RIGHT_COLOUR, LEFT_COLOUR, MID_COLOUR = (255, 140, 0), (0, 170, 255), (235, 235, 235)


class RollingBuffer:
    def __init__(self, size=sk.WINDOW):
        self.frames = deque(maxlen=size)

    def push(self, joints):
        self.frames.append(np.asarray(joints, dtype=np.float32))

    def clear(self):
        self.frames.clear()

    def __len__(self):
        return len(self.frames)

    @property
    def full(self):
        return len(self.frames) == self.frames.maxlen

    def window(self):
        """[T,15,3]; T <= 30."""
        return np.stack(self.frames)


@dataclass
class PoseResult:
    joints: object          # [15,3] normalised canonical, or None
    overlay: np.ndarray     # RGB image with skeleton drawn
    legs_visible: bool = False
    hips_visible: bool = False


def draw_skeleton(image, points):
    """Draw 15 joints given [15,2] pixel coordinates (image is RGB)."""
    pts = np.round(points).astype(int)
    side = lambda i: sk.JOINT_NAMES[i][:2]
    colour = lambda i: (RIGHT_COLOUR if side(i) == "R_" else
                        LEFT_COLOUR if side(i) == "L_" else MID_COLOUR)
    for p, c in sk.BONES:
        cv2.line(image, tuple(pts[p]), tuple(pts[c]), colour(c), 3, cv2.LINE_AA)
    for i, pt in enumerate(pts):
        cv2.circle(image, tuple(pt), 5, colour(i), -1, cv2.LINE_AA)
    return image


def render_skeleton(joints, width=640, height=480, view_deg=55.0):
    """Three-quarter view on a dark canvas (replay mode), so bending is visible."""
    canvas = np.full((height, width, 3), 24, dtype=np.uint8)
    scale = height / 4.6
    hips = joints[sk.R_HIP] - joints[sk.L_HIP]
    # Turn the camera to a fixed angle from the direction the worker faces.
    yaw = np.arctan2(hips[2], hips[0]) - np.pi + np.radians(view_deg)
    x = joints[:, 0] * np.cos(yaw) + joints[:, 2] * np.sin(yaw)
    pts = np.stack([width / 2 + x * scale, height * 0.52 - joints[:, 1] * scale], axis=1)
    return draw_skeleton(canvas, pts)


def _import_mediapipe():
    """Import MediaPipe without letting it pull in TensorFlow.

    MediaPipe only wants TensorFlow for an optional docs decorator and copes
    when it is absent. A globally installed TensorFlow that needs a newer
    protobuf than MediaPipe would otherwise crash the import.
    """
    hide = "tensorflow" not in sys.modules
    if hide:
        sys.modules["tensorflow"] = None   # makes `import tensorflow` fail cleanly
    try:
        import mediapipe
    finally:
        if hide:
            sys.modules.pop("tensorflow", None)
    return mediapipe


class PoseExtractor:
    def __init__(self, model_complexity=1):
        mp = _import_mediapipe()
        self.pose = mp.solutions.pose.Pose(
            static_image_mode=False, model_complexity=model_complexity,
            min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.buffer = RollingBuffer()

    def process(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self.pose.process(rgb)
        if not result.pose_world_landmarks:
            self.buffer.clear()   # never stitch a window across a gap
            return PoseResult(None, rgb)
        world = result.pose_world_landmarks.landmark
        xyz = np.array([[p.x, p.y, p.z] for p in world])
        joints = sk.normalize(sk.mediapipe_to_canonical(xyz))
        self.buffer.push(joints)

        image = result.pose_landmarks.landmark
        h, w = rgb.shape[:2]
        pixels = np.array([[p.x * w, p.y * h, 0.0] for p in image])
        pts = np.stack([(pixels[i[0]] + pixels[i[1]]) / 2 if isinstance(i, tuple)
                        else pixels[i] for i in sk.MEDIAPIPE_INDEX])[:, :2]
        vis = lambda *ids: all(world[i].visibility >= MIN_VISIBILITY for i in ids)
        return PoseResult(joints, draw_skeleton(rgb.copy(), pts),
                          legs_visible=vis(25, 26, 27, 28), hips_visible=vis(23, 24))

    def close(self):
        self.pose.close()
