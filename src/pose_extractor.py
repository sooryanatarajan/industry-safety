"""OpenCV + MediaPipe pose -> 15-joint rolling 30-frame buffer.

Privacy: frames are processed in memory and dropped. This module has no code
that writes an image or video to disk or sends it anywhere.
"""
import sys
import time
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from . import skeleton as sk
from .advice import BONE_PART, FIX, OK, WATCH
from .smoothing import OneEuroFilter

# MediaPipe's nose sits further forward of the shoulders than CP3D's head joint.
MEDIAPIPE_NECK_NEUTRAL_DEG = 25.0
MIN_VISIBILITY = 0.5
MIN_HAND_VISIBILITY = 0.6
# MediaPipe landmarks that must be seen for each body part to be scored.
BODY_PARTS = {
    "head": (0,),
    "right arm": (14, 16),
    "left arm": (13, 15),
    "hips": (23, 24),
    "legs": (25, 26, 27, 28),
}
# (elbow, wrist, pinky, index) for the right then the left hand.
HANDS = ((14, 16, 18, 20), (13, 15, 17, 19))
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
    hidden: tuple = ()          # names from BODY_PARTS that cannot be seen
    frame_rgb: object = None    # the plain frame, so it can be redrawn with colours
    points: object = None       # [15,2] pixel positions of the joints
    wrist_angles: object = None  # [right, left] degrees; NaN if hand unseen


LEVEL_COLOURS = {OK: (60, 200, 90), WATCH: (250, 170, 0), FIX: (235, 60, 60)}
UNSEEN_COLOUR = (120, 120, 120)


def draw_skeleton(image, points, levels=None, hidden=()):
    """Draw 15 joints given [15,2] pixel coordinates (image is RGB).

    With `levels` (body part -> 0 green / 1 amber / 2 red) each bone is coloured
    by the risk of its body part. Parts the camera cannot see are drawn grey.
    """
    pts = np.round(points).astype(int)
    side = lambda i: sk.JOINT_NAMES[i][:2]
    plain = lambda i: (RIGHT_COLOUR if side(i) == "R_" else
                       LEFT_COLOUR if side(i) == "L_" else MID_COLOUR)
    joint_colour = {}
    for p, c in sk.BONES:
        part = BONE_PART[(p, c)]
        if levels is None:
            colour = plain(c)
        elif part in hidden or levels.get(part) is None:
            colour = UNSEEN_COLOUR
        else:
            colour = LEVEL_COLOURS[levels[part]]
        thin = levels is not None and colour == UNSEEN_COLOUR
        cv2.line(image, tuple(pts[p]), tuple(pts[c]), colour, 2 if thin else 5, cv2.LINE_AA)
        joint_colour[c] = colour
    for i, pt in enumerate(pts):
        cv2.circle(image, tuple(pt), 5, joint_colour.get(i, MID_COLOUR), -1, cv2.LINE_AA)
        cv2.circle(image, tuple(pt), 6, (20, 20, 20), 1, cv2.LINE_AA)
    return image


def render_skeleton(joints, width=640, height=480, view_deg=55.0, levels=None):
    """Three-quarter view on a dark canvas (replay mode), so bending is visible."""
    canvas = np.full((height, width, 3), 24, dtype=np.uint8)
    scale = height / 4.6
    hips = joints[sk.R_HIP] - joints[sk.L_HIP]
    # Turn the camera to a fixed angle from the direction the worker faces.
    yaw = np.arctan2(hips[2], hips[0]) - np.pi + np.radians(view_deg)
    x = joints[:, 0] * np.cos(yaw) + joints[:, 2] * np.sin(yaw)
    pts = np.stack([width / 2 + x * scale, height * 0.52 - joints[:, 1] * scale], axis=1)
    return draw_skeleton(canvas, pts, levels)


def hidden_parts(visibility):
    """Body parts with any required landmark below the visibility threshold."""
    return tuple(name for name, ids in BODY_PARTS.items()
                 if any(visibility[i] < MIN_VISIBILITY for i in ids))


def wrist_bend(xyz, visibility):
    """[right, left] angle between forearm and hand, degrees. NaN if unseen.

    The pose model only gives rough knuckle points, so treat this as approximate.
    It measures total bend and cannot tell flexion from sideways deviation.
    """
    out = np.full(2, np.nan)
    for side, (elbow, wrist, pinky, index) in enumerate(HANDS):
        if min(visibility[i] for i in (elbow, wrist, pinky, index)) < MIN_HAND_VISIBILITY:
            continue
        forearm = xyz[wrist] - xyz[elbow]
        hand = (xyz[pinky] + xyz[index]) / 2 - xyz[wrist]
        norm = np.linalg.norm(forearm) * np.linalg.norm(hand)
        if norm > 1e-8:
            out[side] = np.degrees(np.arccos(np.clip(forearm @ hand / norm, -1, 1)))
    return out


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
        self.world_filter = OneEuroFilter(min_cutoff=1.0, beta=5.0)     # metres
        self.pixel_filter = OneEuroFilter(min_cutoff=1.5, beta=0.01)    # pixels
        self.wrists = deque(maxlen=9)

    def _reset(self):
        """Forget history so nothing is stitched across a gap."""
        self.buffer.clear()
        self.world_filter.reset()
        self.pixel_filter.reset()
        self.wrists.clear()

    def process(self, frame_bgr, timestamp=None):
        t = time.monotonic() if timestamp is None else timestamp
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self.pose.process(rgb)
        if not result.pose_world_landmarks:
            self._reset()
            return PoseResult(None, rgb)
        world = result.pose_world_landmarks.landmark
        visibility = [p.visibility for p in world]
        xyz = self.world_filter(np.array([[p.x, p.y, p.z] for p in world]), t)
        joints = sk.normalize(sk.mediapipe_to_canonical(xyz))
        self.buffer.push(joints)
        self.wrists.append(wrist_bend(xyz, visibility))

        image = result.pose_landmarks.landmark
        h, w = rgb.shape[:2]
        pixels = self.pixel_filter(np.array([[p.x * w, p.y * h] for p in image]), t)
        pts = np.stack([(pixels[i[0]] + pixels[i[1]]) / 2 if isinstance(i, tuple)
                        else pixels[i] for i in sk.MEDIAPIPE_INDEX])
        hidden = hidden_parts(visibility)
        recent = np.array(self.wrists)
        # Median per hand over the frames where that hand was seen.
        wrists = np.array([np.median(c[~np.isnan(c)]) if (~np.isnan(c)).any() else np.nan
                           for c in recent.T])
        return PoseResult(joints, draw_skeleton(rgb.copy(), pts),
                          legs_visible="legs" not in hidden,
                          hips_visible="hips" not in hidden,
                          hidden=hidden, wrist_angles=wrists,
                          frame_rgb=rgb, points=pts)

    def close(self):
        self.pose.close()
