"""Standing calibration: measure angles from the person's own neutral posture.

The worker stands straight for a few seconds. From that we learn
  * how the camera is tilted (so "upright" really reads 0 degrees),
  * where their head naturally sits (neck neutral),
  * what a relaxed wrist reads.
Only joint coordinates are used, and nothing is saved to disk.
"""
from dataclasses import dataclass

import numpy as np

from . import reba_rules as rr
from . import skeleton as sk

DELAY_S = 5.0        # time to step back into view
DURATION_S = 3.0     # time to hold still
MIN_FRAMES = 12
MAX_WOBBLE_DEG = 8.0
MAX_TILT_DEG = 35.0
MAX_NECK_DEG = 55.0


class CalibrationError(ValueError):
    pass


@dataclass
class Calibration:
    rotation: np.ndarray          # 3x3, applied to joints
    neck_neutral_deg: float
    wrist_offset_deg: np.ndarray  # [right, left]
    tilt_deg: float               # how far "upright" was off before correction

    def apply(self, joints):
        """Correct joints shaped [..., 15, 3]."""
        return (np.asarray(joints) @ self.rotation.T).astype(np.float32)


def calibrate(joints, wrists):
    """joints [N,15,3] of someone standing straight; wrists [N,2] degrees."""
    joints = np.asarray(joints, dtype=np.float64)
    if len(joints) < MIN_FRAMES:
        raise CalibrationError("I couldn't see you well enough. Keep your head and "
                               "hips in view, then try again.")
    trunk = joints[:, sk.NECK] - joints[:, sk.MID_HIP]
    trunk /= np.linalg.norm(trunk, axis=1, keepdims=True)
    mean = trunk.mean(0)
    mean /= np.linalg.norm(mean)
    wobble = np.degrees(np.arccos(np.clip(trunk @ mean, -1, 1)))
    if np.percentile(wobble, 90) > MAX_WOBBLE_DEG:
        raise CalibrationError("You moved during calibration. Hold still and try again.")
    tilt = float(np.degrees(np.arccos(np.clip(mean[1], -1, 1))))
    if tilt > MAX_TILT_DEG:
        raise CalibrationError(f"That looked {tilt:.0f}° from upright. Stand straight, "
                               "with the camera roughly level.")
    rotation = sk._rotation_to_y(mean)
    angles = rr.joint_angles(joints @ rotation.T, neck_neutral_deg=0.0)
    neck = float(np.median(angles.neck_flexion))
    if abs(neck) > MAX_NECK_DEG:
        raise CalibrationError("Look straight ahead and try again.")

    wrists = np.asarray(wrists, dtype=np.float64)
    offset = np.zeros(2)
    for side in range(2):
        seen = wrists[:, side][~np.isnan(wrists[:, side])]
        offset[side] = np.clip(np.median(seen), 0, 30) if len(seen) else 10.0
    return Calibration(rotation, neck, offset, tilt)


class CalibrationSession:
    """Collects frames: first a countdown, then the hold-still period.

    seated=True is for table work: the hips may be hidden, in which case the
    back is assumed upright and only the head and wrists are calibrated.
    """

    def __init__(self, now, delay=DELAY_S, duration=DURATION_S, seated=False):
        self.start, self.end = now + delay, now + delay + duration
        self.seated = seated
        self.joints, self.wrists, self.hips_seen = [], [], []

    def message(self, now):
        if now < self.start:
            action = ("sit upright and look ahead" if self.seated
                      else "step back and stand straight")
            return f"Calibration: {action}… {self.start - now:.0f} s"
        return f"Calibration: hold still… {max(self.end - now, 0):.0f} s"

    def add(self, now, result):
        """Feed one PoseResult. Returns True once the session is over."""
        usable = (result.joints is not None and "head" not in result.hidden
                  and (self.seated or "hips" not in result.hidden))
        if self.start <= now < self.end and usable:
            self.joints.append(result.joints)
            self.hips_seen.append("hips" not in result.hidden)
            wrists = result.wrist_angles
            self.wrists.append(wrists if wrists is not None else [np.nan, np.nan])
        return now >= self.end

    def finish(self):
        """Return a Calibration, or raise CalibrationError."""
        joints = np.array(self.joints).reshape(-1, sk.NUM_JOINTS, 3)
        if self.seated and len(joints) and np.mean(self.hips_seen) < 0.8:
            joints = sk.assume_upright_trunk(joints)
        return calibrate(joints, np.array(self.wrists).reshape(-1, 2))
