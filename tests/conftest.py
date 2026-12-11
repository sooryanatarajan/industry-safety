import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import skeleton as sk  # noqa: E402


def make_pose(trunk=0.0, upper_arm=0.0, elbow=80.0, knee=0.0, neck=0.0, twist=0.0):
    """Synthetic Y-up pose facing +X (so the person's right is +Z). Degrees."""
    def sag(deg_from_up):  # unit vector in the X-Y (sagittal) plane
        r = np.radians(deg_from_up)
        return np.array([np.sin(r), np.cos(r), 0.0])

    j = np.zeros((15, 3))
    right = np.array([0.0, 0.0, 1.0])
    j[sk.NECK] = sag(trunk) * 1.0
    t = np.radians(twist)
    sho_right = np.array([np.sin(t), 0.0, np.cos(t)])
    from src.reba_rules import NECK_NEUTRAL_DEG
    j[sk.NOSE] = j[sk.NECK] + 0.45 * sag(trunk + neck + NECK_NEUTRAL_DEG)
    for side, sho, elb, wri, hip, kn, ank in (
            (1, sk.R_SHO, sk.R_ELB, sk.R_WRI, sk.R_HIP, sk.R_KNEE, sk.R_ANK),
            (-1, sk.L_SHO, sk.L_ELB, sk.L_WRI, sk.L_HIP, sk.L_KNEE, sk.L_ANK)):
        j[sho] = j[sk.NECK] + side * 0.35 * sho_right
        arm_dir = sag(180 + trunk - upper_arm)  # down the trunk, raised forward
        j[elb] = j[sho] + 0.6 * arm_dir
        j[wri] = j[elb] + 0.5 * sag(180 + trunk - upper_arm - elbow)
        j[hip] = side * 0.2 * right
        j[kn] = j[hip] + 0.85 * sag(180 - knee / 2)
        j[ank] = j[kn] + 0.75 * sag(180 + knee / 2)
    return j


@pytest.fixture
def pose():
    return make_pose
