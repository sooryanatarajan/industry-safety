import numpy as np
import pytest

from src import skeleton as sk
from src.inference import assess
from src.pose_extractor import PoseExtractor, RollingBuffer, render_skeleton


def test_mediapipe_mapping_puts_joints_in_the_right_places():
    lm = np.zeros((33, 3))
    lm[0] = [0, -0.7, 0]                       # nose (MediaPipe y points down)
    lm[11], lm[12] = [0.2, -0.5, 0], [-0.2, -0.5, 0]
    lm[23], lm[24] = [0.1, 0, 0], [-0.1, 0, 0]
    lm[28] = [-0.1, 0.8, 0]                    # right ankle
    j = sk.mediapipe_to_canonical(lm)
    assert j.shape == (15, 3)
    assert np.allclose(j[sk.NECK], [0, 0.5, 0])
    assert np.allclose(j[sk.MID_HIP], [0, 0, 0])
    assert j[sk.NOSE, 1] > j[sk.NECK, 1] > j[sk.MID_HIP, 1] > j[sk.R_ANK, 1]
    assert j[sk.R_SHO, 0] < 0 < j[sk.L_SHO, 0]


def test_rolling_buffer_keeps_last_30(pose):
    buf = RollingBuffer()
    for i in range(45):
        buf.push(np.full((15, 3), i))
    assert buf.full and len(buf) == 30
    assert buf.window()[0, 0, 0] == 15 and buf.window()[-1, 0, 0] == 44


def test_blank_frame_has_no_person_and_clears_buffer():
    ex = PoseExtractor()
    ex.buffer.push(np.zeros((15, 3)))
    result = ex.process(np.zeros((480, 640, 3), dtype=np.uint8))
    ex.close()
    assert result.joints is None
    assert len(ex.buffer) == 0
    assert result.overlay.shape == (480, 640, 3)


@pytest.mark.parametrize("scorer", ["reba", "rula"])
def test_assess_reports_score_and_torque(pose, scorer):
    upright = np.repeat(sk.normalize(pose())[None], 30, axis=0)
    bent = np.repeat(sk.normalize(pose(trunk=75, upper_arm=100, neck=35))[None], 30, axis=0)
    a, b = assess(upright, scorer), assess(bent, scorer)
    assert b["score"] > a["score"] and b["torque_nm"] > a["torque_nm"]
    assert render_skeleton(bent[-1]).shape == (480, 640, 3)
