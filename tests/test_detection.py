"""Smoothing, calibration, hidden body parts and wrist bend."""
import time
from types import SimpleNamespace

import numpy as np
import pytest

from src import reba_rules as rr
from src import skeleton as sk
from src.calibration import CalibrationError, CalibrationSession, calibrate
from src.inference import assess
from src.pose_extractor import PoseExtractor, PoseResult, hidden_parts, wrist_bend
from src.smoothing import OneEuroFilter


def pitch(deg):
    """Rotation about Z: tips the synthetic person (who faces +X) forward."""
    r = np.radians(-deg)
    return np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])


def window(joints, n=30):
    return np.repeat(sk.normalize(joints)[None], n, axis=0)


# ---------------------------------------------------------------- smoothing
def test_filter_cuts_jitter_but_follows_real_movement():
    rng = np.random.default_rng(0)
    f = OneEuroFilter(min_cutoff=1.0, beta=5.0)
    noisy = rng.normal(0, 0.01, 90)
    out = np.array([f(x, i / 30) for i, x in enumerate(noisy)])
    assert out[30:].std() < 0.6 * noisy[30:].std()
    # A real 40 cm movement is reached within half a second.
    out = [f(0.4, 3 + i / 30) for i in range(15)]
    assert out[-1] == pytest.approx(0.4, abs=0.02)


# ---------------------------------------------------------------- calibration
def test_calibration_removes_camera_tilt_and_keeps_real_bending(pose):
    tilt = pitch(15)
    standing = sk.normalize(pose() @ tilt.T)
    assert rr.joint_angles(standing).trunk_flexion == pytest.approx(15, abs=1)
    cal = calibrate(np.repeat(standing[None], 40, axis=0), np.full((40, 2), 8.0))
    assert cal.tilt_deg == pytest.approx(15, abs=1)
    assert cal.wrist_offset_deg == pytest.approx([8, 8])
    fixed = lambda p: rr.joint_angles(cal.apply(sk.normalize(p @ tilt.T)),
                                      cal.neck_neutral_deg)
    assert fixed(pose()).trunk_flexion == pytest.approx(0, abs=1)
    assert fixed(pose()).neck_flexion == pytest.approx(0, abs=1)
    assert fixed(pose(trunk=45)).trunk_flexion == pytest.approx(45, abs=1)


@pytest.mark.parametrize("frames,message", [
    ([0] * 5, "couldn't see"),
    ([0, 30] * 20, "moved"),
    ([60] * 40, "upright"),
])
def test_calibration_rejects_bad_input(pose, frames, message):
    joints = np.array([sk.normalize(pose(trunk=a)) for a in frames])
    with pytest.raises(CalibrationError, match=message):
        calibrate(joints, np.zeros((len(joints), 2)))


def test_calibration_session_only_uses_the_hold_still_period(pose):
    session = CalibrationSession(now=0, delay=5, duration=3)
    moving = PoseResult(sk.normalize(pose(trunk=60)), None)
    still = PoseResult(sk.normalize(pose()), None)
    assert "step back" in session.message(1)
    for i in range(50):                        # countdown: ignored
        assert not session.add(i * 0.1, moving)
    for i in range(29):
        session.add(5 + i * 0.1, still)
    assert session.add(8.0, still)
    assert session.finish().tilt_deg == pytest.approx(0, abs=1)


# ---------------------------------------------------------------- visibility
def test_hidden_parts_follow_landmark_visibility():
    vis = np.ones(33)
    assert hidden_parts(vis) == ()
    vis[13] = 0.1
    vis[27] = 0.2
    assert hidden_parts(vis) == ("left arm", "legs")


def test_hidden_arm_cannot_raise_the_score(pose):
    j = pose()
    raised = pose(upper_arm=140, elbow=20)
    for i in (sk.L_ELB, sk.L_WRI):
        j[i] = raised[i]
    seen = assess(window(j))
    unseen = assess(window(j), hidden=("left arm",))
    assert unseen["score"] < seen["score"]
    assert unseen["score"] == assess(window(pose()))["score"]


def test_reba_gives_no_score_without_hips_but_seated_rula_does(pose):
    assert assess(window(pose(trunk=50)), "reba", hidden=("hips",)) is None
    r = assess(window(pose(trunk=50)), "rula", hidden=("hips",))
    assert r["torque_nm"] is None
    assert r["trunk_flexion"] == pytest.approx(0, abs=1)


# ---------------------------------------------------------------- wrists
def test_wrist_bend_measures_angle_and_skips_unseen_hands():
    xyz = np.zeros((33, 3))
    xyz[14], xyz[16] = [0, 0, 0], [1, 0, 0]               # right forearm along X
    xyz[18] = xyz[20] = [1 + np.cos(np.pi / 6), np.sin(np.pi / 6), 0]   # bent 30°
    vis = np.ones(33)
    vis[15] = 0.0                                          # left hand unseen
    right, left = wrist_bend(xyz, vis)
    assert right == pytest.approx(30, abs=0.1)
    assert np.isnan(left)


@pytest.mark.parametrize("scorer", ["reba", "rula"])
def test_bent_wrists_raise_risk_and_small_noise_does_not(pose, scorer):
    w = window(pose(trunk=30, upper_arm=60, elbow=30, neck=30))
    base = assess(w, scorer)["score"]
    assert assess(w, scorer, wrist_angles=[8.0, np.nan])["score"] == base
    bent = assess(w, scorer, wrist_angles=[60.0, 60.0])
    assert bent["wrist_bend"] == pytest.approx(50)
    assert bent["score"] >= base


# ---------------------------------------------------------------- extractor
def test_extractor_with_a_detected_person():
    """MediaPipe is stubbed so the path with a person in view is exercised."""
    world = np.zeros((33, 3))
    world[0] = [0, -0.7, 0]
    world[11], world[12] = [0.2, -0.5, 0], [-0.2, -0.5, 0]
    world[13], world[14] = [0.25, -0.25, 0], [-0.25, -0.25, 0]
    world[15], world[16] = [0.25, 0.0, 0], [-0.25, 0.0, 0]
    world[17] = world[19] = [0.25, 0.08, 0]
    world[18] = world[20] = [-0.25, 0.08, 0]
    world[23], world[24] = [0.1, 0, 0], [-0.1, 0, 0]
    world[25], world[26] = [0.1, 0.4, 0], [-0.1, 0.4, 0]
    world[27], world[28] = [0.1, 0.8, 0], [-0.1, 0.8, 0]
    marks = lambda pts, legs: SimpleNamespace(landmark=[
        SimpleNamespace(x=p[0], y=p[1], z=p[2],
                        visibility=legs if i >= 25 else 0.99)
        for i, p in enumerate(pts)])
    ex = PoseExtractor()
    real = ex.pose
    ex.pose = SimpleNamespace(
        process=lambda rgb: SimpleNamespace(pose_world_landmarks=marks(world, 0.1),
                                            pose_landmarks=marks(world + 0.5, 0.1)),
        close=real.close)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    for i in range(10):
        r = ex.process(frame, timestamp=i / 30)
    ex.close()
    assert r.joints.shape == (15, 3) and len(ex.buffer) == 10
    assert r.hidden == ("legs",) and r.hips_visible and not r.legs_visible
    assert r.wrist_angles == pytest.approx([0, 0], abs=1)
    assert assess(ex.buffer.window(), hidden=r.hidden,
                  wrist_angles=r.wrist_angles)["score"] <= 3


# ---------------------------------------------------------------- seated work
def seated(pose, **kw):
    return window(pose(**{"upper_arm": 20, "elbow": 80, "knee": 90, **kw}))


def test_misread_backward_neck_does_not_make_plain_sitting_high_risk(pose):
    w = seated(pose, neck=-18)
    assert assess(w, "rula")["tier_name"] == "High"             # exact input: standard RULA
    assert assess(w, "rula", webcam=True)["tier"] <= 1          # uncalibrated webcam
    # Looking down is still picked up.
    down = assess(seated(pose, neck=35, trunk=30), "rula", webcam=True)
    assert down["score"] > assess(seated(pose), "rula", webcam=True)["score"]


def test_seated_calibration_works_with_hips_hidden_behind_a_table(pose):
    j = sk.normalize(pose(neck=-18, upper_arm=20, knee=90))
    session = CalibrationSession(now=0, delay=0, duration=3, seated=True)
    for i in range(30):
        session.add(i * 0.1, PoseResult(j, None, hidden=("hips", "legs")))
    cal = session.finish()
    r = assess(window(pose(neck=-18, upper_arm=20, knee=90)), "rula",
               hidden=("hips", "legs"), calibration=cal, webcam=True)
    assert r["neck_flexion"] == pytest.approx(0, abs=2)
    assert r["tier"] <= 1
