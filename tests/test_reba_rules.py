import numpy as np
import pytest

from src import reba_rules as rr
from src import skeleton as sk


def test_table_shapes_and_known_cells():
    assert rr.REBA_TABLE_A.shape == (5, 3, 4)
    assert rr.REBA_TABLE_B.shape == (6, 2, 3)
    assert rr.REBA_TABLE_C.shape == (12, 12)
    assert rr.REBA_TABLE_A[0, 0, 0] == 1 and rr.REBA_TABLE_A[4, 2, 3] == 9
    assert rr.REBA_TABLE_B[5, 1, 2] == 9
    assert rr.REBA_TABLE_C[0, 0] == 1 and rr.REBA_TABLE_C[11, 11] == 12
    assert rr.REBA_TABLE_C[5, 3] == 7


@pytest.mark.parametrize("table", [rr.REBA_TABLE_A, rr.REBA_TABLE_B, rr.REBA_TABLE_C,
                                   rr.RULA_TABLE_C])
def test_tables_never_decrease_when_posture_worsens(table):
    # Along the last axis (and rows of table C) a worse input never scores lower.
    assert (np.diff(table, axis=-1) >= 0).all()
    assert (np.diff(table, axis=0) >= 0).all()


@pytest.mark.parametrize("flex,score", [(0, 1), (12, 2), (-12, 2), (40, 3), (-30, 3), (75, 4)])
def test_trunk_bands(flex, score):
    assert rr.reba_trunk_score(flex) == score


@pytest.mark.parametrize("elev,score", [(10, 1), (30, 2), (70, 3), (130, 4)])
def test_upper_arm_bands(elev, score):
    assert rr.reba_upper_arm_score(elev) == score


def test_load_and_coupling_bands():
    assert [rr.reba_load_score(k) for k in (0, 7, 15)] == [0, 1, 2]
    assert rr.reba_load_score(15, shock=True) == 3
    assert rr.COUPLING["unacceptable"] == 3


def test_synthetic_angles_are_recovered(pose):
    a = rr.joint_angles(pose(trunk=45, upper_arm=60, elbow=80, knee=50, neck=30))
    assert a.trunk_flexion == pytest.approx(45, abs=1)
    assert a.neck_flexion == pytest.approx(30, abs=1)
    assert a.upper_arm_elevation == pytest.approx([60, 60], abs=1)
    assert a.elbow_flexion == pytest.approx([80, 80], abs=1)
    assert a.knee_flexion == pytest.approx([50, 50], abs=1)
    assert not a.upper_arm_extension.any()


def test_neutral_standing_is_minimum(pose):
    r = rr.score_reba(pose())
    assert r["score"] == 1
    assert rr.reba_tier(r["score"]) == 0


def test_awkward_posture_scores_high_and_modifiers_raise_it(pose):
    bad = pose(trunk=75, upper_arm=130, elbow=20, knee=80, neck=35)
    base = rr.score_reba(bad)["score"]
    loaded = rr.score_reba(bad, load_kg=15, coupling="poor", activity=2)["score"]
    assert base >= 8
    assert loaded > base
    assert loaded <= 15


def test_worst_side_wins(pose):
    j = pose()
    one_arm_up = j.copy()
    raised = pose(upper_arm=130, elbow=20)
    for i in (sk.L_ELB, sk.L_WRI):
        one_arm_up[i] = raised[i]
    r = rr.score_reba(one_arm_up)
    assert r["upper_arm"][1] > r["upper_arm"][0]
    assert r["score_b"] > rr.score_reba(j)["score_b"]


def test_scores_do_not_depend_on_which_way_the_worker_faces(pose):
    j = pose(trunk=40, upper_arm=70, knee=40, twist=30)
    th = np.radians(137)
    yaw = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
    assert rr.score_reba(j)["score"] == rr.score_reba(j @ yaw.T + 5.0)["score"]


def test_batched_matches_single(pose):
    poses = np.stack([pose(), pose(trunk=50), pose(upper_arm=100, knee=70)])
    batched = rr.score_reba(poses)["score"]
    assert list(batched) == [rr.score_reba(p)["score"] for p in poses]


def test_reba_tier_edges():
    assert list(rr.reba_tier([1, 3, 4, 7, 8, 10, 11, 15])) == [0, 0, 1, 1, 2, 2, 3, 3]


def test_rula_tables_and_scoring(pose):
    assert rr.RULA_TABLE_A.shape == (6, 3, 4, 2)
    assert rr.RULA_TABLE_B.shape == (6, 6, 2)
    good = rr.score_rula(pose(), static_or_repeated=False)["score"]
    bent = rr.score_rula(pose(trunk=30, upper_arm=70, elbow=20, neck=35),
                         wrist_flexion=25, load_kg=3)["score"]
    assert 1 <= good <= 2
    assert bent >= 5
    assert list(rr.rula_tier([1, 3, 5, 7])) == [0, 1, 2, 3]


def test_normalize_roots_hip_and_scales_torso(pose):
    n = sk.normalize(pose(trunk=30) * 421.0 + 1000.0)
    assert np.allclose(n[sk.MID_HIP], 0, atol=1e-5)
    assert np.linalg.norm(n[sk.NECK]) == pytest.approx(1.0, abs=1e-5)
