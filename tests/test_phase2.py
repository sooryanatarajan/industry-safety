"""Colours, advice, shift report and the guided demo."""
import numpy as np
import pytest

from src import demo, shift_engine as se
from src import skeleton as sk
from src.advice import FIX, OK, WATCH, tips
from src.cp3d_loader import DATA_DIR, load_subject
from src.inference import assess
from src.pose_extractor import LEVEL_COLOURS, UNSEEN_COLOUR, draw_skeleton
from src.report import ExposureTracker, anonymise, build_report, worst_station


def window(joints, n=30):
    return np.repeat(sk.normalize(joints)[None], n, axis=0)


# ---------------------------------------------------------------- colours
def test_part_colours_follow_the_posture(pose):
    fine = assess(window(pose()))["parts"]
    assert set(fine.values()) == {OK}
    bent = assess(window(pose(trunk=75, upper_arm=130, elbow=20, knee=80, neck=35)))["parts"]
    assert bent["trunk"] == FIX and bent["right arm"] == FIX and bent["legs"] == FIX
    assert bent["neck"] >= WATCH


def test_no_limb_is_red_when_the_overall_posture_is_low(pose):
    r = assess(window(pose(upper_arm=80)))     # arms out: upper arm scores high alone
    assert r["tier"] == 0 and max(r["parts"].values()) <= WATCH


def test_unseen_parts_have_no_colour_and_rula_has_no_legs(pose):
    parts = assess(window(pose()), "rula", hidden=("left arm", "head"))["parts"]
    assert parts["left arm"] is None and parts["neck"] is None and parts["legs"] is None


def test_skeleton_bones_are_drawn_in_their_risk_colour():
    pts = np.array([[100 + 10 * i, 50 + 20 * i] for i in range(15)], dtype=float)
    pts[sk.MID_HIP], pts[sk.NECK] = [100, 400], [100, 100]
    levels = {"trunk": FIX, "neck": OK, "right arm": WATCH, "left arm": None, "legs": OK}
    img = draw_skeleton(np.zeros((480, 640, 3), np.uint8), pts, levels, hidden=("left arm",))
    assert tuple(img[250, 100]) == LEVEL_COLOURS[FIX]            # trunk, midway
    mid = ((pts[sk.NECK] + pts[sk.L_SHO]) / 2).astype(int)
    assert tuple(img[mid[1], mid[0]]) == UNSEEN_COLOUR


# ---------------------------------------------------------------- advice
def angles(**kw):
    base = dict(trunk_flexion=0, neck_flexion=0, arm_elevation=10, trunk_twist=0,
                knee_flexion=10, wrist_bend=0)
    return {**base, **kw}


def test_advice_is_specific_and_ordered():
    out = tips(angles(trunk_flexion=80, arm_elevation=120, neck_flexion=30), load_kg=15)
    keys = [k for k, _ in out]
    assert len(out) == 3 and keys[0] in ("trunk_bend", "arms_high", "load_heavy")
    assert "80°" in dict(tips(angles(trunk_flexion=80)))["trunk_bend"]


def test_good_posture_gets_no_advice_and_hidden_parts_are_skipped():
    assert tips(angles()) == []
    assert "neck_down" not in dict(tips(angles(neck_flexion=40), hidden=("head",)))
    assert tips(angles(trunk_flexion=80), trunk_known=False) == []
    assert "kneel" not in dict(tips(angles(knee_flexion=90), scorer="rula"))


# ---------------------------------------------------------------- report
def sample_exposure():
    ex = ExposureTracker()
    for _ in range(40):
        ex.record("B", "S1", 0.5, 3, 12, ["trunk_bend", "load_heavy"])
    for _ in range(40):
        ex.record("B", "S4", 0.5, 0, 2, [])
    return ex


def entry(event, **kw):
    return {"timestamp": "2026-12-11T10:00:00+00:00", "event": event, "use_case": "B",
            "station": "S1", "worker": "W1", "actor": "W1", "details": "", **kw}


def test_report_points_at_the_worst_station_with_fixes():
    uc = se.USE_CASES["B"]
    state = se.ShiftState(uc)
    html = build_report(uc, sample_exposure(), [entry("alert_RED")], state, {"Unrotated": 691})
    assert "Look at S1 Wheel &amp; Tyre Fit first" in html
    assert "hoist" in html and "waist height" in html
    assert worst_station(sample_exposure().stations("B")) == "S1"
    assert "20 s" in html  # 40 samples of 0.5 s per station


def test_report_escapes_text_and_names_no_workers():
    uc = se.USE_CASES["B"]
    nasty = entry("alert_response", details="<script>alert(1)</script> W1 was told W2")
    html = build_report(uc, ExposureTracker(), [nasty, entry("worker_discomfort")],
                        se.ShiftState(uc), {})
    assert "<script>alert" not in html and "&lt;script&gt;" in html
    assert "W1" not in html and "W2" not in html
    assert anonymise("W3→S2") == "a worker→S2"


def test_report_with_no_data_says_so():
    uc = se.USE_CASES["A"]
    state = se.ShiftState(uc)
    html = build_report(uc, ExposureTracker(), [], state, {})
    assert "nothing to compare" in html
    state.station_strain[:] = [10, 80, 5, 5]
    assert "S2 Top-Shelf Put-Away" in build_report(uc, ExposureTracker(), [], state, {})


# ---------------------------------------------------------------- demo
@pytest.mark.parametrize("key", "ABC")
def test_demo_script_timing(key):
    steps = demo.script(se.USE_CASES[key])
    assert 80 <= demo.total_seconds(steps) <= 130
    assert demo.step_at(steps, 0)[0] == 0
    assert demo.step_at(steps, steps[0].seconds)[0] == 1
    assert demo.step_at(steps, demo.total_seconds(steps)) == (None, None)


@pytest.mark.skipif(not DATA_DIR.exists(), reason="CP3D not present")
@pytest.mark.parametrize("key", "ABC")
def test_demo_tells_the_story_it_claims(key):
    """Play the whole script through the real scoring and LED rules."""
    from src.pose_extractor import RollingBuffer
    uc = se.USE_CASES[key]
    clips = {n: x for n, (x, _) in load_subject(demo.DEMO_SUBJECT).items()}
    tower = se.LedTower(se.SiteLimits(high_hold_s=demo.HOLD_HIGH_S,
                                      very_high_hold_s=demo.HOLD_VERY_HIGH_S))
    now, seen = 0.0, {}
    for step in demo.script(uc):
        clip, frame, buf = clips[step.action], demo.best_start(clips[step.action], step, uc), RollingBuffer()
        states = []
        for _ in range(int(step.seconds * demo.TICKS_PER_SECOND)):
            for _ in range(demo.FRAMES_PER_TICK):
                buf.push(clip[frame % len(clip)])
                frame += 1
            r = assess(buf.window(), uc.scorer, step.load_kg, step.coupling, step.activity)
            reading = se.SensorReading(temp_c=step.temp, rh_pct=step.rh, lux=step.lux,
                                       ir_flame=step.flame,
                                       discomfort=step.title == "Worker presses Discomfort")
            now += 1 / demo.TICKS_PER_SECOND
            states.append(tower.update(now, r["tier"], reading).state)
        seen[step.title] = states
    assert set(seen["Normal work"]) == {"GREEN"}
    assert seen["Heavy work"][-1] in ("AMBER", "RED")
    assert seen["Hot workshop"][-1] == "AMBER"
    assert seen["Worker presses Discomfort"][-1] == "AMBER"
    assert seen["Rotation, with supervisor approval"][-1] == "GREEN"
    assert seen["Very high risk"][-1] == "RED"
    assert seen["Experimental flame input"][-1] == "RED"
    assert seen["Done"][-1] == "GREEN"
