import numpy as np
import pytest

from src import shift_engine as se
from src.ppo_rotation import ACTIONS, action_mask, greedy_policy


def test_auto_line_training_matrix_is_exact():
    assert se.USE_CASES["B"].training == ((1, 1, 1, 0), (1, 0, 1, 1), (0, 1, 1, 1), (1, 1, 0, 1))


@pytest.mark.parametrize("key", "ABC")
def test_presets_are_consistent(key):
    uc = se.USE_CASES[key]
    assert len(uc.stations) == 4
    assert sorted(uc.home) == [0, 1, 2, 3]
    state = se.ShiftState(uc)
    assert all(state.allowed()[w, h] for w, h in enumerate(uc.home))
    assert uc.scorer == ("rula" if key == "C" else "reba")


def test_warehouse_only_swaps_s1_s4_and_s2_s3():
    state = se.ShiftState(se.USE_CASES["A"])
    for a in ACTIONS[action_mask(state)]:
        for w, s in enumerate(a):
            if s != se.REST:
                home = state.use_case.home[w]
                assert {int(s), home} <= {0, 3} or {int(s), home} <= {1, 2}


@pytest.mark.parametrize("key", "ABC")
def test_unrotated_baseline_is_about_691(key):
    uc = se.USE_CASES[key]
    state = se.ShiftState(uc)
    for _ in range(se.SHIFT_SLOTS):
        state.apply(uc.home)
    assert state.peak == pytest.approx(691.2)
    assert state.station_strain.sum() == pytest.approx(state.cumulative.sum())


def test_cannot_assign_untrained_station():
    state = se.ShiftState(se.USE_CASES["B"])
    with pytest.raises(ValueError):
        state.apply((3, 0, 1, 2))  # W1 is not trained on S4


def test_mask_never_empty_even_when_everything_is_flagged():
    state = se.ShiftState(se.USE_CASES["B"])
    state.blocked[:] = True
    mask = action_mask(state)
    assert mask.sum() == 1
    assert (ACTIONS[mask][0] == se.REST).all()
    assert greedy_policy(state) == (se.REST,) * 4


# ---------------------------------------------------------------- LED rules
def tower():
    return se.LedTower(se.SiteLimits())


def test_green_is_labelled_monitoring_not_safe():
    s = tower().update(0, 0, se.SensorReading())
    assert s.state == "GREEN" and s.notify == []
    assert "NOT" in s.label and "safe" in s.label


@pytest.mark.parametrize("reading", [
    se.SensorReading(temp_c=33), se.SensorReading(rh_pct=90),
    se.SensorReading(lux=100), se.SensorReading(discomfort=True),
    se.SensorReading(temp_c=None),
])
def test_amber_conditions_notify_supervisor_and_station(reading):
    s = tower().update(0, 0, reading)
    assert s.state == "AMBER"
    assert s.notify == ["supervisor_screen", "station_led"]


@pytest.mark.parametrize("reading", [
    se.SensorReading(temp_c=39), se.SensorReading(ir_flame=True),
])
def test_red_conditions_notify_safety_officer(reading):
    s = tower().update(0, 0, reading)
    assert s.state == "RED"
    assert "safety_officer" in s.notify


def test_posture_alerts_need_to_be_held():
    t, r = tower(), se.SensorReading()
    assert t.update(0, 2, r).state == "GREEN"
    assert t.update(29, 2, r).state == "GREEN"
    assert t.update(30, 2, r).state == "AMBER"
    assert t.update(31, 0, r).state == "AMBER"   # too brief to count as recovery
    assert t.update(33, 0, r).state == "GREEN"   # posture recovered: timer resets
    assert t.update(40, 3, r).state == "GREEN"
    assert t.update(50, 3, r).state == "RED"


def test_one_bad_frame_does_not_reset_the_hold_timer():
    t, r = tower(), se.SensorReading()
    for second in range(0, 30, 2):
        t.update(second, 2, r)
    t.update(29, None, r)                        # person lost for a moment
    assert t.update(29.5, 2, r).state == "GREEN"
    assert t.update(30, 2, r).state == "AMBER"


# ---------------------------------------------------------------- audit + approval
@pytest.fixture
def controller(tmp_path):
    audit = se.AuditLog(tmp_path / "audit.jsonl")
    return se.RotationController(se.ShiftState(se.USE_CASES["B"]), greedy_policy, audit)


def events(ctrl):
    return [e["event"] for e in ctrl.audit.entries()]


def test_suggestion_changes_nothing_until_approved(controller):
    controller.suggest()
    assert controller.state.slot == 0 and controller.state.peak == 0
    controller.approve("sup-1")
    assert controller.state.slot == 1 and controller.state.peak > 0
    assert events(controller) == ["rotation_suggested", "rotation_approved"]


def test_reject_keeps_current_placement_and_is_logged(controller):
    controller.suggest()
    controller.reject("sup-1", "short staffed")
    assert controller.state.assignments == [controller.state.use_case.home]
    assert "rotation_rejected" in events(controller)
    assert "short staffed" in controller.audit.entries()[-1]["details"]


def test_cannot_approve_without_suggestion(controller):
    with pytest.raises(RuntimeError):
        controller.approve()


def test_refusal_withdraws_suggestion_and_blocks_the_move(controller):
    controller.suggest()
    controller.worker_refuses(0, 0)
    assert controller.pending is None
    assert "worker_refusal" in events(controller)
    for _ in range(se.SHIFT_SLOTS):
        controller.suggest()
        assert controller.pending[0] != 0
        controller.approve()


def test_discomfort_on_current_station_moves_worker_even_if_rejected(controller):
    controller.worker_discomfort(0, 0)   # W1 is on S1
    controller.suggest()
    controller.reject()
    assert controller.state.assignments[0][0] == se.REST


def test_alerts_and_responses_are_logged(tmp_path):
    audit = se.AuditLog(tmp_path / "a.jsonl")
    mon = se.StationMonitor(se.USE_CASES["B"], "S1", audit)
    mon.update(0, 0, se.SensorReading(discomfort=True))
    mon.update(1, 0, se.SensorReading(discomfort=True))  # unchanged: not re-logged
    mon.acknowledge("sup-1", "spoke with worker")
    mon.update(2, 0, se.SensorReading())
    assert [e["event"] for e in audit.entries()] == [
        "alert_AMBER", "alert_response", "alert_cleared"]
    csv_text = audit.to_csv()
    assert csv_text.splitlines()[0] == ",".join(se.AUDIT_FIELDS)
    assert len(csv_text.strip().splitlines()) == 4


def test_csv_export_neutralises_spreadsheet_formulas(tmp_path):
    audit = se.AuditLog(tmp_path / "a.jsonl")
    audit.log("alert_response", details="=HYPERLINK(1)")
    assert "'=HYPERLINK(1)" in audit.to_csv()


# ---------------------------------------------------------------- body part held in the red zone
def run_parts(tower, seconds, red_parts, tier=1, start=0.0):
    """Feed the tower once a second; return the last status."""
    status = None
    for i in range(seconds + 1):
        status = tower.update(start + i, tier, se.SensorReading(), red_parts)
    return status


def test_a_red_body_part_turns_amber_even_when_the_overall_score_is_medium():
    tower = se.LedTower(se.SiteLimits(red_part_hold_s=10))
    assert run_parts(tower, 9, ["trunk"]).state == "GREEN"          # not long enough yet
    status = tower.update(10, 1, se.SensorReading(), ["trunk"])
    assert status.state == "AMBER"
    assert status.reasons == ["Trunk held in the red zone ≥ 10 s"]
    assert "supervisor_screen" in status.notify and "safety_officer" not in status.notify


def test_default_hold_is_ten_seconds_for_now():
    assert se.SiteLimits().red_part_hold_s == 10.0
    assert all(uc.limits.red_part_hold_s == 10.0 for uc in se.USE_CASES.values())


def test_a_brief_dip_keeps_the_timer_but_a_real_break_resets_it():
    tower = se.LedTower(se.SiteLimits(red_part_hold_s=10, recovery_s=1.5))
    run_parts(tower, 8, ["trunk"])                                  # t=0..8 red
    tower.update(9, 1, se.SensorReading(), [])                      # one second out: forgiven
    assert tower.update(10, 1, se.SensorReading(), ["trunk"]).state == "AMBER"
    tower = se.LedTower(se.SiteLimits(red_part_hold_s=10, recovery_s=1.5))
    run_parts(tower, 8, ["trunk"])
    for t in (9, 10, 11):                                           # stands up for 3 s
        tower.update(t, 1, se.SensorReading(), [])
    assert tower.update(12, 1, se.SensorReading(), ["trunk"]).state == "GREEN"   # restarted


def test_each_body_part_is_timed_separately_and_named():
    tower = se.LedTower(se.SiteLimits(red_part_hold_s=5))
    run_parts(tower, 5, ["trunk", "right arm"])
    status = tower.update(6, 1, se.SensorReading(), ["trunk", "right arm"])
    assert status.reasons == ["Right arm held in the red zone ≥ 5 s",
                              "Trunk held in the red zone ≥ 5 s"]
    for t in (7, 8, 9):                                             # arm comes down
        status = tower.update(t, 1, se.SensorReading(), ["trunk"])
    assert status.reasons == ["Trunk held in the red zone ≥ 5 s"]


def test_no_red_parts_means_no_alert_and_the_old_signature_still_works():
    tower = se.LedTower()
    assert run_parts(tower, 60, []).state == "GREEN"
    assert tower.update(61, 0, se.SensorReading()).state == "GREEN"


def test_the_alert_is_logged_for_the_safety_committee(tmp_path):
    audit = se.AuditLog(tmp_path / "a.jsonl")
    mon = se.StationMonitor(se.USE_CASES["B"], "S1", audit, se.SiteLimits(red_part_hold_s=3))
    for t in range(5):
        mon.update(t, 1, se.SensorReading(), "W1", ["trunk"])
    entries = audit.entries()
    assert entries[-1]["event"] == "alert_AMBER"
    assert "Trunk held in the red zone" in entries[-1]["details"]
