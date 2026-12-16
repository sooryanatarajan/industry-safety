"""Runs app.py headlessly with Streamlit's test harness."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src import shift_engine as se

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture
def app(tmp_path):
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["audit"] = se.AuditLog(tmp_path / "audit.jsonl")
    at.session_state["light_cal"] = None        # ignore any calibration saved on this machine
    at.run()
    assert not at.exception, at.exception
    return at


def click(at, label):
    next(b for b in at.button if b.label.startswith(label)).click().run()
    assert not at.exception, at.exception


def events(at):
    return [e["event"] for e in at.session_state["audit"].entries()]


@pytest.mark.parametrize("key", ["A", "B", "C"])
def test_every_use_case_renders(app, key):
    app.selectbox(key="use_case").set_value(key).run()
    assert not app.exception
    assert se.USE_CASES[key].name in app.title[0].value


def test_suggest_approve_reject(app):
    click(app, "Get suggestion")
    ctrl = app.session_state["controllers"]["B"]
    assert ctrl.pending is not None and ctrl.state.slot == 0
    click(app, "✅ Approve")
    assert app.session_state["controllers"]["B"].state.slot == 1
    click(app, "Get suggestion")
    click(app, "❌ Reject")
    assert {"rotation_suggested", "rotation_approved", "rotation_rejected"} <= set(events(app))


def test_discomfort_button_raises_amber_and_blocks_station(app):
    click(app, "✋ Discomfort")
    assert "worker_discomfort" in events(app)
    assert "alert_AMBER" in events(app)
    assert app.session_state["controllers"]["B"].state.blocked[0, 0]


def test_flame_simulator_raises_red(app):
    app.toggle[0].set_value(True).run()
    assert not app.exception
    assert "alert_RED" in events(app)


def test_demo_replay_produces_a_score(app):
    click(app, "Start monitoring")
    labels = {m.label: m.value for m in app.metric}
    assert labels["REBA score"] != "—"
    assert "Nm" in labels["L5/S1 torque (estimate)"]


def test_guided_demo_uses_its_own_log_and_restores_the_real_one(app, tmp_path):
    real = app.session_state["audit"]
    click(app, "▶ Guided demo")
    demo = app.session_state["demo"]
    assert demo is not None and demo["idx"] == 0
    assert app.session_state["audit"] is not real          # demo records stay separate
    assert app.session_state["source_state"]["kind"] == "Demo replay (CP3D skeleton)"
    assert app.sidebar.button[0].label.startswith("⏹")
    click(app, "⏹ Stop demo")
    click(app, "Leave demo")
    assert app.session_state["demo"] is None
    assert app.session_state["audit"] is real


def test_monitoring_records_exposure_for_the_report(app):
    click(app, "Start monitoring")
    html = app.session_state["exposure"]
    assert html.stations("B")                              # exposure was recorded


# ---------------------------------------------------------------- real sensor pod
class StubPod:
    """Stands in for the ESP32 so the dashboard can be tested without hardware."""
    error = None

    def __init__(self, temp=26.0, rh=50.0, raw=1500, alive=True, dark=None):
        from src.sensor_pod import PodReading
        self.value = PodReading(temp, rh, raw, 0.2, dark)
        self.alive, self.presses = alive, 0

    def reading(self):
        return self.value

    def connected(self):
        return self.alive

    def take_presses(self, include_waves=False):
        n, self.presses = self.presses, 0
        return n


@pytest.fixture
def pod_app(app, monkeypatch):
    from src import sensor_pod as sp
    stub = StubPod()
    monkeypatch.setattr(sp, "list_ports", lambda: [("COM9", "USB Serial (test)")])
    monkeypatch.setattr(sp, "get", lambda port: stub if port == "COM9" else None)
    monkeypatch.setattr(sp, "connect", lambda port: stub)
    app.radio[0].set_value("Real pod (ESP32 over USB)").run()
    assert not app.exception, app.exception
    click(app, "Connect")
    app.stub = stub
    return app


def tiles(at):
    return " ".join(m.value for m in at.markdown if "Sensors:" in m.value)


def test_big_tiles_show_each_reading_and_its_status(pod_app):
    pod_app.stub.value.temp_c, pod_app.stub.value.rh_pct = 40.0, 80.0
    pod_app.run()
    text = tiles(pod_app)
    assert "Sensors: ESP32 pod" in text
    assert "Critical (limit 38 °C)" in text                      # temperature past the limit
    assert "Above the 75% limit" in text                         # humidity past the limit
    pod_app.stub.value.temp_c, pod_app.stub.value.rh_pct = 24.0, 50.0
    pod_app.run()
    assert tiles(pod_app).count("Within limits") == 2


def test_tiles_also_show_the_simulated_sliders(app):
    assert "Sensors: simulated" in tiles(app) and "Within limits" in tiles(app)


def test_pod_readings_drive_the_tower(pod_app):
    pod_app.stub.value.temp_c = 40.0                        # past the critical limit
    pod_app.run()
    assert "alert_RED" in events(pod_app)
    assert any("Critical heat 40.0" in e["details"] for e in pod_app.session_state["audit"].entries())


def test_pod_without_light_calibration_uses_the_slider_and_says_so(pod_app):
    text = " ".join(c.value for c in pod_app.caption)
    assert "not calibrated" in text


def test_digital_light_board_alerts_only_when_too_dark(pod_app):
    pod_app.stub.value.light_raw, pod_app.stub.value.dark = None, False
    pod_app.run()
    assert pod_app.session_state["monitors"][("B", 0)].last_state == "GREEN"   # bright: no alert
    text = " ".join(c.value for c in pod_app.caption)
    assert "not calibrated" not in text
    assert "Bright enough" in tiles(pod_app)
    pod_app.stub.value.dark = True
    pod_app.run()
    assert any("Light too dark" in e["details"] for e in pod_app.session_state["audit"].entries())


def test_unplugged_pod_is_flagged_not_trusted(pod_app):
    pod_app.stub.alive = False
    pod_app.run()
    text = " ".join(w.value for w in pod_app.warning)
    assert "not responding" in text
    assert tiles(pod_app).count("No reading") == 3             # all three: nothing is trusted
    assert any("Sensor reading unavailable" in e["details"]
               for e in pod_app.session_state["audit"].entries())


def test_pod_button_press_is_a_logged_discomfort(pod_app):
    pod_app.stub.presses = 1
    pod_app.run()
    assert "worker_discomfort" in events(pod_app)
    assert pod_app.session_state["controllers"]["B"].state.blocked[0, 0]


def test_supervisor_can_raise_and_clear_a_manual_red(app):
    click(app, "🚨 Supervisor: raise RED")
    assert {"manual_red_raised", "alert_RED"} <= set(events(app))
    click(app, "Clear manual RED")
    assert "manual_red_cleared" in events(app)
