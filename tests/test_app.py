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
