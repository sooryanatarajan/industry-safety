"""ERGOSENSE dashboard.   streamlit run app.py"""
import base64
import time
from collections import deque
from dataclasses import replace

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from src import demo as demo_mod
from src import ppo_rotation as pr
from src import sensor_pod as pod_mod
from src import reba_rules as rr
from src import shift_engine as se
from src.advice import tips
from src.cp3d_loader import DATA_DIR, VAL_SUBJECTS, load_subject
from src.inference import assess, load_network
from src.live_stream import IDLE_MESSAGE, LiveStream, StreamServer, open_webcam
from src.pose_extractor import (MEDIAPIPE_NECK_NEUTRAL_DEG, PoseExtractor,
                                RollingBuffer, render_skeleton)
from src.report import ExposureTracker, build_report

st.set_page_config(page_title="ERGOSENSE", page_icon="🦺", layout="wide")

REPLAY, WEBCAM, VIDEO = "Demo replay (CP3D skeleton)", "Live webcam", "Local video file"
FRAMES_PER_TICK = 3
WORKER_COLOURS = ["#2a78d6", "#1baf7a", "#eda100", "#8250df"]


# ---------------------------------------------------------------- cached resources
@st.cache_resource
def network():
    return load_network()


@st.cache_resource
def ppo(key):
    return pr.load_ppo(key) if pr.model_path(key).exists() else None


@st.cache_resource
def stream_server():
    return StreamServer()


@st.cache_data
def replay_clips(subject):
    return {name: x for name, (x, _) in load_subject(subject).items()}


@st.cache_data
def shift_comparison(key):
    uc = se.USE_CASES[key]
    runs = {"Unrotated": pr.unrotated_policy, "Greedy": pr.greedy_policy}
    if ppo(key) is not None:
        runs["Masked PPO"] = pr.ppo_policy(ppo(key))
    return {name: pr.simulate(uc, p).peak for name, p in runs.items()}


ss = st.session_state
ss.setdefault("audit", se.AuditLog())
ss.setdefault("controllers", {})
ss.setdefault("monitors", {})
ss.setdefault("discomfort", set())     # (use_case, station, worker)
ss.setdefault("source_state", None)
ss.setdefault("calibration", None)
ss.setdefault("exposure", ExposureTracker())
ss.setdefault("history", {})           # (use_case, station) -> recent (time, score, tier)
ss.setdefault("last_tick", None)
ss.setdefault("demo", None)
ss.setdefault("saved", None)           # the real session, kept aside during a demo
ss.setdefault("manual_red", set())     # (use_case, station) where a supervisor raised RED
ss.setdefault("pod_port", None)
ss.setdefault("light_cal", pod_mod.LightCalibration.load())
ss.setdefault("cal_dark", None)
DEMO_LOG = se.AUDIT_PATH.with_name("audit_demo.jsonl")


def controller(key):
    if key not in ss.controllers:
        model = ppo(key)
        policy = pr.ppo_policy(model) if model is not None else pr.greedy_policy
        ss.controllers[key] = se.RotationController(
            se.ShiftState(se.USE_CASES[key]), policy, ss.audit)
    return ss.controllers[key]


def monitor(key, station):
    k = (key, station)
    if k not in ss.monitors:
        ss.monitors[k] = se.StationMonitor(se.USE_CASES[key], f"S{station + 1}", ss.audit)
    return ss.monitors[k]


def close_source():
    s = ss.source_state
    if s and s.get("stream") is not None:
        stream_server().unregister(s["url"])
        s["stream"].stop()
    ss.source_state = None


# ---------------------------------------------------------------- guided demo
def demo_running():
    return ss.demo is not None and not ss.demo["finished"]


def demo_now():
    """(index, step) of the demo step in progress, else (None, None)."""
    if not demo_running():
        return None, None
    return demo_mod.step_at(ss.demo["steps"], time.monotonic() - ss.demo["start"])


def start_demo(key):
    """Run the demo on its own audit log and state, so real records stay clean."""
    close_source()
    ss.saved = {k: ss[k] for k in ("audit", "controllers", "monitors", "discomfort",
                                   "exposure", "history", "calibration", "manual_red")}
    DEMO_LOG.unlink(missing_ok=True)
    ss.audit, ss.controllers, ss.monitors = se.AuditLog(DEMO_LOG), {}, {}
    ss.discomfort, ss.exposure, ss.history = set(), ExposureTracker(), {}
    ss.manual_red = set()
    steps = demo_mod.script(se.USE_CASES[key])
    ss.demo = {"key": key, "steps": steps, "start": time.monotonic(), "idx": None,
               "finished": False}


def leave_demo():
    close_source()
    for k, v in (ss.saved or {}).items():
        ss[k] = v
    ss.saved = ss.demo = None


def enter_demo_step(step):
    """Set up the replay and perform the step's scripted action, once."""
    open_source(REPLAY, demo_mod.DEMO_SUBJECT, step.action, "")
    ss.source_state["frame"] = demo_mod.best_start(
        replay_clips(demo_mod.DEMO_SUBJECT)[step.action], step, uc)
    if step.do == "discomfort":
        ss.discomfort.add((key, station, worker))
        ctrl.worker_discomfort(worker, station)
    elif step.do == "rotation":
        ctrl.suggest()
        ctrl.approve("supervisor (demo)")
        ctrl.clear_flag(worker, station)         # supervisor followed up
        ss.discomfort.discard((key, station, worker))


# ---------------------------------------------------------------- sensor pod
SIMULATED, REAL_POD = "Simulated (sliders)", "Real pod (ESP32 over USB)"


def pod_controls():
    """Port picker and connect button. Returns the connected pod, or None."""
    ports = pod_mod.list_ports()
    if not ports:
        st.sidebar.warning("No USB serial device found. Plug the ESP32 in with a data cable "
                           "and close the Arduino Serial Monitor, then refresh.")
        st.sidebar.button("Refresh ports")
        return None
    description = dict(ports)
    port = st.sidebar.selectbox("Port", list(description),
                                format_func=lambda d: f"{d} — {description[d]}")
    left, right = st.sidebar.columns(2)
    if left.button("Connect", width="stretch"):
        try:
            pod_mod.connect(port)
            ss.pod_port = port
        except Exception as exc:
            st.sidebar.error(f"Could not open {port}: {exc}. Is the Serial Monitor open?")
    if right.button("Disconnect", width="stretch") and ss.pod_port:
        pod_mod.disconnect(ss.pod_port)
        ss.pod_port = None
    return pod_mod.get(ss.pod_port) if ss.pod_port else None


def light_calibration(pod, fallback_lux):
    """Digital LDR board: set the dial. Analog LDR: two marks give approximate lux."""
    reading = pod.reading() if pod else None
    if reading is not None and reading.light_raw is None and reading.dark is not None:
        with st.sidebar.expander("Light sensor (digital LDR board)"):
            st.write(f"Now: **{'too dark' if reading.dark else 'bright enough'}**")
            st.caption(f"Turn the blue dial on the board until its LED flips at the lowest "
                       f"light level you accept (site minimum: {uc.limits.lux_min:g} lux). "
                       "Below that the tower goes AMBER. If it says too dark in a bright "
                       "room, flip DARK_IS_HIGH in the firmware.")
        return fallback_lux
    with st.sidebar.expander("Light sensor calibration (analog LDR)"):
        raw = reading.light_raw if reading else None
        st.caption(f"LDR raw value now: {raw}" if raw is not None else
                   "Connect the pod to set up the light sensor.")
        bright_lux = st.number_input("Lux in the bright spot (phone light-meter app)",
                                     50.0, 5000.0, 500.0, 50.0)
        a, b = st.columns(2)
        if a.button("1. Mark DARK", width="stretch", disabled=raw is None,
                    help="Cover the LDR completely, then press."):
            ss.cal_dark = raw
        if b.button("2. Mark BRIGHT", width="stretch", disabled=raw is None or ss.cal_dark is None,
                    help="Put the LDR in the spot you gave the lux for, then press."):
            cal = pod_mod.LightCalibration(ss.cal_dark, raw, bright_lux)
            if cal.usable:
                ss.light_cal = cal
                cal.save()
                st.toast("Light calibrated ✓")
            else:
                st.error("Dark and bright readings are too close. Cover the sensor fully "
                         "for step 1 and use a clearly brighter spot for step 2.")
        if ss.light_cal:
            st.caption(f"Calibrated: dark {ss.light_cal.dark_raw}, bright "
                       f"{ss.light_cal.bright_raw} = {ss.light_cal.bright_lux:.0f} lux")
        else:
            st.caption("Not calibrated yet. The light value below is used instead.")
        return st.slider("Light used until calibrated (lux)", 0, 1500, fallback_lux, 10)


# ---------------------------------------------------------------- sidebar
st.sidebar.title("🦺 ERGOSENSE")
st.sidebar.caption("Worker-first · video stays on this device · nothing is recorded")

key = st.sidebar.selectbox(
    "Use case", list(se.USE_CASES), key="use_case", disabled=demo_running(),
    format_func=lambda k: f"{k} — {se.USE_CASES[k].name}", index=1)
uc = se.USE_CASES[key]
ctrl = controller(key)

if ss.demo is None:
    if st.sidebar.button("▶ Guided demo (about 2 min)", width="stretch"):
        start_demo(key)
        st.rerun()
elif demo_running():
    if st.sidebar.button("⏹ Stop demo", width="stretch"):
        ss.demo["finished"] = True
        st.rerun()
else:
    st.sidebar.success("Demo finished. Open the Shift report tab.")
    if st.sidebar.button("Leave demo and go back to normal", width="stretch"):
        leave_demo()
        st.rerun()
_, demo_step = demo_now()
locked = demo_step is not None
if locked:
    st.sidebar.caption("Sensors and task settings are set by the demo.")

station = st.sidebar.selectbox(
    "Station being monitored", range(4), key=f"station_{key}",
    format_func=lambda s: f"S{s + 1} {uc.stations[s].name}")
here = [w for w, s in enumerate(ctrl.state.last) if s == station]
worker = st.sidebar.selectbox(
    "Worker at this station", range(4), index=here[0] if here else 0,
    format_func=lambda w: se.WORKERS[w], key=f"worker_{key}_{station}_{ctrl.state.slot}")

st.sidebar.subheader("Sensors")
pick = lambda name, manual: getattr(demo_step, name) if locked else manual
source = st.sidebar.radio("Sensor source", [SIMULATED, REAL_POD], disabled=locked,
                          label_visibility="collapsed")
use_pod = source == REAL_POD and not locked
wave_press = False
if use_pod:
    pod = pod_controls()
    temp, rh = 26.0, 50
    lux = light_calibration(pod, 650)
    wave_press = st.sidebar.checkbox(
        "IR sensor: a hand wave presses Discomfort", False,
        help="Needs the IR obstacle sensor wired and ENABLE_IR set in the firmware.")
else:
    temp = st.sidebar.slider("Temperature (°C)", 10.0, 50.0, pick("temp", 26.0), 0.5,
                             disabled=locked)
    rh = st.sidebar.slider("Relative humidity (%)", 10, 100, pick("rh", 50), disabled=locked)
    lux = st.sidebar.slider("Light (lux)", 0, 1500, pick("lux", 650), 10, disabled=locked)
flame = st.sidebar.toggle("IR flame input (experimental, simulated)", pick("flame", False),
                          disabled=locked)
st.sidebar.caption("Not a fire alarm. Follow site emergency procedures.")

st.sidebar.subheader("Task modifiers")
load_kg = st.sidebar.slider("Load handled (kg)", 0.0, 25.0, pick("load_kg", 0.0), 0.5,
                            disabled=locked)
if uc.scorer == "reba":
    couplings = list(rr.COUPLING)
    coupling = st.sidebar.selectbox("Grip (coupling)", couplings,
                                    index=couplings.index(pick("coupling", "good")),
                                    disabled=locked)
    activity = st.sidebar.slider(
        "REBA activity score", 0, 3, pick("activity", 0), disabled=locked,
        help="+1 static over 1 min, +1 repeated over 4/min, +1 rapid change")
else:
    coupling, activity = "good", 0
use_wrists = st.sidebar.checkbox(
    "Measure wrist bend (approximate)", True,
    help="Estimated from the hand points seen by the webcam. Not available in demo replay.")

with st.sidebar.expander("Site limits (set by safety committee)"):
    d = uc.limits
    limits = se.SiteLimits(
        temp_amber_c=st.number_input("Amber temperature °C", value=d.temp_amber_c, key=f"ta{key}"),
        temp_critical_c=st.number_input("Critical temperature °C", value=d.temp_critical_c, key=f"tc{key}"),
        rh_max_pct=st.number_input("Max humidity %", value=d.rh_max_pct, key=f"rh{key}"),
        lux_min=st.number_input("Min light lux", value=d.lux_min, key=f"lx{key}"),
        high_hold_s=st.number_input("High posture hold (s)", value=d.high_hold_s, key=f"hh{key}"),
        very_high_hold_s=st.number_input("Very high posture hold (s)", value=d.very_high_hold_s, key=f"vh{key}"),
        recovery_s=st.number_input("Recovery before timer resets (s)", value=d.recovery_s, key=f"rc{key}"),
        red_part_hold_s=st.number_input(
            "Body part in red zone, hold (s)", value=d.red_part_hold_s, key=f"rp{key}",
            help="A body part kept red this long turns the tower AMBER, even if the overall "
                 "score is only Medium. Currently 10 s for quick testing; 30 s is the intended value."),
    )
if locked:   # short holds so the demo moves along
    limits = replace(limits, high_hold_s=demo_mod.HOLD_HIGH_S,
                     very_high_hold_s=demo_mod.HOLD_VERY_HIGH_S,
                     red_part_hold_s=float("inf"))     # the guided demo tells its own story
monitor(key, station).tower.limits = limits


# ---------------------------------------------------------------- live station
def open_source(kind, subject, action, path):
    close_source()
    s = {"kind": kind, "stream": None, "url": None, "buffer": RollingBuffer(),
         "frame": 0, "subject": subject, "action": action, "error": None, "path": path}
    if kind != REPLAY:
        capture = open_webcam() if kind == WEBCAM else cv2.VideoCapture(path)
        if not capture.isOpened():
            capture.release()
            s["error"] = ("Could not open the webcam." if kind == WEBCAM
                          else "Could not open that video file.")
        else:
            s["stream"] = LiveStream(capture, PoseExtractor, is_file=kind == VIDEO)
            s["url"] = stream_server().register(s["stream"])
    ss.source_state = s


def next_replay_frame():
    """Advance the demo replay; return the joints window."""
    s = ss.source_state
    clip = replay_clips(s["subject"])[s["action"]]
    for _ in range(FRAMES_PER_TICK):
        s["buffer"].push(clip[s["frame"] % len(clip)])
        s["frame"] += 1
    return s["buffer"].window()


def pose_note(result, scorer):
    if result is None:
        return "Starting the camera…"
    if result.joints is None:
        return "No person detected."
    hidden = result.hidden
    if "hips" in hidden:
        if scorer == "reba":
            return "Can't see your hips, so no score. Move the camera back."
        return "Can't see your hips: your back is assumed upright."
    unseen = [p for p in hidden if p != "legs"]
    notes = []
    if unseen:
        notes.append(f"Can't see your {' or '.join(unseen)}, so not scored.")
    if "legs" in hidden and scorer == "reba":
        notes.append("Legs not visible: scored as neutral.")
    return " ".join(notes) or None


LED_HEX = {"GREEN": "#1a9e4b", "AMBER": "#f2a900", "RED": "#d93025"}


def show_frame(rgb):
    """Inline the frame in the page. st.image would keep copies in a server-side
    file store that the fast refresh evicts before the browser fetches them."""
    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if ok:
        data = base64.b64encode(jpg.tobytes()).decode()
        st.markdown(f"<img src='data:image/jpeg;base64,{data}' style='width:100%;"
                    f"border-radius:8px' alt='pose skeleton'>", unsafe_allow_html=True)


def led_html(status):
    lamps = "".join(
        f"<div style='width:46px;height:46px;border-radius:50%;margin:5px auto;"
        f"background:{LED_HEX[c]};opacity:{1 if status.state == c else 0.15};"
        f"box-shadow:{f'0 0 18px {LED_HEX[c]}' if status.state == c else 'none'}'></div>"
        for c in ("RED", "AMBER", "GREEN"))
    return (f"<div style='display:flex;gap:18px;align-items:center'>"
            f"<div style='background:#1c1c1c;border-radius:14px;padding:8px 12px'>{lamps}</div>"
            f"<div><div style='font-size:1.5rem;font-weight:700;color:{LED_HEX[status.state]}'>"
            f"{status.state}</div><div>{status.label}</div></div></div>")


def sensor_tiles_html(temp_c, rh, lux, too_dark, limits, source):
    """Three big tiles: temperature, humidity, light. Colour follows the site limits."""
    colours = {"ok": LED_HEX["GREEN"], "warn": LED_HEX["AMBER"], "bad": LED_HEX["RED"],
               "none": "#8a8a8a"}

    def tile(label, value, unit, state, note):
        colour = colours[state]
        return (f"<div style='flex:1;min-width:170px;border-left:8px solid {colour};"
                f"background:rgba(128,128,128,0.13);border-radius:10px;padding:10px 16px'>"
                f"<div style='font-size:0.9rem;opacity:0.8'>{label}</div>"
                f"<div style='font-size:2.6rem;font-weight:700;line-height:1.15'>{value}"
                f"<span style='font-size:1.15rem;font-weight:400;opacity:0.8'>{unit}</span></div>"
                f"<div style='font-size:0.95rem;font-weight:600;color:{colour}'>{note}</div></div>")

    if temp_c is None:
        t = tile("Temperature", "—", "", "none", "No reading")
    elif temp_c >= limits.temp_critical_c:
        t = tile("Temperature", f"{temp_c:.0f}", " °C", "bad",
                 f"Critical (limit {limits.temp_critical_c:g} °C)")
    elif temp_c >= limits.temp_amber_c:
        t = tile("Temperature", f"{temp_c:.0f}", " °C", "warn",
                 f"Above the {limits.temp_amber_c:g} °C limit")
    else:
        t = tile("Temperature", f"{temp_c:.0f}", " °C", "ok", "Within limits")

    if rh is None:
        h = tile("Humidity", "—", "", "none", "No reading")
    elif rh > limits.rh_max_pct:
        h = tile("Humidity", f"{rh:.0f}", " %", "warn", f"Above the {limits.rh_max_pct:g}% limit")
    else:
        h = tile("Humidity", f"{rh:.0f}", " %", "ok", "Within limits")

    if too_dark is not None:                       # digital light board: pass or fail
        light = (tile("Light", "Too dark", "", "warn", "Below the level set on the sensor")
                 if too_dark else tile("Light", "OK", "", "ok", "Bright enough"))
    elif lux is None:
        light = tile("Light", "—", "", "none", "No reading")
    elif lux < limits.lux_min:
        light = tile("Light", f"{lux:.0f}", " lux", "warn", f"Below the {limits.lux_min:g} lux minimum")
    else:
        light = tile("Light", f"{lux:.0f}", " lux", "ok", f"Above the {limits.lux_min:g} lux minimum")

    return (f"<div style='font-size:0.85rem;opacity:0.7;margin-bottom:4px'>Sensors: {source}</div>"
            f"<div style='display:flex;gap:12px;flex-wrap:wrap;margin-bottom:10px'>{t}{h}{light}</div>")


LEGEND = ("<div style='font-size:0.85rem;margin-top:4px'>"
          "<span style='color:#3cc85a'>●</span> fine &nbsp; <span style='color:#faaa00'>●</span> watch "
          "&nbsp; <span style='color:#eb3c3c'>●</span> fix &nbsp; <span style='color:#787878'>●</span> not seen"
          "</div>")


def step_demo():
    """Move the demo on when its time is up. Reruns the page on a change."""
    d = ss.demo
    if d is None or d["finished"]:
        return
    elapsed = time.monotonic() - d["start"]
    idx, step = demo_mod.step_at(d["steps"], elapsed)
    if idx != d["idx"]:
        d["idx"] = idx
        if step is None:
            d["finished"] = True
        else:
            enter_demo_step(step)
        st.rerun()
    st.progress(min(elapsed / demo_mod.total_seconds(d["steps"]), 1.0),
                text=f"Demo step {idx + 1} of {len(d['steps'])}: {step.title}")
    st.info(step.text)


def sensor_inputs():
    """(temp, rh, lux, too_dark, note) for this tick, from the sliders or the real pod."""
    if not use_pod:
        return temp, rh, lux, None, None
    pod = pod_mod.get(ss.pod_port) if ss.pod_port else None
    if pod is None:
        return None, None, None, None, "Sensor pod not connected. Pick a port and press Connect."
    reading = pod.reading()
    if reading is None or not pod.connected():
        return None, None, None, None, (pod.error or "Sensor pod not responding. Check the "
                                        "cable and that the firmware is running.")
    digital = reading.light_raw is None and reading.dark is not None
    if digital:
        light, too_dark, note = None, reading.dark, None
    else:
        too_dark = None
        light = ss.light_cal.to_lux(reading.light_raw) if ss.light_cal else lux
        if reading.light_raw is None:
            light = None
        note = (None if ss.light_cal else
                "Light is not calibrated: the sidebar light value is being used.")
    if pod.take_presses(wave_press) and not locked:
        ss.discomfort.add((key, station, worker))
        ctrl.worker_discomfort(worker, station)
        st.toast("Discomfort pressed on the pod. Logged.")
    return reading.temp_c, reading.rh_pct, light, too_dark, note


@st.fragment(run_every=0.5)
def live_panel():
    step_demo()
    s = ss.source_state
    result, image, note, window, snap = None, None, None, None, None
    neck = rr.NECK_NEUTRAL_DEG
    seen = {}                     # what the camera can and cannot see
    if s and not s["error"]:
        if s["kind"] == REPLAY:
            window = next_replay_frame()
        else:
            snap = s["stream"].snapshot()
            if snap.error == IDLE_MESSAGE:
                # The page went quiet (background tab, busy machine) and the camera
                # switched itself off. The user is back, so start it again.
                open_source(s["kind"], s["subject"], s["action"], s["path"])
                st.rerun()
            if snap.error:
                s["error"] = snap.error
                snap = None
            else:
                s["stream"].scoring = dict(
                    scorer=uc.scorer, load_kg=load_kg, coupling=coupling, activity=activity,
                    neck_neutral_deg=MEDIAPIPE_NECK_NEUTRAL_DEG, calibration=ss.calibration,
                    use_wrists=use_wrists)
                note, window = pose_note(snap.result, uc.scorer), snap.window
                neck = MEDIAPIPE_NECK_NEUTRAL_DEG
                if snap.result is not None:
                    seen = {"webcam": True, "hidden": snap.result.hidden,
                            "wrist_angles": snap.result.wrist_angles if use_wrists else None,
                            "calibration": ss.calibration}
                outcome = s["stream"].take_calibration()
                if outcome is not None:
                    calibration, problem = outcome
                    if calibration is not None:
                        ss.calibration = calibration
                        seen["calibration"] = calibration
                        st.toast("Calibrated ✓")
                    else:
                        s["calibration_problem"] = problem
        if window is not None:
            result = assess(window, uc.scorer, load_kg, coupling, activity, neck,
                            network=network(), **seen)
        if s["kind"] == REPLAY and window is not None:
            levels = result["parts"] if result else None
            image = render_skeleton(window[-1], levels=levels)

    advice = []
    now = time.monotonic()
    dt = min(now - ss.last_tick, 1.5) if ss.last_tick is not None else 0.5
    ss.last_tick = now
    if result:
        advice = tips(result, result["load_kg"], uc.scorer, seen.get("hidden", ()),
                      result["torque_nm"] is not None)
        ss.exposure.record(key, f"S{station + 1}", dt, result["tier"], result["score"],
                           [k for k, _ in advice])
        ss.history.setdefault((key, station), deque(maxlen=360)).append(
            (now, result["score"], result["tier"]))

    temp_now, rh_now, lux_now, too_dark, pod_note = sensor_inputs()
    reading = se.SensorReading(
        temp_c=temp_now, rh_pct=rh_now, lux=lux_now, too_dark=too_dark, ir_flame=flame,
        discomfort=any(k == key and st_ == station for k, st_, _ in ss.discomfort),
        manual_red=(key, station) in ss.manual_red)
    mon = monitor(key, station)
    red_parts = [name for name, level in result["parts"].items() if level == 2] if result else []
    status = mon.update(now, result["tier"] if result else None, reading,
                        se.WORKERS[worker], red_parts)

    st.markdown(sensor_tiles_html(
        temp_now, rh_now, lux_now, too_dark, mon.tower.limits,
        "ESP32 pod" if use_pod else "simulated, from the sidebar sliders"),
        unsafe_allow_html=True)

    feed, readout = st.columns([3, 2])
    with feed:
        if snap is not None:
            # Same address on every redraw, so the browser keeps one smooth stream.
            st.markdown(f"<img src='{s['url']}' style='width:100%;border-radius:8px' "
                        f"alt='live video with pose skeleton'>", unsafe_allow_html=True)
            if snap.fps:
                st.caption(f"{snap.fps:.0f} frames per second · " +
                           (f"calibrated (corrected {ss.calibration.tilt_deg:.0f}° of tilt)"
                            if ss.calibration else "not calibrated"))
            countdown = s["stream"].calibration_message()
            if countdown:
                st.info(countdown)
            elif s.get("calibration_problem"):
                st.error(s["calibration_problem"])
        elif image is not None:
            show_frame(image)
        elif s and s["error"]:
            st.error(s["error"])
        else:
            st.info("Press **Start monitoring** to begin. Sensor alerts work without video.")
        if image is not None or snap is not None:
            st.markdown(LEGEND, unsafe_allow_html=True)
        if note:
            st.warning(note)
    with readout:
        st.markdown(f"**Station LED tower — S{station + 1}**")
        st.markdown(led_html(status), unsafe_allow_html=True)
        for reason in status.reasons:
            st.write(f"• {reason}")
        if status.notify:
            st.caption("Notified: " + ", ".join(n.replace("_", " ") for n in status.notify))
        if pod_note:                                       # only problems; tiles show readings
            (st.warning if temp_now is None else st.caption)(pod_note)
        st.divider()
        name = uc.scorer.upper()
        top = 15 if uc.scorer == "reba" else 7
        a, b = st.columns(2)
        a.metric(f"{name} score", f"{result['score']} / {top}" if result else "—")
        b.metric("Risk tier", result["tier_name"] if result else "—")
        c, d_ = st.columns(2)
        has_torque = result is not None and result["torque_nm"] is not None
        c.metric("L5/S1 torque (estimate)",
                 f"{result['torque_nm']:.0f} Nm" if has_torque else "—")
        if uc.scorer == "reba":
            have = result is not None and result["model_score"] is not None
            d_.metric("ST-GCN estimate (no load)",
                      f"{result['model_score']:.1f}" if have else "—")
        if result:
            hidden = seen.get("hidden", ())
            parts = [
                "Trunk —" if "hips" in hidden else f"Trunk {result['trunk_flexion']:.0f}°",
                "neck —" if "head" in hidden else f"neck {result['neck_flexion']:.0f}°",
                "upper arm —" if result["arm_elevation"] is None
                else f"upper arm {result['arm_elevation']:.0f}°",
            ]
            if seen.get("wrist_angles") is not None:
                parts.append(f"wrist {result['wrist_bend']:.0f}°")
            st.caption(" · ".join(parts))
            st.markdown("**What to fix**")
            for _, text in advice:
                st.write(f"• {text}")
            if not advice:
                st.write("• Nothing to fix in this posture.")
            st.caption("General hints from joint angles, not a workstation assessment.")


@st.fragment(run_every=5)      # the chart is heavy to redraw; keep it off the video's back
def timeline_panel():
    history = ss.history.get((key, station))
    if not history or len(history) < 3:
        st.caption("The risk timeline appears once monitoring has started.")
        return
    now = time.monotonic()
    xs = [t - now for t, _, _ in history]
    ys = [score for _, score, _ in history]
    bands = ([(0.5, 3.5), (3.5, 7.5), (7.5, 10.5), (10.5, 15.5)] if uc.scorer == "reba"
             else [(0.5, 2.5), (2.5, 4.5), (4.5, 6.5), (6.5, 7.5)])
    fig = go.Figure()
    for (lo, hi), colour in zip(bands, ("#1a9e4b", "#9ac31c", "#f2a900", "#d93025")):
        fig.add_hrect(y0=lo, y1=hi, fillcolor=colour, opacity=0.16, line_width=0)
    fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color="#2a78d6", width=2),
                    line_shape="hv", showlegend=False)
    fig.update_layout(height=210, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis=dict(title="seconds ago", range=[-180, 0]),
                      yaxis=dict(title=uc.scorer.upper(), range=[0.5, bands[-1][1]]))
    st.plotly_chart(fig, width="stretch")
    risky = sum(1 for _, _, tier in history if tier >= 2) / len(history)
    st.caption(f"{100 * risky:.0f}% of the last {len(history) / 2:.0f} s was at High or Very High risk.")


def station_tab():
    st.subheader(f"{uc.stations[station].name} — {uc.stations[station].demand}")
    if uc.scorer == "rula":
        st.caption("Seated upper-limb RULA mode, with light and heat monitoring.")

    c1, c2, c3, c4 = st.columns([2, 3, 1, 1])
    kind = c1.selectbox("Video source", [REPLAY, WEBCAM, VIDEO])
    subject, action, path = VAL_SUBJECTS[0], None, ""
    have_data = all((DATA_DIR / f"Subject {i}_CVRE_subject{i}_joint_3d.json").exists()
                    for i in VAL_SUBJECTS)
    if kind == REPLAY:
        if have_data:
            a, b = c2.columns([1, 2])
            subject = a.selectbox("Subject", VAL_SUBJECTS)
            actions = sorted(replay_clips(subject))
            default = {"A": "PullingWhileBending", "B": "DrillingWhileBending",
                       "C": "SittingWhileBending"}[key]
            action = b.selectbox("Action", actions, index=actions.index(default), key=f"act_{key}")
        else:
            c2.warning("CP3D files not found in data/CP3D. Use the webcam or a video file.")
    elif kind == VIDEO:
        path = c2.text_input("Path to a video on this computer (read, never copied)")
    if c3.button("Start monitoring", type="primary", width="stretch",
                 disabled=kind == REPLAY and not have_data):
        open_source(kind, subject, action, path.strip().strip('"'))
    if c4.button("Stop", width="stretch"):
        close_source()

    if kind != REPLAY:
        stream = (ss.source_state or {}).get("stream")
        seated = uc.scorer == "rula"
        a, b, c = st.columns([2, 1, 4])
        if a.button(f"📏 Calibrate ({'sit upright' if seated else 'stand straight'})",
                    width="stretch", disabled=stream is None):
            ss.source_state.pop("calibration_problem", None)
            stream.start_calibration(seated=seated)
        if b.button("Reset", width="stretch", disabled=ss.calibration is None):
            ss.calibration = None
            st.rerun()
        c.caption(("Start monitoring, click Calibrate, then sit upright at your table, "
                   "looking straight ahead, arms relaxed." if seated else
                   "Start monitoring, click Calibrate, step back so your whole body shows, "
                   "and stand straight with arms relaxed.") +
                  " Redo it if you or the camera move to a new spot.")

    live_panel()
    st.markdown("**Risk over the last 3 minutes**")
    timeline_panel()

    st.divider()
    st.markdown(f"**Worker controls — {se.WORKERS[worker]} at S{station + 1}**")
    x, y, z = st.columns(3)
    if x.button("✋ Discomfort", width="stretch"):
        ss.discomfort.add((key, station, worker))
        ctrl.worker_discomfort(worker, station)
        st.rerun()
    if y.button("🚫 Not confident at this station / refuse", width="stretch"):
        ctrl.worker_refuses(worker, station)
        st.rerun()
    if z.button("Supervisor: acknowledge alert", width="stretch"):
        monitor(key, station).acknowledge("supervisor")
        st.toast("Response logged")
    st.caption("Pressing either worker button removes this station from your rotation "
               "options until a supervisor has followed up with you. No penalty.")
    m1, m2 = st.columns([1, 2])
    if (key, station) not in ss.manual_red:
        if m1.button("🚨 Supervisor: raise RED", width="stretch"):
            ss.manual_red.add((key, station))
            ss.audit.log("manual_red_raised", key, f"S{station + 1}", actor="supervisor",
                         details="supervisor raised RED by hand")
            st.rerun()
    elif m1.button("Clear manual RED", width="stretch"):
        ss.manual_red.discard((key, station))
        ss.audit.log("manual_red_cleared", key, f"S{station + 1}", actor="supervisor",
                     details="supervisor cleared the manual RED")
        st.rerun()
    m2.caption("For a hazard no sensor can see, such as smoke or a spill. An indication only: "
               "follow site emergency procedures. It never stops or controls machinery.")


# ---------------------------------------------------------------- rotation tab
def rotation_tab():
    state = ctrl.state
    left, right = st.columns([1, 1])
    with left:
        st.markdown("**Training matrix**")
        rows = []
        for w in range(4):
            row = {}
            for s in range(4):
                if state.blocked[w, s]:
                    cell = "✋ flagged"
                elif not uc.training_matrix[w, s]:
                    cell = "— not trained"
                elif not uc.swap_matrix()[w, s]:
                    cell = "✓ trained (no swap)"
                else:
                    cell = "✓ trained"
                row[f"S{s + 1}"] = cell
            rows.append(row)
        st.table(pd.DataFrame(rows, index=se.WORKERS))
        st.caption(" · ".join(f"S{i + 1} {s.name}" for i, s in enumerate(uc.stations)))
        if uc.swap_groups:
            st.caption("Allowed swaps: S1 ↔ S4 and S2 ↔ S3, trained workers only.")
        for w, s in zip(*np.nonzero(state.blocked)):
            if st.button(f"Supervisor: clear flag {se.WORKERS[w]} / S{s + 1} after follow-up",
                         key=f"clear_{key}_{w}_{s}"):
                ctrl.clear_flag(int(w), int(s))
                ss.discomfort.discard((key, int(s), int(w)))
                st.rerun()

    with right:
        st.markdown("**Rotation suggestion** " +
                    ("(Masked PPO)" if ppo(key) is not None else "(greedy fallback)"))
        with st.container(border=True):
            if state.done:
                st.success("Shift complete.")
            else:
                st.write(f"Hour {state.slot + 1} of {se.SHIFT_SLOTS}")
                if ctrl.pending is None:
                    if st.button("Get suggestion", type="primary"):
                        ctrl.suggest()
                        st.rerun()
                else:
                    plan = pd.DataFrame({
                        "Now": ["relief" if s == se.REST else f"S{s + 1}" for s in state.last],
                        "Suggested": ["relief" if s == se.REST else
                                      f"S{s + 1} {uc.stations[s].name}" for s in ctrl.pending],
                    }, index=se.WORKERS)
                    st.table(plan)
                    st.caption("Nothing moves until you approve. Any worker may refuse.")
                    a, b = st.columns(2)
                    if a.button("✅ Approve", width="stretch"):
                        ctrl.approve()
                        st.rerun()
                    if b.button("❌ Reject", width="stretch"):
                        ctrl.reject()
                        st.rerun()
                    who = st.selectbox("A worker refuses their move", range(4),
                                       format_func=lambda w: se.WORKERS[w])
                    if ctrl.pending[who] != se.REST and st.button(
                            f"{se.WORKERS[who]} refuses S{ctrl.pending[who] + 1}"):
                        ctrl.worker_refuses(who, ctrl.pending[who], "refused rotation move")
                        st.rerun()
            if st.button("Start a new shift"):
                del ss.controllers[key]
                ss.discomfort = {d for d in ss.discomfort if d[0] != key}
                st.rerun()

    st.markdown("**Cumulative strain this shift** (simulated units)")
    history = np.array(state.history)
    fig = go.Figure()
    for w in range(4):
        fig.add_scatter(x=list(range(len(history))), y=history[:, w], name=se.WORKERS[w],
                        mode="lines+markers", line=dict(color=WORKER_COLOURS[w], width=2))
    peaks = shift_comparison(key)
    fig.add_hline(y=peaks["Unrotated"], line_dash="dash", line_color="#888",
                  annotation_text=f"unrotated peak {peaks['Unrotated']:.0f}")
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10),
                      xaxis=dict(title="Hour", range=[0, se.SHIFT_SLOTS]),
                      yaxis=dict(title="Strain", range=[0, peaks["Unrotated"] * 1.12]))
    st.plotly_chart(fig, width="stretch")

    st.markdown("**Full-shift simulation: highest strain on any one person**")
    cols = st.columns(len(peaks))
    base = peaks["Unrotated"]
    for col, (name, peak) in zip(cols, peaks.items()):
        col.metric(name, f"{peak:.0f}",
                   None if name == "Unrotated" else f"{100 * (peak - base) / base:.0f}%",
                   delta_color="inverse")
    st.caption("Model assumptions, not field measurements: fixed strain per station-hour "
               "plus 8% for each extra consecutive hour.")
    st.markdown("**Strain by station** — shows which workstation to redesign first")
    st.bar_chart(pd.DataFrame(
        {"Strain": state.station_strain},
        index=[f"S{i + 1} {s.name}" for i, s in enumerate(uc.stations)]), horizontal=True)


def report_tab():
    html = build_report(uc, ss.exposure, ss.audit.entries(), ctrl.state, shift_comparison(key))
    st.download_button("Download report (HTML, open and print to PDF)", html,
                       "ergosense_shift_report.html", "text/html", type="primary")
    st.caption("Built from what was monitored and logged in this session. Workstation-focused: "
               "it does not rank workers.")
    components.html(html, height=1000, scrolling=True)


def audit_tab():
    entries = ss.audit.entries()
    st.write(f"{len(entries)} events. Alerts, responses, approvals, rejections and "
             "refusals are logged. No images or video.")
    a, b, _ = st.columns([1, 1, 3])
    a.download_button("Download CSV", ss.audit.to_csv(), "ergosense_audit.csv", "text/csv")
    b.download_button("Download JSON", ss.audit.to_json(), "ergosense_audit.json",
                      "application/json")
    if entries:
        st.dataframe(pd.DataFrame(entries[::-1][:300]), width="stretch",
                     hide_index=True)


st.title(f"Use Case {key}: {uc.name}")
tab1, tab2, tab3, tab4 = st.tabs(["Live station", "Rotation & shift strain",
                                  "Safety committee log", "Shift report"])
with tab1:
    station_tab()
with tab2:
    rotation_tab()
with tab3:
    audit_tab()
with tab4:
    report_tab()
