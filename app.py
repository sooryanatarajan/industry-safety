"""ERGOSENSE dashboard.   streamlit run app.py"""
import base64
import time

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import ppo_rotation as pr
from src import reba_rules as rr
from src import shift_engine as se
from src.cp3d_loader import DATA_DIR, VAL_SUBJECTS, load_subject
from src.inference import assess, load_network
from src.live_stream import LiveStream, StreamServer, open_webcam
from src.pose_extractor import (MEDIAPIPE_NECK_NEUTRAL_DEG, PoseExtractor,
                                RollingBuffer, render_skeleton)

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


# ---------------------------------------------------------------- sidebar
st.sidebar.title("🦺 ERGOSENSE")
st.sidebar.caption("Worker-first · video stays on this device · nothing is recorded")

key = st.sidebar.selectbox(
    "Use case", list(se.USE_CASES), key="use_case",
    format_func=lambda k: f"{k} — {se.USE_CASES[k].name}", index=1)
uc = se.USE_CASES[key]
ctrl = controller(key)

station = st.sidebar.selectbox(
    "Station being monitored", range(4), key=f"station_{key}",
    format_func=lambda s: f"S{s + 1} {uc.stations[s].name}")
here = [w for w, s in enumerate(ctrl.state.last) if s == station]
worker = st.sidebar.selectbox(
    "Worker at this station", range(4), index=here[0] if here else 0,
    format_func=lambda w: se.WORKERS[w], key=f"worker_{key}_{station}_{ctrl.state.slot}")

st.sidebar.subheader("Sensor pod (simulated)")
temp = st.sidebar.slider("SHT40 temperature (°C)", 10.0, 50.0, 26.0, 0.5)
rh = st.sidebar.slider("SHT40 relative humidity (%)", 10, 100, 50)
lux = st.sidebar.slider("BH1750 light (lux)", 0, 1500, 650, 10)
flame = st.sidebar.toggle("IR flame input (experimental)", False)
st.sidebar.caption("Not a fire alarm. Follow site emergency procedures.")

st.sidebar.subheader("Task modifiers")
load_kg = st.sidebar.slider("Load handled (kg)", 0.0, 25.0, 0.0, 0.5)
if uc.scorer == "reba":
    coupling = st.sidebar.selectbox("Grip (coupling)", list(rr.COUPLING))
    activity = st.sidebar.slider(
        "REBA activity score", 0, 3, 0,
        help="+1 static over 1 min, +1 repeated over 4/min, +1 rapid change")
else:
    coupling, activity = "good", 0

with st.sidebar.expander("Site limits (set by safety committee)"):
    d = uc.limits
    limits = se.SiteLimits(
        temp_amber_c=st.number_input("Amber temperature °C", value=d.temp_amber_c, key=f"ta{key}"),
        temp_critical_c=st.number_input("Critical temperature °C", value=d.temp_critical_c, key=f"tc{key}"),
        rh_max_pct=st.number_input("Max humidity %", value=d.rh_max_pct, key=f"rh{key}"),
        lux_min=st.number_input("Min light lux", value=d.lux_min, key=f"lx{key}"),
        high_hold_s=st.number_input("High posture hold (s)", value=d.high_hold_s, key=f"hh{key}"),
        very_high_hold_s=st.number_input("Very high posture hold (s)", value=d.very_high_hold_s, key=f"vh{key}"),
    )
monitor(key, station).tower.limits = limits


# ---------------------------------------------------------------- live station
def open_source(kind, subject, action, path):
    close_source()
    s = {"kind": kind, "stream": None, "url": None, "buffer": RollingBuffer(),
         "frame": 0, "subject": subject, "action": action, "error": None}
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
    """Advance the demo replay; return (image, joints_window)."""
    s = ss.source_state
    clip = replay_clips(s["subject"])[s["action"]]
    for _ in range(FRAMES_PER_TICK):
        s["buffer"].push(clip[s["frame"] % len(clip)])
        s["frame"] += 1
    window = s["buffer"].window()
    return render_skeleton(window[-1]), window


def pose_note(result):
    if result is None:
        return "Starting the camera…"
    if result.joints is None:
        return "No person detected."
    if not result.hips_visible:
        return "Hips not visible: trunk angle is unreliable. Move the camera back."
    if not result.legs_visible:
        return "Legs not visible: they are scored as neutral."
    return None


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


@st.fragment(run_every=0.5)
def live_panel():
    s = ss.source_state
    result, image, note, window, snap = None, None, None, None, None
    legs, neck = True, rr.NECK_NEUTRAL_DEG
    if s and not s["error"]:
        if s["kind"] == REPLAY:
            image, window = next_replay_frame()
        else:
            snap = s["stream"].snapshot()
            if snap.error:
                s["error"] = snap.error
                snap = None
            else:
                note, window = pose_note(snap.result), snap.window
                legs = snap.result is not None and snap.result.legs_visible
                neck = MEDIAPIPE_NECK_NEUTRAL_DEG
        if window is not None:
            result = assess(window, uc.scorer, load_kg, coupling, activity, neck, legs,
                            network())

    reading = se.SensorReading(
        temp_c=temp, rh_pct=rh, lux=lux, ir_flame=flame,
        discomfort=any(k == key and st_ == station for k, st_, _ in ss.discomfort))
    mon = monitor(key, station)
    status = mon.update(time.monotonic(), result["tier"] if result else None, reading,
                        se.WORKERS[worker])

    feed, readout = st.columns([3, 2])
    with feed:
        if snap is not None:
            # Same address on every redraw, so the browser keeps one smooth stream.
            st.markdown(f"<img src='{s['url']}' style='width:100%;border-radius:8px' "
                        f"alt='live video with pose skeleton'>", unsafe_allow_html=True)
            if snap.fps:
                st.caption(f"{snap.fps:.0f} frames per second")
        elif image is not None:
            show_frame(image)
        elif s and s["error"]:
            st.error(s["error"])
        else:
            st.info("Press **Start monitoring** to begin. Sensor alerts work without video.")
        if note:
            st.warning(note)
    with readout:
        st.markdown(f"**Station LED tower — S{station + 1}**")
        st.markdown(led_html(status), unsafe_allow_html=True)
        for reason in status.reasons:
            st.write(f"• {reason}")
        if status.notify:
            st.caption("Notified: " + ", ".join(n.replace("_", " ") for n in status.notify))
        st.divider()
        name = uc.scorer.upper()
        top = 15 if uc.scorer == "reba" else 7
        a, b = st.columns(2)
        a.metric(f"{name} score", f"{result['score']} / {top}" if result else "—")
        b.metric("Risk tier", result["tier_name"] if result else "—")
        c, d_ = st.columns(2)
        c.metric("L5/S1 torque (estimate)", f"{result['torque_nm']:.0f} Nm" if result else "—")
        if uc.scorer == "reba":
            have = result is not None and result["model_score"] is not None
            d_.metric("ST-GCN estimate (no load)",
                      f"{result['model_score']:.1f}" if have else "—")
        if result:
            st.caption(f"Trunk {result['trunk_flexion']:.0f}° · neck "
                       f"{result['neck_flexion']:.0f}° · upper arm {result['arm_elevation']:.0f}°")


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

    live_panel()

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
tab1, tab2, tab3 = st.tabs(["Live station", "Rotation & shift strain", "Safety committee log"])
with tab1:
    station_tab()
with tab2:
    rotation_tab()
with tab3:
    audit_tab()
