"""Shift strain, industry presets, sensor-pod LED rules and the audit log.

Safety boundary: this module only *informs people*. Nothing here stops or
controls machinery, and the LED tower is not a fire alarm. The IR flame input is
experimental and must never replace certified detection or emergency procedure.

Strain numbers are a simulation model (arbitrary units), not a measurement of
any person. Workers are anonymous IDs and are never ranked.
"""
import csv
import io
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AUDIT_PATH = ROOT / "logs" / "audit_log.jsonl"

N_WORKERS = N_STATIONS = 4
SHIFT_SLOTS = 8                # one rotation slot per hour
REPEAT_PENALTY = 0.08          # +8% per extra consecutive hour on one station
REST = -1                      # relief: worker not placed on any station
WORKERS = ["W1", "W2", "W3", "W4"]


# ---------------------------------------------------------------- presets
@dataclass(frozen=True)
class Station:
    sid: str
    name: str
    demand: str
    strain_per_hour: float


@dataclass(frozen=True)
class SiteLimits:
    """Set by the site's safety committee; these are only starting values."""
    temp_amber_c: float = 32.0
    temp_critical_c: float = 38.0
    rh_max_pct: float = 75.0
    lux_min: float = 300.0
    high_hold_s: float = 30.0
    very_high_hold_s: float = 10.0
    recovery_s: float = 1.5         # how long a better posture must last to reset
    # A body part kept in the red zone this long turns the tower AMBER, even when the
    # overall score is only Medium. 10 s is short enough to see in a live demo; a real
    # site would set its own value (the safety committee's call) under Site limits.
    red_part_hold_s: float = 10.0


@dataclass(frozen=True)
class UseCase:
    key: str
    name: str
    scorer: str                      # "reba" or "rula"
    stations: tuple
    training: tuple                  # training[w][s] == 1 if trained
    home: tuple                      # unrotated station index per worker
    swap_groups: tuple = ()          # if set, workers only move inside a group
    limits: SiteLimits = field(default_factory=SiteLimits)

    @property
    def training_matrix(self):
        return np.array(self.training, dtype=bool)

    def swap_matrix(self):
        """[W,S] True where the swap rules let worker w use station s."""
        if not self.swap_groups:
            return np.ones((N_WORKERS, N_STATIONS), dtype=bool)
        m = np.zeros((N_WORKERS, N_STATIONS), dtype=bool)
        for w, h in enumerate(self.home):
            group = next(g for g in self.swap_groups if h in g)
            m[w, list(group)] = True
        return m


USE_CASES = {
    "A": UseCase(
        key="A", name="Warehouse Pick & Sort", scorer="reba",
        stations=(
            Station("S1", "Floor Picking", "deep bends", 67.5),
            Station("S2", "Top-Shelf Put-Away", "overhead reach", 62.0),
            Station("S3", "Sort Conveyor", "standing / twisting", 38.0),
            Station("S4", "Scan & Pack Bench", "waist height; lighter, not zero-risk", 24.0),
        ),
        training=((1, 1, 1, 1), (1, 1, 1, 1), (0, 1, 1, 1), (1, 0, 1, 1)),
        home=(0, 1, 2, 3),
        swap_groups=((0, 3), (1, 2)),   # S1<->S4, S2<->S3
    ),
    "B": UseCase(
        key="B", name="Auto-Component Line", scorer="reba",
        stations=(
            Station("S1", "Wheel & Tyre Fit", "heavy lift and bend", 67.5),
            Station("S2", "Underbody Fastening", "overhead work", 62.0),
            Station("S3", "Sub-Assembly Bench", "standing bench work", 34.0),
            Station("S4", "Visual Inspection", "light, sustained attention", 22.0),
        ),
        training=((1, 1, 1, 0), (1, 0, 1, 1), (0, 1, 1, 1), (1, 1, 0, 1)),
        home=(0, 2, 1, 3),              # W2 is not trained on S2
    ),
    "C": UseCase(
        key="C", name="Garment Sewing & Bangle Workshop", scorer="rula",
        stations=(
            Station("S1", "Sewing Machine", "seated; neck flexion, wrists", 67.5),
            Station("S2", "Bangle Shaping", "seated; repetitive wrists, heat", 60.0),
            Station("S3", "Hand Finishing", "seated; fine wrist work", 40.0),
            Station("S4", "Folding & Quality Check", "mixed sit/stand; lighter", 26.0),
        ),
        training=((1, 1, 1, 0), (1, 1, 0, 1), (1, 0, 1, 1), (0, 1, 1, 1)),
        home=(0, 1, 2, 3),
        limits=SiteLimits(temp_amber_c=31.0, temp_critical_c=37.0, lux_min=500.0),
    ),
}


# ---------------------------------------------------------------- shift state
class ShiftState:
    """Cumulative strain for 4 workers x 4 stations over an 8-hour shift."""

    def __init__(self, use_case):
        self.use_case = use_case
        self.rates = np.array([s.strain_per_hour for s in use_case.stations])
        self.blocked = np.zeros((N_WORKERS, N_STATIONS), dtype=bool)
        self.reset()

    def reset(self):
        self.slot = 0
        self.cumulative = np.zeros(N_WORKERS)
        self.station_strain = np.zeros(N_STATIONS)
        self.last = list(self.use_case.home)
        self.consecutive = np.zeros(N_WORKERS, dtype=int)
        self.history = [self.cumulative.copy()]
        self.assignments = []
        self.blocked[:] = False

    @property
    def done(self):
        return self.slot >= SHIFT_SLOTS

    @property
    def peak(self):
        return float(self.cumulative.max())

    def allowed(self):
        """[W,S] bool: trained AND inside swap rules AND not flagged/refused."""
        return self.use_case.training_matrix & self.use_case.swap_matrix() & ~self.blocked

    def block(self, worker, station):
        self.blocked[worker, station] = True

    def unblock(self, worker, station):
        self.blocked[worker, station] = False

    def status_quo(self):
        """Current placement, with anyone on a now-blocked station on relief."""
        ok = self.allowed()
        return tuple(s if s != REST and ok[w, s] else REST for w, s in enumerate(self.last))

    def validate(self, assignment):
        ok = self.allowed()
        placed = [s for s in assignment if s != REST]
        if len(assignment) != N_WORKERS or len(placed) != len(set(placed)):
            raise ValueError("each station can hold one worker")
        for w, s in enumerate(assignment):
            if s != REST and not ok[w, s]:
                raise ValueError(f"{WORKERS[w]} may not work at S{s + 1}")

    def apply(self, assignment):
        """Advance one hour with `assignment` (station index or REST per worker)."""
        if self.done:
            raise RuntimeError("shift is over")
        self.validate(assignment)
        for w, s in enumerate(assignment):
            if s == REST:
                self.consecutive[w] = 0
            else:
                repeat = s == self.last[w] and self.consecutive[w] > 0
                self.consecutive[w] = self.consecutive[w] + 1 if repeat else 1
                load = self.rates[s] * (1 + REPEAT_PENALTY * (self.consecutive[w] - 1))
                self.cumulative[w] += load
                self.station_strain[s] += load
            self.last[w] = s
        self.assignments.append(tuple(assignment))
        self.history.append(self.cumulative.copy())
        self.slot += 1


# ---------------------------------------------------------------- sensor pod
@dataclass
class SensorReading:
    """ESP32 pod: temp/RH, light, experimental IR flame, Discomfort button.

    manual_red is a supervisor's own call for a hazard no sensor sees (smoke, a
    spill, a flame). It is an indication only and never replaces site procedures.
    """
    temp_c: float = 25.0
    rh_pct: float = 50.0
    lux: float = 600.0
    ir_flame: bool = False
    discomfort: bool = False
    manual_red: bool = False
    # Digital LDR board: True = it says too dark, False = bright enough, None = this
    # pod has no digital light input (lux is used instead).
    too_dark: bool = None


GREEN_LABEL = "Monitoring — NOT 'workplace is safe'"
NOTIFY = {
    "GREEN": [],
    "AMBER": ["supervisor_screen", "station_led"],
    "RED": ["supervisor_screen", "safety_officer", "station_led"],
}


@dataclass
class LedStatus:
    state: str
    label: str
    reasons: list
    notify: list


class HoldTimer:
    """How long a risky posture has been held.

    A brief dip (one bad frame, a moment out of view) does not reset it; the
    posture has to stay better for `recovery_s`.
    """

    def __init__(self):
        self.since = self.recovering_since = None

    def update(self, now_s, active, recovery_s):
        """Return seconds held, or None if the posture is not being held."""
        if active:
            self.since = now_s if self.since is None else self.since
            self.recovering_since = None
        elif self.since is not None:
            if self.recovering_since is None:
                self.recovering_since = now_s
            if now_s - self.recovering_since >= recovery_s:
                self.since = self.recovering_since = None
        return None if self.since is None else now_s - self.since


class LedTower:
    """Turns posture tier + sensor reading into GREEN / AMBER / RED.

    Indication only: no output of this class is wired to any machine.
    """

    def __init__(self, limits=None):
        self.limits = limits or SiteLimits()
        self.high = HoldTimer()
        self.very = HoldTimer()
        self.red_parts = {}                       # body part -> HoldTimer

    def update(self, now_s, tier, reading, red_parts=()):
        """tier: 0..3 (Low..Very High) or None when no person is detected.

        red_parts: names of body parts currently in the red zone ("trunk", ...).
        """
        lim = self.limits
        part_alerts = []
        for part in sorted(set(self.red_parts) | set(red_parts)):
            timer = self.red_parts.setdefault(part, HoldTimer())
            held = timer.update(now_s, part in red_parts, lim.recovery_s)
            if held is not None and held >= lim.red_part_hold_s:
                part_alerts.append(f"{part.capitalize()} held in the red zone "
                                   f"≥ {lim.red_part_hold_s:g} s")
        high_for = self.high.update(now_s, tier is not None and tier >= 2, lim.recovery_s)
        very_for = self.very.update(now_s, tier is not None and tier >= 3, lim.recovery_s)

        red, amber = [], []
        if reading.ir_flame:
            red.append("IR flame input (experimental) — follow site fire procedure")
        if reading.manual_red:
            red.append("Supervisor raised RED manually — follow site emergency procedure")
        if reading.temp_c is not None and reading.temp_c >= lim.temp_critical_c:
            red.append(f"Critical heat {reading.temp_c:.1f} °C (limit {lim.temp_critical_c:g})")
        if very_for is not None and very_for >= lim.very_high_hold_s:
            red.append(f"Very high posture risk held ≥ {lim.very_high_hold_s:g} s")

        if high_for is not None and high_for >= lim.high_hold_s:
            amber.append(f"High posture risk held ≥ {lim.high_hold_s:g} s")
        amber.extend(part_alerts)
        if (reading.temp_c is None or reading.rh_pct is None
                or (reading.lux is None and reading.too_dark is None)):
            amber.append("Sensor reading unavailable")
        if reading.temp_c is not None and lim.temp_amber_c <= reading.temp_c < lim.temp_critical_c:
            amber.append(f"Temperature {reading.temp_c:.1f} °C above site limit {lim.temp_amber_c:g}")
        if reading.rh_pct is not None and reading.rh_pct > lim.rh_max_pct:
            amber.append(f"Humidity {reading.rh_pct:.0f}% above site limit {lim.rh_max_pct:g}%")
        if reading.lux is not None and reading.lux < lim.lux_min:
            amber.append(f"Light {reading.lux:.0f} lux below site limit {lim.lux_min:g}")
        if reading.too_dark:
            amber.append("Light too dark (below the level set on the light sensor)")
        if reading.discomfort:
            amber.append("Worker reported discomfort")

        state = "RED" if red else "AMBER" if amber else "GREEN"
        label = {"GREEN": GREEN_LABEL, "AMBER": "Supervisor attention needed",
                 "RED": "Supervisor and safety officer: act now"}[state]
        return LedStatus(state, label, red + amber, NOTIFY[state])


# ---------------------------------------------------------------- audit log
AUDIT_FIELDS = ["timestamp", "event", "use_case", "station", "worker", "actor", "details"]


class AuditLog:
    """Append-only JSON-lines log for the safety committee. No video, no images."""

    def __init__(self, path=AUDIT_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event, use_case="", station="", worker="", actor="system", details=""):
        entry = dict(timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     event=event, use_case=use_case, station=station, worker=worker,
                     actor=actor, details=details)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def entries(self):
        if not self.path.exists():
            return []
        with open(self.path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def to_csv(self):
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=AUDIT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for e in self.entries():
            # Stop spreadsheet apps treating free text as a formula.
            writer.writerow({k: ("'" + v if isinstance(v, str) and v[:1] in "=+-@" else v)
                             for k, v in e.items()})
        return buf.getvalue()

    def to_json(self):
        return json.dumps(self.entries(), indent=2, ensure_ascii=False)


class StationMonitor:
    """LED tower plus logging of every alert change and human response."""

    def __init__(self, use_case, station, audit, limits=None):
        self.use_case, self.station, self.audit = use_case, station, audit
        self.tower = LedTower(limits or use_case.limits)
        self.last_state = "GREEN"
        self.last_reasons = []

    def update(self, now_s, tier, reading, worker="", red_parts=()):
        status = self.tower.update(now_s, tier, reading, red_parts)
        if (status.state, status.reasons) != (self.last_state, self.last_reasons):
            changed_kind = status.state != self.last_state or (
                {r.split()[0] for r in status.reasons} !=
                {r.split()[0] for r in self.last_reasons})
            if changed_kind:
                event = "alert_cleared" if status.state == "GREEN" else f"alert_{status.state}"
                self.audit.log(event, self.use_case.key, self.station, worker,
                               details="; ".join(status.reasons))
            self.last_state, self.last_reasons = status.state, status.reasons
        return status

    def acknowledge(self, actor, note=""):
        self.audit.log("alert_response", self.use_case.key, self.station, actor=actor,
                       details=f"acknowledged {self.last_state}. {note}".strip())


# ---------------------------------------------------------------- approval flow
class RotationController:
    """A suggestion changes nothing until a supervisor approves it."""

    def __init__(self, state, suggest_fn, audit):
        self.state, self.suggest_fn, self.audit = state, suggest_fn, audit
        self.pending = None

    @property
    def key(self):
        return self.state.use_case.key

    @staticmethod
    def describe(assignment):
        return ", ".join(f"{WORKERS[w]}→{'relief' if s == REST else f'S{s + 1}'}"
                         for w, s in enumerate(assignment))

    def suggest(self):
        if self.state.done:
            return None
        self.pending = tuple(self.suggest_fn(self.state))
        self.audit.log("rotation_suggested", self.key, details=
                       f"hour {self.state.slot + 1}: {self.describe(self.pending)}")
        return self.pending

    def approve(self, actor="supervisor"):
        if self.pending is None:
            raise RuntimeError("no suggestion waiting for approval")
        plan, self.pending = self.pending, None
        self.state.validate(plan)   # a flag may have arrived since the suggestion
        hour = self.state.slot + 1
        self.state.apply(plan)
        self.audit.log("rotation_approved", self.key, actor=actor,
                       details=f"hour {hour}: {self.describe(plan)}")

    def reject(self, actor="supervisor", reason=""):
        if self.pending is None:
            raise RuntimeError("no suggestion waiting for approval")
        plan, self.pending = self.pending, None
        hour = self.state.slot + 1
        keep = self.state.status_quo()
        self.state.apply(keep)
        self.audit.log("rotation_rejected", self.key, actor=actor, details=
                       f"hour {hour}: rejected {self.describe(plan)}; "
                       f"kept {self.describe(keep)}. {reason}".strip())

    def worker_refuses(self, worker, station, reason="not confident at this station"):
        """Right to refuse: block the pair and withdraw any pending suggestion."""
        self.state.block(worker, station)
        self.pending = None
        self.audit.log("worker_refusal", self.key, f"S{station + 1}", WORKERS[worker],
                       actor=WORKERS[worker], details=reason)

    def worker_discomfort(self, worker, station):
        self.state.block(worker, station)
        self.pending = None
        self.audit.log("worker_discomfort", self.key, f"S{station + 1}", WORKERS[worker],
                       actor=WORKERS[worker], details="discomfort button pressed")

    def clear_flag(self, worker, station, actor="supervisor"):
        self.state.unblock(worker, station)
        self.pending = None
        self.audit.log("flag_cleared", self.key, f"S{station + 1}", WORKERS[worker],
                       actor=actor, details="cleared after follow-up with worker")


def limits_dict(limits):
    return asdict(limits)
