"""Exposure tracking and the one-page shift report for the safety committee.

The report is about workstations, not people: it lists stations, never ranks
workers, and carries no images.
"""
import re
from collections import Counter
from datetime import datetime
from html import escape

from . import reba_rules as rr
from .advice import STATION_FIX

TIER_COLOURS = ["#1a9e4b", "#9ac31c", "#f2a900", "#d93025"]


class ExposureTracker:
    """Seconds spent in each risk tier, per station, plus what needed fixing."""

    def __init__(self):
        self.data = {}

    def record(self, use_case, station, seconds, tier, score, tip_keys=()):
        e = self.data.setdefault((use_case, station), {
            "seconds": [0.0] * 4, "peak": 0, "tips": Counter()})
        e["seconds"][tier] += seconds
        e["peak"] = max(e["peak"], score)
        for key in tip_keys:
            e["tips"][key] += seconds

    def stations(self, use_case):
        return {s: e for (k, s), e in self.data.items() if k == use_case}

    def clear(self):
        self.data.clear()


def anonymise(text):
    """Worker IDs are left out: the report is about stations, not people."""
    return re.sub(r"\bW[1-4]\b", "a worker", str(text))


def fmt_duration(seconds):
    seconds = int(round(seconds))
    return f"{seconds // 60} min {seconds % 60:02d} s" if seconds >= 60 else f"{seconds} s"


def worst_station(per_station):
    """Station id with the most time at High or Very High risk (ties: peak)."""
    scored = {s: (e["seconds"][2] + e["seconds"][3], e["peak"])
              for s, e in per_station.items() if sum(e["seconds"]) > 0}
    if not scored or max(v[0] for v in scored.values()) <= 0:
        return None
    return max(scored, key=scored.get)


def _bar(seconds):
    total = sum(seconds) or 1
    cells = "".join(
        f"<div style='height:14px;flex:0 0 {100 * s / total:.2f}%;background:{TIER_COLOURS[i]}'></div>"
        for i, s in enumerate(seconds) if s)
    return ("<div style='display:flex;background:#eee;border-radius:3px;overflow:hidden;"
            f"width:100%'>{cells}</div>")


def build_report(use_case, exposure, audit_entries, shift_state, peaks, generated=None):
    """Return a self-contained HTML page. Everything dynamic is escaped."""
    generated = generated or datetime.now()
    e = escape
    stations = exposure.stations(use_case.key)
    total = sum(sum(v["seconds"]) for v in stations.values())
    risky = sum(v["seconds"][2] + v["seconds"][3] for v in stations.values())
    peak = max([v["peak"] for v in stations.values()], default=0)
    top = "15" if use_case.scorer == "reba" else "7"

    events = [x for x in audit_entries if x.get("use_case") in (use_case.key, "")]
    count = Counter(x["event"] for x in events)
    per_station_flags = Counter(x["station"] for x in events
                                if x["event"] in ("worker_discomfort", "worker_refusal"))
    alerts = count["alert_AMBER"] + count["alert_RED"]

    def tile(value, label):
        return (f"<div class='tile'><div class='big'>{e(str(value))}</div>"
                f"<div>{e(label)}</div></div>")

    tiles = "".join([
        tile(fmt_duration(total), "posture monitored"),
        tile(f"{100 * risky / total:.0f}%" if total else "—", "of that time at High or Very High risk"),
        tile(f"{peak} / {top}" if total else "—", f"peak {use_case.scorer.upper()} score"),
        tile(alerts, "amber or red alerts"),
        tile(count["worker_discomfort"] + count["worker_refusal"], "discomfort reports and refusals"),
        tile(f"{count['rotation_approved']} / {count['rotation_rejected']}", "rotations approved / rejected"),
    ])

    rows = []
    for i, s in enumerate(use_case.stations):
        v = stations.get(f"S{i + 1}")
        secs = v["seconds"] if v else [0.0] * 4
        seen = sum(secs)
        rows.append(
            f"<tr><td>S{i + 1} {e(s.name)}</td><td>{fmt_duration(seen) if seen else 'not monitored'}</td>"
            f"<td>{_bar(secs) if seen else ''}</td>"
            f"<td>{v['peak'] if v else '—'}</td>"
            f"<td>{per_station_flags[f'S{i + 1}']}</td>"
            f"<td>{shift_state.station_strain[i]:.0f}</td></tr>")

    worst = worst_station(stations)
    if worst is not None:
        idx = int(worst[1:]) - 1
        tips = [k for k, _ in stations[worst]["tips"].most_common(3) if k in STATION_FIX]
        fixes = "".join(f"<li>{e(STATION_FIX[k])}</li>" for k in tips) or \
            "<li>Review this station with the people who work there.</li>"
        focus = (f"<p><b>Look at {e(worst)} {e(use_case.stations[idx].name)} first.</b> "
                 f"It had the most time at High or Very High risk "
                 f"({fmt_duration(stations[worst]['seconds'][2] + stations[worst]['seconds'][3])}).</p>"
                 f"<p>Suggested workstation changes, from what the camera saw most:</p><ul>{fixes}</ul>")
    elif total:
        focus = "<p>No station spent time at High or Very High risk during this monitoring.</p>"
    else:
        strain = shift_state.station_strain
        if strain.any():
            idx = int(strain.argmax())
            focus = (f"<p>No posture was monitored. By the rotation model, "
                     f"<b>S{idx + 1} {e(use_case.stations[idx].name)}</b> carries the most strain.</p>")
        else:
            focus = "<p>No posture was monitored and no shift has been run, so there is nothing to compare.</p>"

    p = peaks
    rotation = (f"<p>Hours completed: {shift_state.slot} of 8. Highest strain on any one person so far: "
                f"<b>{shift_state.peak:.0f}</b>. Full-shift simulation: no rotation "
                f"{p.get('Unrotated', 0):.0f}"
                + (f", greedy {p['Greedy']:.0f}" if "Greedy" in p else "")
                + (f", masked PPO {p['Masked PPO']:.0f}" if "Masked PPO" in p else "")
                + ". These are model units, not measurements of anyone's body.</p>")

    summary = "".join(f"<tr><td>{e(k)}</td><td>{n}</td></tr>" for k, n in sorted(count.items()))
    recent = "".join(
        f"<tr><td>{e(x['timestamp'][:19].replace('T', ' '))}</td><td>{e(x['event'])}</td>"
        f"<td>{e(str(x['station']))}</td><td>{e(anonymise(x['actor']))}</td>"
        f"<td>{e(anonymise(x['details']))}</td></tr>"
        for x in events[-15:])

    legend = " ".join(
        f"<span><span style='display:inline-block;width:10px;height:10px;background:{TIER_COLOURS[i]}'></span> {e(n)}</span>"
        for i, n in enumerate(rr.TIERS))

    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>ERGOSENSE shift report</title><style>
html{{background:#fff}}
body{{font:14px/1.45 system-ui,sans-serif;color:#222;background:#fff;max-width:820px;margin:0 auto;padding:24px 16px}}
h1{{margin:0}} h2{{margin:22px 0 6px;border-bottom:2px solid #ddd;padding-bottom:3px;font-size:17px}}
.tiles{{display:flex;flex-wrap:wrap;gap:10px}} .tile{{flex:1 1 120px;background:#f4f6f8;border-radius:8px;padding:10px}}
.big{{font-size:22px;font-weight:700}} table{{border-collapse:collapse;width:100%}}
td,th{{border-bottom:1px solid #e2e2e2;padding:5px 6px;text-align:left;vertical-align:top;font-size:13px}}
.note{{background:#fff8e1;border-left:4px solid #f2a900;padding:8px 10px;margin-top:20px;font-size:12.5px}}
@media print{{body{{margin:0}}}}</style></head><body>
<h1>ERGOSENSE shift report</h1>
<div>{e(use_case.name)} (use case {e(use_case.key)}) · generated {generated:%Y-%m-%d %H:%M}</div>
<h2>At a glance</h2><div class="tiles">{tiles}</div>
<h2>By station</h2>
<table><tr><th>Station</th><th>Monitored</th><th>Time at each risk level</th><th>Peak</th>
<th>Reports</th><th>Strain</th></tr>{''.join(rows)}</table>
<div style="margin-top:6px;font-size:12px">{legend}</div>
<h2>Where to start</h2>{focus}
<h2>Job rotation</h2>{rotation}
<h2>Safety log</h2>
<table><tr><th>Event</th><th>Count</th></tr>{summary or '<tr><td colspan=2>No events logged.</td></tr>'}</table>
<h2>Latest events</h2>
<table><tr><th>Time (UTC)</th><th>Event</th><th>Station</th><th>By</th><th>Details</th></tr>{recent}</table>
<div class="note"><b>Read this as a prompt for discussion, not a verdict.</b> Scores come from a
camera estimate of joint angles using REBA and RULA. Wrists, grip and shoulders are only
approximate, and the live LED shows monitoring, not that a workplace is safe. This report is about
workstations: it does not rank or judge any worker. No video or images are stored.</div>
</body></html>"""
