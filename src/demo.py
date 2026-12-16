"""Guided two-minute demo: a scripted shift on the CP3D replay.

Each step sets the replay action, sensors and task modifiers, and may trigger
a worker or supervisor action, so the whole system can be shown without a
camera or any hardware.
"""
from dataclasses import dataclass

import numpy as np

from .inference import assess

DEMO_SUBJECT = 5
HOLD_HIGH_S, HOLD_VERY_HIGH_S = 4.0, 3.0   # short, so the demo moves quickly
TICKS_PER_SECOND, FRAMES_PER_TICK = 2, 3   # the dashboard's replay speed


@dataclass(frozen=True)
class DemoStep:
    title: str
    text: str
    seconds: float
    action: str                      # CP3D action to replay
    expect: tuple                    # risk tiers this step should show
    load_kg: float = 0.0
    coupling: str = "good"
    activity: int = 0
    temp: float = 26.0
    rh: int = 50
    lux: int = 650
    flame: bool = False
    do: str = None                   # "discomfort" or "rotation", once on entry


def script(use_case):
    """The steps for a use case. C is seated RULA work, so its postures differ."""
    seated = use_case.scorer == "rula"
    heavy = DemoStep(
        "Heavy work", "A loaded, awkward posture is held. After a few seconds the "
        "tower turns AMBER and the supervisor screen is notified.", 16,
        action="Holding" if seated else "DrillingWhileBending", expect=(2, 3),
        load_kg=3.0 if seated else 15.0, coupling="poor")
    return [
        DemoStep("Normal work", "Posture and sensors are inside the site limits. "
                 "GREEN means monitoring, not that the workplace is safe.", 14,
                 action="Holding", expect=(0, 1)),
        heavy,
        DemoStep("Hot workshop", "The temperature sensor passes the site limit while "
                 "posture is fine: AMBER again, from a different cause.", 10,
                 action="Holding", expect=(0, 1), temp=34.0),
        DemoStep("Worker presses Discomfort", "The worker flags this station. It is "
                 "logged, turns AMBER, and the worker is kept off it in the next rotation.",
                 10, action="Holding", expect=(0, 1), do="discomfort"),
        DemoStep("Rotation, with supervisor approval", "Masked PPO suggests a rotation "
                 "that avoids the flagged station. It only runs once a supervisor approves.",
                 12, action="Holding", expect=(0, 1), do="rotation"),
        DemoStep("Very high risk", "A heavier, longer-held posture: the tower goes RED and "
                 "the safety officer is notified.", 14,
                 action="SittingWhileBending" if seated else "NailingWithOneKneeDown",
                 expect=(3,), load_kg=3.0 if seated else 15.0, coupling="poor", activity=3),
        DemoStep("Experimental flame input", "The IR flame input is experimental and never "
                 "replaces a fire alarm. It raises RED so people follow the site fire "
                 "procedure.", 10, action="Holding", expect=(0, 1), flame=True),
        DemoStep("Done", "Open the Shift report tab for the summary and the Safety log "
                 "tab for every event.", 8, action="Holding", expect=(0, 1)),
    ]


def total_seconds(steps):
    return sum(s.seconds for s in steps)


def step_at(steps, elapsed):
    """(index, step) for the time since the demo started, or (None, None) when over."""
    for i, step in enumerate(steps):
        if elapsed < step.seconds:
            return i, step
        elapsed -= step.seconds
    return None, None


def best_start(clip, step, use_case):
    """Frame at which the clip best matches the posture the step needs.

    The CP3D clips are long and vary a lot, so start each step at the stretch
    that really shows the intended risk level.
    """
    span = int(step.seconds * TICKS_PER_SECOND * FRAMES_PER_TICK)
    best, best_score = 0, -1.0
    for start in range(0, max(len(clip) - span - 30, 1), 6):
        hits = []
        for t in range(start, start + span, 12):
            r = assess(clip[t:t + 30], use_case.scorer, step.load_kg, step.coupling,
                       step.activity)
            hits.append(r["tier"] in step.expect)
        score = float(np.mean(hits))
        if score > best_score:
            best, best_score = start, score
        if score == 1.0:
            break               # every sample matches: no need to look further
    return best
