"""Turn scores into per-body-part colours and plain-language things to fix.

The advice is general ergonomic guidance triggered by joint angles. It is a
prompt for a conversation, not an assessment of a workstation.
"""
import numpy as np

from . import skeleton as sk

OK, WATCH, FIX = 0, 1, 2
PARTS = ("trunk", "neck", "right arm", "left arm", "legs")

# Which body part each bone belongs to (used to colour the skeleton).
BONE_PART = {
    (sk.MID_HIP, sk.NECK): "trunk", (sk.NECK, sk.NOSE): "neck",
    (sk.NECK, sk.R_SHO): "right arm", (sk.R_SHO, sk.R_ELB): "right arm",
    (sk.R_ELB, sk.R_WRI): "right arm",
    (sk.NECK, sk.L_SHO): "left arm", (sk.L_SHO, sk.L_ELB): "left arm",
    (sk.L_ELB, sk.L_WRI): "left arm",
    (sk.MID_HIP, sk.R_HIP): "legs", (sk.R_HIP, sk.R_KNEE): "legs", (sk.R_KNEE, sk.R_ANK): "legs",
    (sk.MID_HIP, sk.L_HIP): "legs", (sk.L_HIP, sk.L_KNEE): "legs", (sk.L_KNEE, sk.L_ANK): "legs",
}


def _level(score, watch_from, fix_from):
    return FIX if score >= fix_from else WATCH if score >= watch_from else OK


def part_levels(r, scorer, hidden=(), trunk_known=True):
    """Colour level (0 green, 1 amber, 2 red) per body part; None if not seen."""
    med = lambda a: int(np.rint(np.median(a)))
    levels = {
        "trunk": None if not trunk_known else (
            _level(med(r["trunk"]), 3, 4)),
        "neck": None if "head" in hidden else (
            _level(med(r["neck"]), 2, 3) if scorer == "reba" else _level(med(r["neck"]), 3, 4)),
        "legs": None if (scorer == "rula" or "legs" in hidden) else _level(med(r["legs"]), 2, 3),
    }
    upper = np.rint(np.median(np.atleast_2d(r["upper_arm"]), axis=0)).astype(int)
    for side, name in enumerate(("right arm", "left arm")):
        levels[name] = None if name in hidden else _level(int(upper[side]), 3, 4)
    return levels


# (key, priority, text). Text may use {x} for an angle or load.
def tips(angles, load_kg=0.0, scorer="reba", hidden=(), trunk_known=True, limit=3):
    """Up to `limit` (key, advice) pairs, most important first.

    angles: dict with trunk_flexion, neck_flexion, arm_elevation, trunk_twist,
    knee_flexion, wrist_bend (degrees; None when unknown).
    """
    out = []
    add = lambda key, priority, text: out.append((priority, key, text))
    trunk, neck = angles.get("trunk_flexion"), angles.get("neck_flexion")
    arm, twist = angles.get("arm_elevation"), angles.get("trunk_twist")
    knee, wrist = angles.get("knee_flexion"), angles.get("wrist_bend")

    if trunk_known and trunk is not None:
        if trunk > 60:
            add("trunk_bend", 3, f"Back bent {trunk:.0f}°: raise the work or bin to waist "
                                 "height, or use a lift aid, so you don't have to bend.")
        elif trunk > 20:
            add("trunk_lean", 2, f"Leaning forward {trunk:.0f}°: bring the work closer or "
                                 "raise it so your back stays upright.")
    if trunk_known and twist is not None and twist > 20:
        add("twist", 2, "Twisting your back: turn your feet with your body and keep "
                        "the work in front of you.")
    if "head" not in hidden and neck is not None:
        if neck > 20:
            add("neck_down", 2, f"Head tipped down {neck:.0f}°: raise the work or use a "
                                "tilted stand, and add task lighting.")
        elif neck < -20:
            add("neck_up", 2, "Head tipped back: lower the work so it is not above eye level.")
    if arm is not None:
        if arm > 90:
            add("arms_high", 3, "Hands above shoulder height: lower the shelf or use a "
                                "step or platform.")
        elif arm > 45:
            add("arms_raised", 1, f"Arms raised {arm:.0f}°: bring the work closer, at "
                                  "elbow height.")
    if scorer == "reba" and "legs" not in hidden and knee is not None and knee > 60:
        add("kneel", 2, "Deep knee bend: use a kneeling pad or raise the work. "
                        "Avoid holding the squat.")
    if wrist is not None and wrist > 15:
        add("wrist", 1, f"Wrist bent {wrist:.0f}°: keep wrists straight; try an angled "
                        "tool or move the work.")
    if load_kg > 10:
        add("load_heavy", 3, f"{load_kg:.0f} kg load: use a hoist or trolley, split the "
                             "load, or lift with two people.")
    elif load_kg >= 5:
        add("load", 1, f"{load_kg:.0f} kg load: keep it close to your body.")
    out.sort(key=lambda t: -t[0])
    return [(key, text) for _, key, text in out[:limit]]


# What to change at the workstation itself, shown in the shift report.
STATION_FIX = {
    "trunk_bend": "Raise the work surface or bin to waist height; add a lift or tilt aid.",
    "trunk_lean": "Bring the work closer and raise it so people can stay upright.",
    "twist": "Re-arrange the layout so the work sits in front of people, not beside them.",
    "neck_down": "Raise the work or add a tilted stand; improve task lighting.",
    "neck_up": "Lower the work or shelf so it is not above eye level.",
    "arms_high": "Lower the shelf, or give a step or platform for high work.",
    "arms_raised": "Move the work closer to the body, around elbow height.",
    "kneel": "Provide kneeling pads or raise the work so people do not hold a squat.",
    "wrist": "Provide angled or longer tools so wrists stay straight.",
    "load_heavy": "Provide a hoist, trolley or two-person lift; reduce the load size.",
    "load": "Keep loads close to the body; consider smaller loads.",
}
