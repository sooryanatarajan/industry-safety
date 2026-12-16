"""Bilateral REBA (Hignett & McAtamney, 2000) and RULA (McAtamney & Corlett, 1993).

Input joints are [..., 15, 3] in the canonical Y-up frame (see skeleton.py).
All functions are vectorised over the leading dimensions.

What 15 joints cannot show: wrist bend/twist, raised shoulders, arm support,
load and grip quality. Those are explicit arguments with neutral defaults.
"""
from dataclasses import dataclass

import numpy as np

from . import skeleton as sk

# ---------------------------------------------------------------- REBA tables
# TABLE_A[trunk-1][neck-1][legs-1]
REBA_TABLE_A = np.array([
    [[1, 2, 3, 4], [1, 2, 3, 4], [3, 3, 5, 6]],
    [[2, 3, 4, 5], [3, 4, 5, 6], [4, 5, 6, 7]],
    [[2, 4, 5, 6], [4, 5, 6, 7], [5, 6, 7, 8]],
    [[3, 5, 6, 7], [5, 6, 7, 8], [6, 7, 8, 9]],
    [[4, 6, 7, 8], [6, 7, 8, 9], [7, 8, 9, 9]],
])
# TABLE_B[upper_arm-1][lower_arm-1][wrist-1]
REBA_TABLE_B = np.array([
    [[1, 2, 2], [1, 2, 3]],
    [[1, 2, 3], [2, 3, 4]],
    [[3, 4, 5], [4, 5, 5]],
    [[4, 5, 5], [5, 6, 7]],
    [[6, 7, 8], [7, 8, 8]],
    [[7, 8, 8], [8, 9, 9]],
])
# TABLE_C[score_a-1][score_b-1]
REBA_TABLE_C = np.array([
    [1, 1, 1, 2, 3, 3, 4, 5, 6, 7, 7, 7],
    [1, 2, 2, 3, 4, 4, 5, 6, 6, 7, 7, 8],
    [2, 3, 3, 3, 4, 5, 6, 7, 7, 8, 8, 8],
    [3, 4, 4, 4, 5, 6, 7, 8, 8, 9, 9, 9],
    [4, 4, 4, 5, 6, 7, 8, 8, 9, 9, 9, 9],
    [6, 6, 6, 7, 8, 8, 9, 9, 10, 10, 10, 10],
    [7, 7, 7, 8, 9, 9, 9, 10, 10, 11, 11, 11],
    [8, 8, 8, 9, 10, 10, 10, 10, 10, 11, 11, 11],
    [9, 9, 9, 10, 10, 10, 11, 11, 11, 12, 12, 12],
    [10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 12],
    [11, 11, 11, 11, 12, 12, 12, 12, 12, 12, 12, 12],
    [12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12],
])

# ---------------------------------------------------------------- RULA tables
# TABLE_A[upper_arm-1][lower_arm-1] -> (wrist 1..4) x (twist 1..2)
RULA_TABLE_A = np.array([
    [[1, 2, 2, 2, 2, 3, 3, 3], [2, 2, 2, 2, 3, 3, 3, 3], [2, 3, 3, 3, 3, 3, 4, 4]],
    [[2, 3, 3, 3, 3, 4, 4, 4], [3, 3, 3, 3, 3, 4, 4, 4], [3, 4, 4, 4, 4, 4, 5, 5]],
    [[3, 3, 4, 4, 4, 4, 5, 5], [3, 4, 4, 4, 4, 4, 5, 5], [4, 4, 4, 4, 4, 5, 5, 5]],
    [[4, 4, 4, 4, 4, 5, 5, 5], [4, 4, 4, 4, 4, 5, 5, 5], [4, 4, 4, 5, 5, 5, 6, 6]],
    [[5, 5, 5, 5, 5, 6, 6, 7], [5, 6, 6, 6, 6, 7, 7, 7], [6, 6, 6, 7, 7, 7, 7, 8]],
    [[7, 7, 7, 7, 7, 8, 8, 9], [8, 8, 8, 8, 8, 9, 9, 9], [9, 9, 9, 9, 9, 9, 9, 9]],
]).reshape(6, 3, 4, 2)
# TABLE_B[neck-1] -> (trunk 1..6) x (legs 1..2)
RULA_TABLE_B = np.array([
    [1, 3, 2, 3, 3, 4, 5, 5, 6, 6, 7, 7],
    [2, 3, 2, 3, 4, 5, 5, 5, 6, 7, 7, 7],
    [3, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 7],
    [5, 5, 5, 6, 6, 7, 7, 7, 7, 7, 8, 8],
    [7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8],
    [8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9],
]).reshape(6, 6, 2)
# TABLE_C[min(wrist_arm,8)-1][min(neck_trunk_leg,7)-1]
RULA_TABLE_C = np.array([
    [1, 2, 3, 3, 4, 5, 5],
    [2, 2, 3, 4, 4, 5, 5],
    [3, 3, 3, 4, 4, 5, 6],
    [3, 3, 3, 4, 5, 6, 6],
    [4, 4, 4, 5, 6, 7, 7],
    [4, 4, 5, 6, 6, 7, 7],
    [5, 5, 6, 6, 7, 7, 7],
    [5, 5, 6, 7, 7, 7, 7],
])

TIERS = ["Low", "Medium", "High", "Very High"]

# Thresholds for the yes/no modifiers (degrees).
TRUNK_UPRIGHT_DEG = 5.0
TWIST_DEG = 20.0
SIDE_BEND_DEG = 15.0
NECK_SIDE_DEG = 20.0
ABDUCTION_DEG = 45.0
# The nose sits in front of the shoulder midpoint even with a neutral head.
NECK_NEUTRAL_DEG = 12.0
UNILATERAL_ANKLE_GAP = 0.30  # in torso lengths


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


def _dot(a, b):
    return (a * b).sum(axis=-1)


def _angle(a, b):
    return np.degrees(np.arccos(np.clip(_dot(_unit(a), _unit(b)), -1.0, 1.0)))


def _horizontal(v):
    return v * np.array([1.0, 0.0, 1.0])


def _asin_deg(x):
    return np.degrees(np.arcsin(np.clip(x, -1.0, 1.0)))


@dataclass
class JointAngles:
    """Degrees. Arm and knee fields have a trailing [right, left] axis."""
    trunk_flexion: np.ndarray       # + forward, - extension
    trunk_side_bend: np.ndarray     # absolute
    trunk_twist: np.ndarray         # absolute
    neck_flexion: np.ndarray        # + forward, - extension
    neck_side_bend: np.ndarray      # absolute
    upper_arm_elevation: np.ndarray  # 0 = hanging along trunk
    upper_arm_extension: np.ndarray  # bool: arm behind the body
    upper_arm_abduction: np.ndarray  # outward from the body
    elbow_flexion: np.ndarray       # 0 = straight
    knee_flexion: np.ndarray        # 0 = straight
    ankle_height_gap: np.ndarray    # in torso lengths


def _forgive_backward(flexion, margin):
    """Shrink backward (negative) angles toward zero by `margin` degrees."""
    return np.where(flexion < 0, np.minimum(flexion + margin, 0.0), flexion)


def joint_angles(joints, neck_neutral_deg=NECK_NEUTRAL_DEG):
    j = np.asarray(joints, dtype=np.float64)
    up = np.zeros(j.shape[:-2] + (3,))
    up[..., 1] = 1.0
    p = lambda i: j[..., i, :]

    # Pelvis frame (gravity-aligned): right, forward = up x right.
    hip_r = _unit(_horizontal(p(sk.R_HIP) - p(sk.L_HIP)))
    hip_f = _unit(np.cross(up, hip_r))
    trunk = _unit(p(sk.NECK) - p(sk.MID_HIP))
    trunk_len = np.linalg.norm(p(sk.NECK) - p(sk.MID_HIP), axis=-1)
    trunk_flex = np.degrees(np.arctan2(_dot(trunk, hip_f), _dot(trunk, up)))
    side = np.abs(_asin_deg(_dot(trunk, hip_r)))

    # Chest frame: trunk axis, shoulder line, chest forward.
    sho = p(sk.R_SHO) - p(sk.L_SHO)
    chest_r = _unit(sho - _dot(sho, trunk)[..., None] * trunk)
    chest_f = _unit(np.cross(trunk, chest_r))
    # Twist: shoulder line vs hip line, both seen along the trunk axis.
    hips = p(sk.R_HIP) - p(sk.L_HIP)
    hips_t = hips - _dot(hips, trunk)[..., None] * trunk
    twist = _angle(chest_r, hips_t)

    head = _unit(p(sk.NOSE) - p(sk.NECK))
    neck_flex = np.degrees(np.arctan2(_dot(head, chest_f), _dot(head, trunk))) - neck_neutral_deg
    neck_side = np.abs(_asin_deg(_dot(head, chest_r)))

    elev, ext, abd, elbow, knee = [], [], [], [], []
    for s, e, w, outward in ((sk.R_SHO, sk.R_ELB, sk.R_WRI, 1.0),
                             (sk.L_SHO, sk.L_ELB, sk.L_WRI, -1.0)):
        arm = _unit(p(e) - p(s))
        elev.append(_angle(arm, -trunk))
        lateral = _asin_deg(outward * _dot(arm, chest_r))
        ext.append((_dot(arm, chest_f) < 0) & (np.abs(lateral) < ABDUCTION_DEG))
        abd.append(lateral)
        elbow.append(_angle(p(e) - p(s), p(w) - p(e)))
    for h, k, a in ((sk.R_HIP, sk.R_KNEE, sk.R_ANK), (sk.L_HIP, sk.L_KNEE, sk.L_ANK)):
        knee.append(_angle(p(k) - p(h), p(a) - p(k)))
    gap = np.abs(p(sk.R_ANK)[..., 1] - p(sk.L_ANK)[..., 1]) / np.maximum(trunk_len, 1e-8)

    stack = lambda x: np.stack(x, axis=-1)
    return JointAngles(trunk_flex, side, twist, neck_flex, neck_side, stack(elev),
                       stack(ext), stack(abd), stack(elbow), stack(knee), gap)


# ---------------------------------------------------------------- REBA
def reba_trunk_score(flexion, twisted_or_bent=False):
    f = np.asarray(flexion, dtype=float)
    mag = np.abs(f)
    base = np.where(mag <= TRUNK_UPRIGHT_DEG, 1,
           np.where(f > 60, 4,
           np.where((f > 20) | (f < -20), 3, 2)))
    return np.clip(base + np.asarray(twisted_or_bent, dtype=int), 1, 5)


def reba_neck_score(flexion, twisted_or_bent=False):
    f = np.asarray(flexion, dtype=float)
    base = np.where((f > 20) | (f < -10), 2, 1)
    return np.clip(base + np.asarray(twisted_or_bent, dtype=int), 1, 3)


def reba_leg_score(max_knee_flexion, unilateral=False, seated=False):
    k = np.asarray(max_knee_flexion, dtype=float)
    base = np.where(np.asarray(unilateral), 2, 1)
    bend = np.where(k > 60, 2, np.where(k >= 30, 1, 0))
    if seated:
        bend = np.zeros_like(bend)
    return np.clip(base + bend, 1, 4)


def reba_upper_arm_score(elevation, extension=False, abducted=False,
                         shoulder_raised=False, supported=False):
    e = np.asarray(elevation, dtype=float)
    flexed = np.where(e <= 20, 1, np.where(e <= 45, 2, np.where(e <= 90, 3, 4)))
    extended = np.where(e <= 20, 1, 2)
    base = np.where(np.asarray(extension), extended, flexed)
    score = base + np.asarray(abducted, dtype=int) + int(shoulder_raised) - int(supported)
    return np.clip(score, 1, 6)


def reba_lower_arm_score(elbow_flexion):
    e = np.asarray(elbow_flexion, dtype=float)
    return np.where((e >= 60) & (e <= 100), 1, 2)


def reba_wrist_score(wrist_flexion=0.0, deviated_or_twisted=False):
    w = np.abs(np.asarray(wrist_flexion, dtype=float))
    return np.clip(np.where(w > 15, 2, 1) + np.asarray(deviated_or_twisted, dtype=int), 1, 3)


def reba_load_score(load_kg=0.0, shock=False):
    return (0 if load_kg < 5 else 1 if load_kg <= 10 else 2) + int(shock)


COUPLING = {"good": 0, "fair": 1, "poor": 2, "unacceptable": 3}


def score_reba(joints, load_kg=0.0, coupling="good", shock=False, activity=0,
               wrist_flexion=0.0, wrist_deviated=False, seated=False,
               neck_neutral_deg=NECK_NEUTRAL_DEG, arm_visible=(True, True),
               neck_visible=True, neck_back_margin_deg=0.0):
    """Return a dict of REBA sub-scores; ``score`` is the final 1-15 value.

    ``activity`` (0-3): +1 static >1 min, +1 repeated >4/min, +1 rapid change
    or unstable base. These need timing context, so the caller supplies it.
    Both arms are scored and the worse one is used.
    Arms ([right, left]) or a neck marked not visible score neutral, so a
    guessed position can never raise the risk.
    """
    a = joint_angles(joints, neck_neutral_deg)
    trunk = reba_trunk_score(a.trunk_flexion,
                             (a.trunk_twist > TWIST_DEG) | (a.trunk_side_bend > SIDE_BEND_DEG))
    neck = reba_neck_score(_forgive_backward(a.neck_flexion, neck_back_margin_deg),
                           a.neck_side_bend > NECK_SIDE_DEG)
    if not neck_visible:
        neck = np.ones_like(neck)
    unilateral = (a.ankle_height_gap > UNILATERAL_ANKLE_GAP) & (not seated)
    legs = reba_leg_score(a.knee_flexion.max(axis=-1), unilateral, seated)
    posture_a = REBA_TABLE_A[trunk - 1, neck - 1, legs - 1]
    score_a = np.clip(posture_a + reba_load_score(load_kg, shock), 1, 12)

    upper = reba_upper_arm_score(a.upper_arm_elevation, a.upper_arm_extension,
                                 (a.upper_arm_abduction > ABDUCTION_DEG))
    lower = reba_lower_arm_score(a.elbow_flexion)
    wrist = np.broadcast_to(reba_wrist_score(wrist_flexion, wrist_deviated), upper.shape)
    sides_b = np.where(arm_visible, REBA_TABLE_B[upper - 1, lower - 1, wrist - 1], 1)
    score_b = np.clip(sides_b.max(axis=-1) + COUPLING[coupling], 1, 12)

    score_c = REBA_TABLE_C[score_a - 1, score_b - 1]
    final = np.clip(score_c + int(np.clip(activity, 0, 3)), 1, 15)
    return {
        "score": final, "score_a": score_a, "score_b": score_b, "score_c": score_c,
        "trunk": trunk, "neck": neck, "legs": legs,
        "upper_arm": upper, "lower_arm": lower, "angles": a,
    }


def reba_tier(score):
    """Tier index 0..3: Low 1-3, Medium 4-7, High 8-10, Very High 11-15."""
    s = np.rint(np.asarray(score, dtype=float))
    return np.where(s <= 3, 0, np.where(s <= 7, 1, np.where(s <= 10, 2, 3)))


# ---------------------------------------------------------------- RULA
def rula_upper_arm_score(elevation, extension=False, abducted=False, supported=False):
    return reba_upper_arm_score(elevation, extension, abducted, supported=supported)


def rula_lower_arm_score(elbow_flexion, across_midline=False):
    return np.clip(reba_lower_arm_score(elbow_flexion)
                   + np.asarray(across_midline, dtype=int), 1, 3)


def rula_wrist_score(wrist_flexion=0.0, deviated=False):
    w = np.abs(np.asarray(wrist_flexion, dtype=float))
    base = np.where(w < 1, 1, np.where(w <= 15, 2, 3))
    return np.clip(base + np.asarray(deviated, dtype=int), 1, 4)


def rula_neck_score(flexion, twisted=False, side_bent=False):
    f = np.asarray(flexion, dtype=float)
    base = np.where(f < -10, 4, np.where(f <= 10, 1, np.where(f <= 20, 2, 3)))
    return np.clip(base + np.asarray(twisted, dtype=int)
                   + np.asarray(side_bent, dtype=int), 1, 6)


def rula_trunk_score(flexion, twisted=False, side_bent=False):
    f = np.abs(np.asarray(flexion, dtype=float))
    base = np.where(f <= TRUNK_UPRIGHT_DEG, 1, np.where(f <= 20, 2, np.where(f <= 60, 3, 4)))
    return np.clip(base + np.asarray(twisted, dtype=int)
                   + np.asarray(side_bent, dtype=int), 1, 6)


def rula_force_score(load_kg=0.0, static_or_repeated=False, shock=False):
    if shock or load_kg > 10:
        return 3
    if load_kg >= 2:
        return 2 if static_or_repeated else 1
    return 0


def score_rula(joints, load_kg=0.0, static_or_repeated=True, shock=False,
               wrist_flexion=0.0, wrist_deviated=False, wrist_twist=1,
               legs_supported=True, neck_neutral_deg=NECK_NEUTRAL_DEG,
               arm_visible=(True, True), neck_visible=True, neck_back_margin_deg=0.0):
    """Return RULA sub-scores; ``score`` is the grand score 1-7 (worse side)."""
    a = joint_angles(joints, neck_neutral_deg)
    upper = rula_upper_arm_score(a.upper_arm_elevation, a.upper_arm_extension,
                                 a.upper_arm_abduction > ABDUCTION_DEG)
    # Out to the side of the body also counts for the lower arm.
    lower = rula_lower_arm_score(a.elbow_flexion, a.upper_arm_abduction > ABDUCTION_DEG)
    wrist = np.broadcast_to(rula_wrist_score(wrist_flexion, wrist_deviated), upper.shape)
    sides = RULA_TABLE_A[upper - 1, lower - 1, wrist - 1, wrist_twist - 1]
    arm_posture = np.where(arm_visible, sides, 1).max(axis=-1)
    extra = int(static_or_repeated) + rula_force_score(load_kg, static_or_repeated, shock)
    wrist_arm = arm_posture + extra

    neck = rula_neck_score(_forgive_backward(a.neck_flexion, neck_back_margin_deg),
                           side_bent=a.neck_side_bend > NECK_SIDE_DEG)
    if not neck_visible:
        neck = np.ones_like(neck)
    trunk = rula_trunk_score(a.trunk_flexion, a.trunk_twist > TWIST_DEG,
                             a.trunk_side_bend > SIDE_BEND_DEG)
    legs = 1 if legs_supported else 2
    ntl = RULA_TABLE_B[neck - 1, trunk - 1, legs - 1] + extra

    final = RULA_TABLE_C[np.clip(wrist_arm, 1, 8) - 1, np.clip(ntl, 1, 7) - 1]
    return {
        "score": final, "wrist_arm": wrist_arm, "neck_trunk_leg": ntl,
        "upper_arm": upper, "lower_arm": lower, "neck": neck, "trunk": trunk, "angles": a,
    }


def rula_tier(score):
    """Tier index 0..3 from the RULA action levels: 1-2, 3-4, 5-6, 7."""
    s = np.rint(np.asarray(score, dtype=float))
    return np.where(s <= 2, 0, np.where(s <= 4, 1, np.where(s <= 6, 2, 3)))
