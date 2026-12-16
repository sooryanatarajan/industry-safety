"""Turn a window of joints into the numbers shown on the dashboard.

The published REBA/RULA rules are the score that drives alerts. The neural
network's estimate is shown beside it for comparison only.
"""
import numpy as np
import torch

from . import reba_rules as rr
from . import skeleton as sk
from .advice import part_levels
from .pinn_loss import spinal_torque
from .train import CHECKPOINT, load_model

# Without calibration, this much wrist bend is treated as measurement noise.
WRIST_NOISE_DEG = 10.0
# On a webcam, "head tipped back" is easy to misread and RULA scores it harshly.
# Backward readings are forgiven by this much after calibration, and ignored
# without it, because the neutral head position is then only a guess.
NECK_BACK_MARGIN_DEG = 10.0


def load_network():
    if not CHECKPOINT.exists():
        return None
    return load_model(CHECKPOINT)[0]


def assess(window, scorer="reba", load_kg=0.0, coupling="good", activity=0,
           neck_neutral_deg=rr.NECK_NEUTRAL_DEG, legs_visible=True, network=None,
           hidden=(), wrist_angles=None, calibration=None, webcam=False):
    """window: [T,15,3] normalised joints, newest last.

    hidden: body parts the camera cannot see ("head", "right arm", "left arm",
    "hips", "legs"). They are not scored. Returns None for REBA when the hips are
    hidden, because the trunk angle (the core of the score) would be a guess.
    """
    window = np.asarray(window, dtype=np.float32)
    trunk_known = "hips" not in hidden
    if not trunk_known and scorer == "reba":
        return None
    if calibration is not None:
        window = calibration.apply(window)
        neck_neutral_deg = calibration.neck_neutral_deg
    if not trunk_known:
        window = sk.assume_upright_trunk(window)
    neck_margin = 0.0
    if webcam:
        neck_margin = NECK_BACK_MARGIN_DEG if calibration is not None else 180.0
    legs_visible = legs_visible and "legs" not in hidden
    arm_visible = ("right arm" not in hidden, "left arm" not in hidden)
    neck_visible = "head" not in hidden

    wrist = np.zeros(2)
    if wrist_angles is not None:
        neutral = (calibration.wrist_offset_deg if calibration is not None
                   else np.full(2, WRIST_NOISE_DEG))
        wrist = np.maximum(np.nan_to_num(np.asarray(wrist_angles, dtype=float)
                                         - neutral, nan=0.0), 0.0)
    recent = window[-5:]  # median of the last few frames steadies the readout
    if scorer == "rula":
        r = rr.score_rula(recent, load_kg=load_kg, static_or_repeated=True,
                          neck_neutral_deg=neck_neutral_deg, wrist_flexion=wrist,
                          arm_visible=arm_visible, neck_visible=neck_visible,
                          neck_back_margin_deg=neck_margin)
        score = int(np.rint(np.median(r["score"])))
        tier = int(rr.rula_tier(score))
    else:
        # Unseen legs are scored neutral instead of trusting guessed positions.
        r = rr.score_reba(recent, load_kg=load_kg, coupling=coupling, activity=activity,
                          seated=not legs_visible, neck_neutral_deg=neck_neutral_deg,
                          wrist_flexion=wrist, arm_visible=arm_visible,
                          neck_visible=neck_visible, neck_back_margin_deg=neck_margin)
        score = int(np.rint(np.median(r["score"])))
        tier = int(rr.reba_tier(score))

    last = torch.from_numpy(window[-1]).T
    out = {
        "scorer": scorer, "score": score, "tier": tier, "tier_name": rr.TIERS[tier],
        "torque_nm": float(spinal_torque(last, load_kg=load_kg)) if trunk_known else None,
        "wrist_bend": float(wrist.max()),
        "trunk_flexion": float(np.median(r["angles"].trunk_flexion)),
        "trunk_twist": float(np.median(r["angles"].trunk_twist)) if trunk_known else None,
        "knee_flexion": float(np.median(r["angles"].knee_flexion.max(-1))),
        "load_kg": float(load_kg),
        # A limb is never shown red while the whole posture is rated Low.
        "parts": {name: (None if lvl is None else min(lvl, 1 if tier == 0 else 2))
                  for name, lvl in part_levels(r, scorer, hidden, trunk_known).items()},
        "neck_flexion": float(np.median(r["angles"].neck_flexion)),
        "arm_elevation": (float(np.median(np.where(
            arm_visible, r["angles"].upper_arm_elevation, 0.0).max(-1)))
            if any(arm_visible) else None),
        "model_score": None, "model_torque_nm": None,
    }
    # The network was trained on unloaded REBA, so it is not shown for RULA.
    if network is not None and scorer == "reba" and len(window) == sk.WINDOW:
        x = torch.from_numpy(window).permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            pred = network(x)
        out["model_score"] = float(pred["score"][0])
        out["model_torque_nm"] = float(pred["torque"][0]) * 100.0
    return out
