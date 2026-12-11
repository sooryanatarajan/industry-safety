"""Turn a window of joints into the numbers shown on the dashboard.

The published REBA/RULA rules are the score that drives alerts. The neural
network's estimate is shown beside it for comparison only.
"""
import numpy as np
import torch

from . import reba_rules as rr
from . import skeleton as sk
from .pinn_loss import spinal_torque
from .train import CHECKPOINT, load_model


def load_network():
    if not CHECKPOINT.exists():
        return None
    return load_model(CHECKPOINT)[0]


def assess(window, scorer="reba", load_kg=0.0, coupling="good", activity=0,
           neck_neutral_deg=rr.NECK_NEUTRAL_DEG, legs_visible=True, network=None):
    """window: [T,15,3] normalised joints, newest last."""
    window = np.asarray(window, dtype=np.float32)
    recent = window[-5:]  # median of the last few frames steadies the readout
    if scorer == "rula":
        r = rr.score_rula(recent, load_kg=load_kg, static_or_repeated=True,
                          neck_neutral_deg=neck_neutral_deg)
        score = int(np.rint(np.median(r["score"])))
        tier = int(rr.rula_tier(score))
    else:
        # Unseen legs are scored neutral instead of trusting guessed positions.
        r = rr.score_reba(recent, load_kg=load_kg, coupling=coupling, activity=activity,
                          seated=not legs_visible, neck_neutral_deg=neck_neutral_deg)
        score = int(np.rint(np.median(r["score"])))
        tier = int(rr.reba_tier(score))

    last = torch.from_numpy(window[-1]).T
    out = {
        "scorer": scorer, "score": score, "tier": tier, "tier_name": rr.TIERS[tier],
        "torque_nm": float(spinal_torque(last, load_kg=load_kg)),
        "trunk_flexion": float(np.median(r["angles"].trunk_flexion)),
        "neck_flexion": float(np.median(r["angles"].neck_flexion)),
        "arm_elevation": float(np.median(r["angles"].upper_arm_elevation.max(-1))),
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
