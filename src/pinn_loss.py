"""Physics-informed loss and the static L5/S1 torque model.

L = L_REBA + l1*L_bone_length + l2*L_spinal_torque + l3*L_kinematic_smoothness
    + w_pose * L_next_pose

L_next_pose is the data term that gives the next-frame head its target; the
three physics terms keep that prediction anatomically and mechanically sane.
"""
import torch
from torch import nn
from torch.nn import functional as F

from . import skeleton as sk

GRAVITY = 9.81
DEFAULT_BODY_MASS_KG = 70.0
DEFAULT_TORSO_M = 0.50   # joints are in torso lengths; this restores metres


def spinal_torque(joints, body_mass_kg=DEFAULT_BODY_MASS_KG, load_kg=0.0,
                  torso_m=DEFAULT_TORSO_M):
    """Static flexion moment about L5/S1 in Nm. joints: [..., 3, V] (Y up).

    Gravity moment = g * |horizontal first moment| of everything above L5/S1
    (segment masses from standard anthropometric fractions, plus hand load).
    A screening estimate: it ignores acceleration and muscle co-contraction.
    """
    p = lambda i: joints[..., :, i]
    l5s1 = p(sk.MID_HIP) + 0.1 * (p(sk.NECK) - p(sk.MID_HIP))
    mid = lambda a, b, f=0.5: p(a) + f * (p(b) - p(a))
    segments = [
        (0.081, mid(sk.NECK, sk.NOSE, 0.8)),          # head + neck
        (0.355, mid(sk.MID_HIP, sk.NECK, 0.60)),      # thorax + abdomen
        (0.028, mid(sk.R_SHO, sk.R_ELB)), (0.028, mid(sk.L_SHO, sk.L_ELB)),
        (0.022, mid(sk.R_ELB, sk.R_WRI, 0.6)), (0.022, mid(sk.L_ELB, sk.L_WRI, 0.6)),
    ]
    moment = sum(frac * body_mass_kg * (pos - l5s1) for frac, pos in segments)
    if load_kg:
        moment = moment + load_kg * (mid(sk.R_WRI, sk.L_WRI) - l5s1)
    horizontal = moment[..., [0, 2]]
    return GRAVITY * torso_m * torch.sqrt((horizontal ** 2).sum(-1) + 1e-8)


def bone_lengths(seq):
    """seq [B,3,T,V] -> [B,T,num_bones]."""
    parents = [p for p, _ in sk.BONES]
    children = [c for _, c in sk.BONES]
    return torch.linalg.vector_norm(seq[..., children] - seq[..., parents], dim=1)


class PINNLoss(nn.Module):
    def __init__(self, lambda_bone=10.0, lambda_torque=1.0, lambda_smooth=1.0,
                 pose_weight=50.0, tier_weight=0.5):
        super().__init__()
        self.lambda_bone = lambda_bone
        self.lambda_torque = lambda_torque
        self.lambda_smooth = lambda_smooth
        self.pose_weight = pose_weight
        self.tier_weight = tier_weight

    def forward(self, out, clean, score):
        """clean: [B,3,T+1,V] jitter-free frames; score: [B] REBA labels."""
        current, target = clean[:, :, :-1], clean[:, :, 1:]
        pred = out["next_pose"]

        rounded = score.round()
        tier = (rounded > 3).long() + (rounded > 7).long() + (rounded > 10).long()
        l_reba = (F.smooth_l1_loss(out["score"], score)
                  + self.tier_weight * F.cross_entropy(out["tier_logits"], tier))
        l_pose = F.mse_loss(pred, target)
        l_bone = F.mse_loss(bone_lengths(pred), bone_lengths(current))

        # Torque head must agree with statics of the current frame, and the
        # predicted skeleton must imply the same torque as the real next one.
        last = lambda s: spinal_torque(s[:, :, -1]) / 100.0
        l_torque = (F.smooth_l1_loss(out["torque"], last(current))
                    + F.smooth_l1_loss(last(pred), last(target)))

        accel = pred[:, :, 2:] - 2 * pred[:, :, 1:-1] + pred[:, :, :-2]
        l_smooth = (accel ** 2).mean()

        total = (l_reba + self.lambda_bone * l_bone + self.lambda_torque * l_torque
                 + self.lambda_smooth * l_smooth + self.pose_weight * l_pose)
        parts = {"reba": l_reba, "bone": l_bone, "torque": l_torque,
                 "smooth": l_smooth, "pose": l_pose}
        return total, {k: v.detach() for k, v in parts.items()}
