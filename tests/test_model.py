import pytest
import torch

from src import skeleton as sk
from src.model import ErgoSenseNet, adjacency_matrix
from src.pinn_loss import PINNLoss, bone_lengths, spinal_torque


def test_adjacency():
    a = adjacency_matrix()
    assert a.shape == (15, 15)
    assert torch.equal(a, a.T)
    assert int(a.sum()) == 2 * 14  # a tree over 15 joints
    # connected: every joint is reachable within 14 hops
    reach = torch.matrix_power(a + torch.eye(15), 14)
    assert (reach > 0).all()


def test_forward_backward_all_gradients_flow():
    torch.manual_seed(0)
    net = ErgoSenseNet()
    x = torch.randn(4, 3, 30, 15)
    clean = torch.randn(4, 3, 31, 15)
    out = net(x)
    assert out["score"].shape == (4,)
    assert out["tier_logits"].shape == (4, 4)
    assert out["next_pose"].shape == (4, 3, 30, 15)
    assert out["torque"].shape == (4,)
    assert ((out["score"] >= 1) & (out["score"] <= 15)).all()
    loss, parts = PINNLoss()(out, clean, torch.tensor([2.0, 5.0, 9.0, 12.0]))
    assert torch.isfinite(loss)
    assert set(parts) == {"reba", "bone", "torque", "smooth", "pose"}
    loss.backward()
    dead = [n for n, p in net.named_parameters()
            if p.grad is None or not torch.isfinite(p.grad).all() or p.grad.abs().sum() == 0]
    assert not dead, f"no gradient: {dead}"


def test_next_pose_head_is_causal():
    net = ErgoSenseNet().eval()
    x = torch.randn(1, 3, 30, 15)
    y = x.clone()
    y[:, :, 20:] += 1.0  # change the future
    with torch.no_grad():
        a, b = net(x)["next_pose"], net(y)["next_pose"]
    assert torch.allclose(a[:, :, :20], b[:, :, :20], atol=1e-5)


def test_torque_rises_with_bending_and_load(pose):
    def t(**kw):
        load = kw.pop("load", 0.0)
        j = torch.tensor(sk.normalize(pose(**kw))).T  # [3,V]
        return float(spinal_torque(j, load_kg=load))

    upright, bent = t(upper_arm=0), t(trunk=80)
    assert bent > upright + 60
    assert 80 < bent < 250  # plausible Nm for an unloaded deep bend
    # Arms hanging vertically hold the load well in front of the spine.
    reach = dict(trunk=80, upper_arm=80, elbow=0)
    assert t(**reach, load=15) > t(**reach) + 50


def test_bone_length_term_is_zero_for_rigid_motion():
    seq = torch.randn(2, 3, 5, 15)
    assert torch.allclose(bone_lengths(seq), bone_lengths(seq + 3.0), atol=1e-5)
