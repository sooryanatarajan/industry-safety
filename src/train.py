"""Train on CP3D Subjects 1-4, validate on Subjects 5-6.

    python -m src.train [--epochs 30]
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import reba_rules as rr
from .cp3d_loader import TRAIN_SUBJECTS, VAL_SUBJECTS, load_splits
from .model import ErgoSenseNet
from .pinn_loss import PINNLoss, spinal_torque

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "checkpoints" / "ergosense_stgcn_pinn.pt"
LOG_CSV = ROOT / "logs" / "train_log.csv"
SUMMARY = ROOT / "logs" / "train_summary.json"


@torch.no_grad()
def evaluate(net, loader, device):
    net.eval()
    scores, preds, tiers, pose_err, copy_err, torque_err = [], [], [], [], [], []
    for x, clean, score in loader:
        x, clean = x.to(device), clean.to(device)
        out = net(x)
        scores.append(score.numpy())
        preds.append(out["score"].cpu().numpy())
        tiers.append(out["tier_logits"].argmax(-1).cpu().numpy())
        target = clean[:, :, 1:]
        pose_err.append((out["next_pose"] - target).norm(dim=1).mean((1, 2)).cpu().numpy())
        copy_err.append((clean[:, :, :-1] - target).norm(dim=1).mean((1, 2)).cpu().numpy())
        true_torque = spinal_torque(clean[:, :, -2])
        torque_err.append((out["torque"] * 100 - true_torque).abs().cpu().numpy())
    y, p, t = map(np.concatenate, (scores, preds, tiers))
    true_tier = rr.reba_tier(y)
    recalls = {rr.TIERS[i]: float((t[true_tier == i] == i).mean())
               for i in range(4) if (true_tier == i).any()}
    return {
        "mae": float(np.abs(y - p).mean()),
        "tier_acc": float((t == true_tier).mean()),
        "balanced_tier_acc": float(np.mean(list(recalls.values()))),
        "tier_recall": recalls,
        "next_pose_error": float(np.concatenate(pose_err).mean()),
        "copy_last_frame_error": float(np.concatenate(copy_err).mean()),
        "torque_mae_nm": float(np.concatenate(torque_err).mean()),
    }


def train(epochs=30, batch_size=128, lr=1e-3, seed=0, checkpoint=CHECKPOINT):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_ds, val_ds = load_splits()
    train_dl = DataLoader(train_ds, batch_size, shuffle=True, drop_last=True,
                          pin_memory=device == "cuda")
    val_dl = DataLoader(val_ds, 256, pin_memory=device == "cuda")
    print(f"device={device}  train={len(train_ds)} {train_ds.tier_counts()}")
    print(f"val={len(val_ds)} {val_ds.tier_counts()}")

    # Naive baselines: always predict the training mean / majority tier.
    mean_score = float(train_ds.scores.mean())
    majority = max(range(4), key=lambda i: list(train_ds.tier_counts().values())[i])
    y_val = val_ds.scores.numpy()
    baseline = {"mae": float(np.abs(y_val - mean_score).mean()),
                "tier_acc": float((rr.reba_tier(y_val) == majority).mean())}
    print(f"constant baseline: MAE {baseline['mae']:.3f}  tier acc {baseline['tier_acc']:.3f}")

    net = ErgoSenseNet().to(device)
    loss_fn = PINNLoss()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, epochs=epochs,
                                                steps_per_epoch=len(train_dl))
    LOG_CSV.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best = None
    with open(LOG_CSV, "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "train_loss", "l_reba", "l_bone", "l_torque", "l_smooth",
                      "l_pose", "val_mae", "val_tier_acc", "val_balanced_acc",
                      "val_next_pose_error", "val_torque_mae_nm", "seconds"])
        for epoch in range(1, epochs + 1):
            net.train()
            t0, total, parts_sum = time.time(), 0.0, {}
            for x, clean, score in train_dl:
                x, clean, score = (a.to(device, non_blocking=True) for a in (x, clean, score))
                loss, parts = loss_fn(net(x), clean, score)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
                sched.step()
                total += loss.item()
                for k, v in parts.items():
                    parts_sum[k] = parts_sum.get(k, 0.0) + v.item()
            n = len(train_dl)
            m = evaluate(net, val_dl, device)
            log.writerow([epoch, total / n] +
                         [parts_sum[k] / n for k in ("reba", "bone", "torque", "smooth", "pose")] +
                         [m["mae"], m["tier_acc"], m["balanced_tier_acc"],
                          m["next_pose_error"], m["torque_mae_nm"], time.time() - t0])
            f.flush()
            print(f"epoch {epoch:3d}  loss {total / n:7.3f}  val MAE {m['mae']:.3f}  "
                  f"tier acc {m['tier_acc']:.3f}  bal {m['balanced_tier_acc']:.3f}  "
                  f"pose {m['next_pose_error']:.4f}  torque {m['torque_mae_nm']:.1f}Nm  "
                  f"({time.time() - t0:.0f}s)", flush=True)
            if best is None or m["mae"] < best["mae"]:
                best = {**m, "epoch": epoch}
                torch.save({"model": net.state_dict(), "metrics": best,
                            "train_subjects": TRAIN_SUBJECTS,
                            "val_subjects": VAL_SUBJECTS}, checkpoint)

    summary = {"best": best, "final": m, "constant_baseline": baseline,
               "train_windows": len(train_ds), "val_windows": len(val_ds),
               "train_tiers": train_ds.tier_counts(), "val_tiers": val_ds.tier_counts()}
    SUMMARY.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


def load_model(checkpoint=CHECKPOINT, device="cpu"):
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    net = ErgoSenseNet().to(device)
    net.load_state_dict(ckpt["model"])
    return net.eval(), ckpt["metrics"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    train(args.epochs, args.batch_size, args.lr)
