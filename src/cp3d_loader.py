"""CP3D -> 15-joint, T=30 windows labelled with REBA.

Subject-disjoint split: Subjects 1-4 train, Subjects 5-6 validation.
Each sample:
    x      [3, 30, 15]  normalised input (sigma=0.015 jitter when training)
    clean  [3, 31, 15]  the same frames without jitter, plus the next frame
    score  float        mean REBA over the 30 input frames (1-15)
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from . import reba_rules as rr
from . import skeleton as sk

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "CP3D"
CACHE_DIR = ROOT / "data" / "cache"
TRAIN_SUBJECTS = (1, 2, 3, 4)
VAL_SUBJECTS = (5, 6)
FRAME_STEP = 2      # use every 2nd frame
STRIDE = 10         # between window starts, in subsampled frames
JITTER_SIGMA = 0.015


def load_subject(subject, data_dir=DATA_DIR, cache_dir=CACHE_DIR):
    """Return {action_name: (frames [N,15,3] normalised, reba [N])}.

    Parsing the JSON is slow, so the result is cached as .npz.
    """
    cache = Path(cache_dir) / f"subject{subject}_step{FRAME_STEP}.npz"
    source = Path(data_dir) / f"Subject {subject}_CVRE_subject{subject}_joint_3d.json"
    if cache.exists() and cache.stat().st_mtime >= source.stat().st_mtime:
        z = np.load(cache)
        names = sorted({k.split("|")[0] for k in z.files})
        return {n: (z[f"{n}|x"], z[f"{n}|y"]) for n in names}

    with open(source) as f:
        joints = json.load(f)
    with open(Path(data_dir) / f"Subject {subject}_CVRE_subject{subject}_data.json") as f:
        meta = json.load(f)
    action_names = {str(im["action_idx"]): im["action_name"] for im in meta["images"]}

    out, arrays = {}, {}
    for idx, frames in joints.items():
        keys = sorted(frames, key=int)[::FRAME_STEP]
        raw = np.array([frames[k] for k in keys])
        canon = sk.cp3d_to_canonical(raw)
        reba = rr.score_reba(canon)["score"].astype(np.float32)
        x = sk.normalize(canon)
        name = action_names.get(idx, f"action{idx}")
        out[name] = (x, reba)
        arrays[f"{name}|x"], arrays[f"{name}|y"] = x, reba
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **arrays)
    return out


class CP3DWindows(Dataset):
    def __init__(self, subjects, train=False, stride=STRIDE, data_dir=DATA_DIR,
                 cache_dir=CACHE_DIR):
        self.train = train
        self.subjects = tuple(subjects)
        clips, labels, index = [], [], []
        offset = 0
        for s in self.subjects:
            for _, (x, y) in sorted(load_subject(s, data_dir, cache_dir).items()):
                # Windows never cross an action or subject boundary.
                for start in range(0, len(x) - sk.WINDOW, stride):
                    index.append(offset + start)
                    labels.append(y[start:start + sk.WINDOW].mean())
                clips.append(x)
                offset += len(x)
        self.frames = torch.from_numpy(np.concatenate(clips))       # [N,15,3]
        self.index = np.array(index)
        self.scores = torch.tensor(np.array(labels), dtype=torch.float32)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        s = self.index[i]
        clean = self.frames[s:s + sk.WINDOW + 1].permute(2, 0, 1)   # [3,31,15]
        x = clean[:, :sk.WINDOW].clone()
        if self.train:
            # Random heading (REBA is unchanged by yaw), then sensor-like jitter.
            th = float(torch.rand(1)) * 2 * np.pi
            c, sn = np.cos(th), np.sin(th)
            rot = torch.tensor([[c, 0, sn], [0, 1, 0], [-sn, 0, c]], dtype=torch.float32)
            clean = torch.einsum("ab,btv->atv", rot, clean)
            x = clean[:, :sk.WINDOW] + torch.randn(3, sk.WINDOW, sk.NUM_JOINTS) * JITTER_SIGMA
        return x, clean.contiguous(), self.scores[i]

    def tier_counts(self):
        tiers = rr.reba_tier(self.scores.numpy())
        return {name: int((tiers == i).sum()) for i, name in enumerate(rr.TIERS)}


def load_splits(**kwargs):
    return (CP3DWindows(TRAIN_SUBJECTS, train=True, **kwargs),
            CP3DWindows(VAL_SUBJECTS, train=False, **kwargs))


if __name__ == "__main__":
    train, val = load_splits()
    for name, ds in (("train S1-4", train), ("val S5-6", val)):
        x, clean, score = ds[0]
        batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=8)))
        print(f"{name}: {len(ds)} windows, batch x {tuple(batch[0].shape)}, "
              f"clean {tuple(batch[1].shape)}")
        print(f"  tiers {ds.tier_counts()}  score mean {ds.scores.mean():.2f} "
              f"range [{ds.scores.min():.1f}, {ds.scores.max():.1f}]")
