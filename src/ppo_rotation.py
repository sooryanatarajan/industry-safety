"""Masked PPO job rotation, 4 workers x 4 stations x 8 hours.

An action is a whole hour's placement (station or relief for each worker). The
mask removes every placement that puts someone on a station they are not trained
for, that breaks the swap rules, or that they flagged/refused, so such moves
have exactly zero probability. Relief is only allowed when no fuller placement
exists.

    python -m src.ppo_rotation            # train all three presets
"""
import argparse
import itertools
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

from .shift_engine import (N_STATIONS, N_WORKERS, REST, SHIFT_SLOTS, USE_CASES,
                           ShiftState)

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_DIR = ROOT / "checkpoints"
RESULTS = ROOT / "logs" / "rotation_results.json"

ACTIONS = np.array([
    a for a in itertools.product(range(-1, N_STATIONS), repeat=N_WORKERS)
    if len([s for s in a if s != REST]) == len({s for s in a if s != REST})
])
_PLACED = ACTIONS != REST
_N_PLACED = _PLACED.sum(1)


def action_mask(state):
    allowed = state.allowed()
    ok = np.where(_PLACED, allowed[np.arange(N_WORKERS), np.maximum(ACTIONS, 0)], True)
    valid = ok.all(1)
    # Cover as many stations as safely possible (all-relief is always valid).
    return valid & (_N_PLACED == _N_PLACED[valid].max())


def observation(state):
    last = np.zeros((N_WORKERS, N_STATIONS + 1), dtype=np.float32)
    last[np.arange(N_WORKERS), state.last] = 1.0   # REST (-1) -> last column
    return np.concatenate([
        state.cumulative / 500.0,
        state.allowed().ravel(),
        last.ravel(),
        state.consecutive / SHIFT_SLOTS,
        [state.slot / SHIFT_SLOTS],
    ]).astype(np.float32)


class RotationEnv(gym.Env):
    def __init__(self, use_case, flag_probability=0.0):
        self.state = ShiftState(use_case)
        self.flag_probability = flag_probability
        self.action_space = gym.spaces.Discrete(len(ACTIONS))
        self.observation_space = gym.spaces.Box(0.0, 5.0, observation(self.state).shape,
                                                np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.state.reset()
        # Some training shifts start with a flagged station so the policy copes.
        if self.np_random.random() < self.flag_probability:
            for _ in range(self.np_random.integers(1, 3)):
                self.state.block(self.np_random.integers(N_WORKERS),
                                 self.np_random.integers(N_STATIONS))
        return observation(self.state), {}

    def action_masks(self):
        return action_mask(self.state)

    def step(self, action):
        peak, spread = self.state.peak, self.state.cumulative.std()
        self.state.apply(tuple(int(s) for s in ACTIONS[action]))
        # Sums to -(final peak) (plus a small fairness term) over the shift.
        reward = -(self.state.peak - peak) / 50.0 - 0.1 * (self.state.cumulative.std() - spread) / 50.0
        return observation(self.state), float(reward), self.state.done, False, {}


# ---------------------------------------------------------------- strategies
def unrotated_policy(state):
    return state.status_quo() if state.slot else tuple(
        h if state.allowed()[w, h] else REST for w, h in enumerate(state.use_case.home))


def greedy_policy(state):
    """Most-strained worker gets the lightest station available, and so on."""
    order = np.argsort(-state.cumulative, kind="stable")
    rate = np.append(state.rates, 0.0)             # index -1 = relief
    candidates = ACTIONS[action_mask(state)]
    best = min(candidates, key=lambda a: tuple(rate[a[w]] for w in order))
    return tuple(int(s) for s in best)


def ppo_policy(model):
    def policy(state):
        a, _ = model.predict(observation(state), action_masks=action_mask(state),
                             deterministic=True)
        return tuple(int(s) for s in ACTIONS[int(a)])
    return policy


def simulate(use_case, policy, blocked=()):
    state = ShiftState(use_case)
    for w, s in blocked:
        state.block(w, s)
    while not state.done:
        state.apply(policy(state))
    return state


def station_probabilities(model, state):
    """[W,S] probability the policy puts worker w on station s this hour."""
    import torch
    obs, _ = model.policy.obs_to_tensor(observation(state))
    with torch.no_grad():
        dist = model.policy.get_distribution(obs, action_masks=action_mask(state)[None])
    p = dist.distribution.probs[0].cpu().numpy()
    out = np.zeros((N_WORKERS, N_STATIONS))
    for w in range(N_WORKERS):
        for s in range(N_STATIONS):
            out[w, s] = p[ACTIONS[:, w] == s].sum()
    return out


# ---------------------------------------------------------------- training
def model_path(key):
    return CHECKPOINT_DIR / f"ppo_rotation_{key}.zip"


def train_ppo(key, timesteps=200_000, seed=0, save=True, verbose=0):
    env = ActionMasker(RotationEnv(USE_CASES[key], flag_probability=0.25),
                       lambda e: e.unwrapped.action_masks())
    model = MaskablePPO("MlpPolicy", env, seed=seed, device="cpu", verbose=verbose,
                        n_steps=1024, batch_size=256, gamma=1.0, gae_lambda=0.95,
                        ent_coef=0.02, learning_rate=lambda p: 1e-4 + 9e-4 * p,
                        policy_kwargs=dict(net_arch=[128, 128]))
    model.learn(total_timesteps=timesteps)
    if save:
        CHECKPOINT_DIR.mkdir(exist_ok=True)
        model.save(model_path(key))
    return model


def load_ppo(key):
    return MaskablePPO.load(model_path(key), device="cpu")


def compare(key, model):
    uc = USE_CASES[key]
    peaks = {name: simulate(uc, policy).peak for name, policy in
             (("unrotated", unrotated_policy), ("greedy", greedy_policy),
              ("masked_ppo", ppo_policy(model)))}
    base = peaks["unrotated"]
    return {**{k: round(v, 1) for k, v in peaks.items()},
            "ppo_reduction_vs_unrotated_pct": round(100 * (base - peaks["masked_ppo"]) / base, 1),
            "ppo_reduction_vs_greedy_pct": round(
                100 * (peaks["greedy"] - peaks["masked_ppo"]) / peaks["greedy"], 1)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=200_000)
    ap.add_argument("--use-case", choices=sorted(USE_CASES), nargs="*",
                    default=sorted(USE_CASES))
    args = ap.parse_args()
    results = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    for key in args.use_case:
        results[key] = compare(key, train_ppo(key, args.timesteps))
        print(key, USE_CASES[key].name, results[key], flush=True)
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(results, indent=2))
