import numpy as np
import pytest

from src import ppo_rotation as pr
from src.shift_engine import REST, USE_CASES, ShiftState

pytestmark = pytest.mark.skipif(
    not all(pr.model_path(k).exists() for k in USE_CASES),
    reason="run `python -m src.ppo_rotation` first")


@pytest.fixture(scope="module")
def models():
    return {k: pr.load_ppo(k) for k in USE_CASES}


def random_states(key, n, seed=0):
    """Mid-shift states with random discomfort/refusal flags."""
    rng = np.random.default_rng(seed)
    for _ in range(n):
        state = ShiftState(USE_CASES[key])
        for _ in range(rng.integers(0, 8)):
            state.apply(tuple(int(s) for s in
                              pr.ACTIONS[rng.choice(np.flatnonzero(pr.action_mask(state)))]))
        for _ in range(rng.integers(1, 6)):
            state.block(rng.integers(4), rng.integers(4))
        yield state


@pytest.mark.parametrize("key", "ABC")
def test_untrained_or_flagged_stations_have_exactly_zero_probability(models, key):
    for state in random_states(key, 60):
        probs = pr.station_probabilities(models[key], state)
        forbidden = ~state.allowed()
        assert (probs[forbidden] == 0.0).all()


@pytest.mark.parametrize("key", "ABC")
def test_chosen_actions_are_always_valid(models, key):
    for state in random_states(key, 60, seed=1):
        state.validate(pr.ppo_policy(models[key])(state))  # raises if not allowed


@pytest.mark.parametrize("key", "ABC")
def test_ppo_beats_unrotated_by_about_42_percent(models, key):
    r = pr.compare(key, models[key])
    assert r["unrotated"] == pytest.approx(691.2, abs=0.1)
    assert r["ppo_reduction_vs_unrotated_pct"] >= 38


@pytest.mark.parametrize("key", "BC")
def test_ppo_beats_greedy_where_greedy_is_not_optimal(models, key):
    r = pr.compare(key, models[key])
    assert r["masked_ppo"] < r["greedy"]


def test_ppo_matches_greedy_on_warehouse_where_greedy_is_optimal(models):
    # Only two independent pair-swaps exist, so simple alternation is optimal.
    r = pr.compare("A", models["A"])
    assert r["masked_ppo"] <= r["greedy"] + 1e-6
