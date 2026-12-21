"""Unit tests for ElasticTreeGreedyAgent causality/behavior and academic benchmark helpers."""

from __future__ import annotations

import numpy as np
import pytest

from src.agents.baselines import (
    ElasticTreeGreedyAgent,
    OSPFBaselineAgent,
    StaticHeuristicAgent,
    ThresholdLoadAgent,
)
from src.agents.hybrid_dc_pipeline import load_hybrid_dc_splits
from src.data.dc_traffic_loader import SplitLeakageError
from src.env.green_network_env import GreenNetworkEnv
from scripts.run_academic_rl_benchmark import (
    DEFAULT_TEST_SEEDS,
    bootstrap_ci_95,
    build_academic_regimes,
    paired_statistical_comparison,
)


def _make_obs(env: GreenNetworkEnv, core_util: float, peak_util: float | None = None) -> np.ndarray:
    """Constructs a synthetic observation vector with specified core-link utilization."""
    n_cores = len(env.core_switches)
    n_links = len(env.links)
    obs = np.zeros(n_cores + n_links + 3, dtype=np.float32)
    obs[:n_cores] = 1.0
    core_set = set(env.core_switches)
    for idx, (u, v) in enumerate(env.links):
        if u in core_set or v in core_set:
            obs[n_cores + idx] = float(core_util)
    if peak_util is not None and n_links > 0:
        obs[n_cores] = float(peak_util)
    obs[-3] = 1.0
    obs[-2] = float(core_util)
    obs[-1] = 0.5
    return obs


def test_elastictree_is_strictly_causal_and_stores_no_env_ref():
    env = GreenNetworkEnv(topology_type="fattree_k4", k=4)
    agent = ElasticTreeGreedyAgent(env=env, target_utilization=0.75, headroom_factor=1.15, min_dwell_steps=2)

    # Must not retain a live reference to env (prevents any future-state lookahead)
    assert not hasattr(agent, "env")

    # Deterministic given identical observation history
    obs_low = _make_obs(env, core_util=0.05)
    a1 = agent.predict(obs_low)
    agent.reset()
    a2 = agent.predict(obs_low)
    assert a1 == a2
    assert 0 <= a1 < env.action_space.n


def test_elastictree_immediate_scale_up_and_dwell_protected_scale_down():
    env = GreenNetworkEnv(topology_type="fattree_k4", k=4)
    agent = ElasticTreeGreedyAgent(
        env=env,
        target_utilization=0.75,
        headroom_factor=1.15,
        min_dwell_steps=2,
        hysteresis_margin=0.08,
        ema_alpha=1.0,
    )

    # Starts at full capacity (4 cores -> action 7 on k=4)
    obs_low = _make_obs(env, core_util=0.05)
    # Dwell step 0 and 1: must hold full capacity (4 cores)
    a_step0 = agent.predict(obs_low)
    a_step1 = agent.predict(obs_low)
    assert len(env.core_actions[a_step0]) == 4
    assert len(env.core_actions[a_step1]) == 4

    # Dwell step 2: dwell threshold reached & well below hysteresis ceiling -> scales down to 1 core
    a_step2 = agent.predict(obs_low)
    assert len(env.core_actions[a_step2]) == 1

    # Sudden traffic spike -> MUST scale up IMMEDIATELY (0 dwell delay)
    obs_spike = _make_obs(env, core_util=0.80, peak_util=0.95)
    a_spike = agent.predict(obs_spike)
    assert len(env.core_actions[a_spike]) == 4


def test_elastictree_works_without_env_and_validates_params():
    agent = ElasticTreeGreedyAgent(env=None)
    obs = np.zeros(55, dtype=np.float32)
    act = agent.predict(obs)
    assert isinstance(act, int) and 0 <= act <= 7

    with pytest.raises(ValueError):
        ElasticTreeGreedyAgent(target_utilization=1.5)
    with pytest.raises(ValueError):
        ElasticTreeGreedyAgent(headroom_factor=0.5)
    with pytest.raises(ValueError):
        ElasticTreeGreedyAgent(min_dwell_steps=-1)
    with pytest.raises(ValueError):
        ElasticTreeGreedyAgent(target_utilization=0.5, hysteresis_margin=0.6)


def test_existing_baselines_backward_compatible():
    env = GreenNetworkEnv(topology_type="fattree_k4", k=4)
    obs, _ = env.reset(seed=42)
    assert OSPFBaselineAgent(env=env).predict(obs) == env.full_action
    assert 0 <= StaticHeuristicAgent(env=env).predict(obs) < env.action_space.n
    assert 0 <= ThresholdLoadAgent(env=env).predict(obs) < env.action_space.n


def test_bootstrap_ci_and_paired_statistics():
    # Bootstrap CI bounds & determinism
    vals = [10.0, 12.0, 11.5, 13.0, 9.5, 10.5]
    ci1 = bootstrap_ci_95(vals, n_bootstrap=1000, seed=7)
    ci2 = bootstrap_ci_95(vals, n_bootstrap=1000, seed=7)
    assert ci1 == ci2
    assert ci1["ci_low"] <= ci1["mean"] <= ci1["ci_high"]
    assert ci1["n"] == len(vals)

    # Clear positive improvement -> significant p < 0.05 and positive Cohen's d
    ref = [1.0, 2.0, 1.5, 2.5, 1.8, 2.2, 1.9, 2.1]
    cand = [v + 3.0 + 0.1 * i for i, v in enumerate(ref)]
    res = paired_statistical_comparison(cand, ref, n_bootstrap=1000, seed=7)
    assert res["n_pairs"] == len(ref)
    assert res["mean_diff"] > 3.0
    assert res["cohens_d"] > 1.0
    assert res["significant_005_t"] is True
    assert res["significant_005_wilcoxon"] is True
    assert res["diff_ci_95"][0] > 0.0

    # Zero-difference vector must not crash and must return p=1.0, d=0.0
    same = paired_statistical_comparison(ref, ref, n_bootstrap=500, seed=7)
    assert same["mean_diff"] == 0.0
    assert same["paired_t_pvalue"] == 1.0
    assert same["wilcoxon_pvalue"] == 1.0
    assert same["cohens_d"] == 0.0


def test_build_academic_regimes_schema_and_split_isolation():
    _, _, splits = load_hybrid_dc_splits()
    regimes = build_academic_regimes("test", splits["test"], DEFAULT_TEST_SEEDS, eval_steps=60)
    assert len(regimes) == 5 * len(DEFAULT_TEST_SEEDS)
    names = {r["name"] for r in regimes}
    assert names == {
        "Low_WebSearch",
        "Normal_HybridDC",
        "High_SubSaturation",
        "Heavy_DataMining",
        "Burst_HybridDC",
    }
    assert all(70_000 <= r["seed"] < 80_000 for r in regimes)

    # Leakage guard: train seed must be rejected for test split
    with pytest.raises(SplitLeakageError):
        build_academic_regimes("test", splits["test"], [42], eval_steps=60)
