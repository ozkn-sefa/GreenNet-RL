"""
Integration tests for Package B2: config.json-driven Hybrid DC RL training (PPO & DQN),
REV-05 verified checkpoint bundles, leakage-free unseen test benchmark, SafeFilter
evaluation, and pure-Python PolicyBridge verification.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from src.agents.checkpoint_bundle import CheckpointBundleError, verify_bundle
from src.agents.hybrid_dc_pipeline import (
    benchmark_hybrid_dc_test_split,
    load_hybrid_dc_splits,
    run_hybrid_dc_smoke,
    train_hybrid_dc_agent,
    verify_policy_bridge_compatibility,
)
from src.config import get_config_section
from src.data.dc_traffic_loader import (
    SplitLeakageError,
    derive_split_seed,
)


def test_hybrid_dc_pipeline_rejects_out_of_split_train_seed(tmp_path: Path):
    cdf, _, splits = load_hybrid_dc_splits()
    with pytest.raises(SplitLeakageError):
        train_hybrid_dc_agent(
            algo="PPO",
            splits=splits,
            empirical_cdf=cdf,
            output_dir=tmp_path / "out",
            total_timesteps=128,
            eval_freq=128,
            train_seed=derive_split_seed("test", 1),
        )


def test_hybrid_dc_bounded_cpu_smoke_ppo_dqn_bundles_config_and_bridge(tmp_path: Path):
    agents_cfg = get_config_section("agents")
    splits_cfg = get_config_section("splits")

    report = run_hybrid_dc_smoke(
        output_dir=tmp_path / "smoke_out",
        timesteps=256,
        episode_steps=20,
        eval_steps=8,
        algos=("PPO", "DQN"),
    )

    assert (tmp_path / "smoke_out" / "hybrid_dc_smoke_report.json").is_file()
    assert report["trace_kind"] == "alibaba_envelope"
    assert report["cdf_name"] == "DCTCP_CDF"

    ppo_s = report["training"]["PPO"]
    dqn_s = report["training"]["DQN"]

    # Dynamic config.json values propagated cleanly
    assert ppo_s["gamma"] == pytest.approx(agents_cfg["gamma"])
    assert ppo_s["learning_rate"] == pytest.approx(agents_cfg["ppo"]["learning_rate"])
    assert dqn_s["gamma"] == pytest.approx(agents_cfg["gamma"])
    assert dqn_s["learning_rate"] == pytest.approx(agents_cfg["dqn"]["learning_rate"])
    assert ppo_s["train_seed_range"] == list(splits_cfg["seed_ranges"]["train"])
    assert ppo_s["val_seed_range"] == list(splits_cfg["seed_ranges"]["val"])

    # REV-05 verified bundles
    ppo_meta = verify_bundle(ppo_s["bundle_path"], require_metadata=True)
    dqn_meta = verify_bundle(dqn_s["bundle_path"], require_metadata=True)
    assert ppo_meta is not None and ppo_meta["algo"] == "PPO" and ppo_meta["use_vec_normalize"] is True
    assert dqn_meta is not None and dqn_meta["algo"] == "DQN" and dqn_meta["has_replay_buffer"] is True

    # Pure-Python PolicyBridge verified for both bundles
    assert report["policy_bridge"]["PPO"]["all_plans_verified"] is True
    assert report["policy_bridge"]["DQN"]["all_plans_verified"] is True

    # Unseen test split benchmark covers all 7 required policy variants
    bench = report["unseen_test_benchmark"]
    assert bench["split"] == "test"
    assert bench["test_seed_range"] == list(splits_cfg["seed_ranges"]["test"])
    expected_policies = {
        "OSPF",
        "Static Heuristic",
        "Threshold",
        "PPO (Raw)",
        "PPO + SafeFilter",
        "DQN (Raw)",
        "DQN + SafeFilter",
    }
    assert set(bench["policies"].keys()) == expected_policies
    for pname, pdata in bench["policies"].items():
        agg = pdata["aggregate"]
        assert agg["total_steps"] == 32
        assert np.isfinite(agg["mean_power_w"])
        assert np.isfinite(agg["mean_delay_ms"])
        assert np.isfinite(agg["packet_loss_percent"])
        assert np.isfinite(agg["sla_violation_rate_percent"])
        assert np.isfinite(agg["override_rate_percent"])
        if pname == "OSPF":
            assert agg["energy_savings_percent"] == 0.0

    # Benchmark must reject non-test split
    cdf, _, splits = load_hybrid_dc_splits()
    with pytest.raises(ValueError, match="Expected 'test' split"):
        benchmark_hybrid_dc_test_split(
            rl_bundles={"PPO": ppo_s["bundle_path"]},
            test_split=splits["val"],
            empirical_cdf=cdf,
            eval_steps=8,
        )

    # Tampered bundle archive must fail closed
    ppo_zip = Path(ppo_s["bundle_path"])
    ppo_zip.write_bytes(ppo_zip.read_bytes() + b"corrupt")
    with pytest.raises(CheckpointBundleError):
        verify_bundle(ppo_zip, require_metadata=True)
