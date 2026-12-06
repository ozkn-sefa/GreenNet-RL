"""
Unit tests for Step 2: Hybrid Datacenter RL Training, Validation Selection,
Verified Checkpoint Bundles (PPO + DQN), Unseen Test Benchmark, and PolicyBridge.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from src.agents.checkpoint_bundle import CheckpointBundleError, verify_bundle
from src.agents.hybrid_dc_pipeline import (
    benchmark_hybrid_dc_test_split,
    train_hybrid_dc_agent,
    verify_policy_bridge_compatibility,
)
from src.data.dc_traffic_loader import (
    SEED_RANGES,
    SplitLeakageError,
    get_builtin_empirical_cdf,
    load_pai_job_trace,
    split_temporal_trace,
)


def _make_synthetic_splits(tmp_path: Path, n_rows: int = 240):
    csv_path = tmp_path / "pai_synthetic.csv"
    lines = ["job_id,num_inst,submit_time,num_cpu,num_gpu,gpu_type,duration,user"]
    for i in range(n_rows):
        t = i * 300
        inst = 2.0 + 3.0 * (1.0 + np.sin(2.0 * np.pi * (i % 24) / 24.0))
        if i % 35 == 0 and i > 0:
            inst *= 6.0
        lines.append(f"{i},{inst:.2f},{t},4,1,T4,600,user_{i % 12}")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    trace = load_pai_job_trace(csv_path, bucket_seconds=300)
    return split_temporal_trace(trace, train_ratio=0.70, val_ratio=0.15, embargo_steps=3)


def test_train_rejects_out_of_split_seed(tmp_path: Path):
    splits = _make_synthetic_splits(tmp_path)
    cdf = get_builtin_empirical_cdf("DCTCP_CDF")
    with pytest.raises(SplitLeakageError):
        train_hybrid_dc_agent(
            algo="PPO",
            splits=splits,
            empirical_cdf=cdf,
            output_dir=tmp_path / "out",
            total_timesteps=128,
            eval_freq=128,
            train_seed=SEED_RANGES["test"][0] + 1,
        )


def test_ppo_and_dqn_train_verify_benchmark_and_policy_bridge(tmp_path: Path):
    splits = _make_synthetic_splits(tmp_path)
    cdf = get_builtin_empirical_cdf("DCTCP_CDF")
    out_dir = tmp_path / "step2_out"

    ppo_summary = train_hybrid_dc_agent(
        algo="PPO",
        splits=splits,
        empirical_cdf=cdf,
        output_dir=out_dir,
        total_timesteps=256,
        eval_freq=128,
        episode_steps=20,
        eval_steps=10,
        train_seed=11,
    )
    dqn_summary = train_hybrid_dc_agent(
        algo="DQN",
        splits=splits,
        empirical_cdf=cdf,
        output_dir=out_dir,
        total_timesteps=256,
        eval_freq=128,
        episode_steps=20,
        eval_steps=10,
        train_seed=22,
    )

    # Verified bundles
    ppo_meta = verify_bundle(ppo_summary["bundle_path"], require_metadata=True)
    dqn_meta = verify_bundle(dqn_summary["bundle_path"], require_metadata=True)
    assert ppo_meta is not None and ppo_meta["algo"] == "PPO"
    assert ppo_meta["use_vec_normalize"] is True
    assert ppo_meta["policy_origin"] == "pure_ppo"

    assert dqn_meta is not None and dqn_meta["algo"] == "DQN"
    assert dqn_meta["has_replay_buffer"] is True
    assert dqn_meta["policy_origin"] == "pure_dqn"

    # Benchmark rejects non-test split
    with pytest.raises(ValueError, match="Expected 'test' split"):
        benchmark_hybrid_dc_test_split(
            rl_bundles={"PPO": ppo_summary["bundle_path"]},
            test_split=splits["val"],
            empirical_cdf=cdf,
            eval_steps=10,
        )

    # Fair benchmark on unseen test split across all required policy classes
    bench = benchmark_hybrid_dc_test_split(
        rl_bundles={"PPO": ppo_summary["bundle_path"], "DQN": dqn_summary["bundle_path"]},
        test_split=splits["test"],
        empirical_cdf=cdf,
        eval_steps=10,
    )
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
        assert agg["total_steps"] == 40
        assert np.isfinite(agg["mean_power_w"])
        assert np.isfinite(agg["mean_delay_ms"])
        assert np.isfinite(agg["packet_loss_percent"])
        assert np.isfinite(agg["sla_violation_rate_percent"])
        assert np.isfinite(agg["override_rate_percent"])
        if pname == "OSPF":
            assert agg["energy_savings_percent"] == 0.0

    # PolicyBridge pure-Python compatibility (zero Mininet/Ryu dependency)
    for algo, summary in (("PPO", ppo_summary), ("DQN", dqn_summary)):
        br = verify_policy_bridge_compatibility(summary["bundle_path"], algo=algo)
        assert br["all_plans_verified"] is True

    # Tampered model zip must fail closed on verify_bundle
    ppo_zip = Path(ppo_summary["bundle_path"])
    ppo_zip.write_bytes(ppo_zip.read_bytes() + b"corrupt")
    with pytest.raises(CheckpointBundleError):
        verify_bundle(ppo_zip, require_metadata=True)
