"""Targeted verification tests for REV-08 reproducible experiment infrastructure."""

from pathlib import Path
import pytest

from scripts.run_rev08_experiments import (
    METRIC_ENGINE_VERSION,
    Rev08ExperimentConfig,
    check_real_abilene_availability,
    run_bounded_smoke,
    select_safe_validation_candidate,
    verify_split_isolation,
)


def test_rev08_split_isolation_prevents_train_val_test_leakage():
    """Verify default config passes split isolation and overlapping/low eval seeds raise ValueError."""
    cfg = Rev08ExperimentConfig()
    verify_split_isolation(cfg)

    with pytest.raises(ValueError, match="disjoint"):
        verify_split_isolation(Rev08ExperimentConfig(validation_seeds=(60001,), test_seeds=(60001,)))
    with pytest.raises(ValueError, match=">="):
        verify_split_isolation(Rev08ExperimentConfig(validation_seeds=(42,)))
    with pytest.raises(ValueError, match="inside"):
        verify_split_isolation(Rev08ExperimentConfig(train_seeds=(70001,)))


def test_rev08_safe_candidate_selection_rejects_unsafe_policies():
    """Validation selector must reject candidates violating worst-case SLA or loss limits."""
    val_agents = {
        "OSPF / ECMP": {
            "provenance": "baseline",
            "metrics": {
                "saving_vs_ospf_pct": {"mean": 0.0},
                "sla_violation_pct": {"max": 0.0},
                "raw_loss_pct": {"max": 0.0},
            },
        },
        "Unsafe_High_Saving_PPO": {
            "provenance": "pure_rl",
            "metrics": {
                "saving_vs_ospf_pct": {"mean": 25.0},
                "sla_violation_pct": {"max": 12.0},  # violates 5.0% limit
                "raw_loss_pct": {"max": 0.5},
            },
        },
        "Safe_Shielded_PPO": {
            "provenance": "shielded_rl",
            "metrics": {
                "saving_vs_ospf_pct": {"mean": 9.5},
                "sla_violation_pct": {"max": 0.0},
                "raw_loss_pct": {"max": 0.0},
            },
        },
    }
    assert select_safe_validation_candidate(val_agents) == "Safe_Shielded_PPO"

    # If only unsafe candidates exist, must return None (never promote unsafe candidate)
    del val_agents["Safe_Shielded_PPO"]
    assert select_safe_validation_candidate(val_agents) is None


def test_rev08_real_abilene_check_reports_blocker4_open_without_fabricating_data(tmp_path: Path):
    """When real SNDlib Abilene XMLs are absent, BLOCKER-4 must remain explicitly OPEN."""
    status = check_real_abilene_availability(tmp_path / "missing_data")
    assert status["available"] is False
    assert status["blocker_4_status"] == "OPEN"
    assert status["rl_01_status"] == "PARTIAL_SYNTHETIC_ONLY"


def test_rev08_bounded_cpu_smoke_matched_comparison_and_schema(tmp_path: Path):
    """End-to-end bounded CPU smoke run produces valid schema, provenance, and unified metrics."""
    out_file = tmp_path / "rev08_smoke.json"
    report = run_bounded_smoke(output_path=out_file)

    assert out_file.is_file()
    assert report["metric_engine_version"] == METRIC_ENGINE_VERSION
    assert report["split"] == "validation"
    assert "simulated_energy_disclaimer" in report
    assert "code_sha" in report

    agents = report["agents"]
    for expected in ("OSPF / ECMP", "Static Diurnal", "Load-Threshold Reactive", "PPO (Pure RL Smoke)", "PPO + SafeFilter (Smoke)", "DQN (Pure RL Smoke)"):
        assert expected in agents
        m = agents[expected]["metrics"]
        assert m["total_energy_kwh"]["mean"] > 0.0
        assert "min" in m["sla_violation_pct"] and "max" in m["sla_violation_pct"]

    assert agents["OSPF / ECMP"]["provenance"] == "baseline"
    assert agents["PPO (Pure RL Smoke)"]["provenance"] == "pure_rl"
    assert agents["PPO + SafeFilter (Smoke)"]["provenance"] == "shielded_rl"
    assert agents["DQN (Pure RL Smoke)"]["provenance"] == "pure_rl"
    assert agents["OSPF / ECMP"]["metrics"]["saving_vs_ospf_pct"]["mean"] == pytest.approx(0.0)

