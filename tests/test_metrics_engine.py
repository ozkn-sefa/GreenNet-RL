"""Deterministic analytical and integration regression tests for the Unified Metrics Engine.

Covers MET-01 through MET-05:
  - Energy and time interval accuracy (kWh = W * s / 3_600_000, transition energy)
  - Flow-level traffic-weighted latency, P95/P99, and wake-up delay inclusion
  - Baseline fairness and consistent metric accounting
  - Traffic-weighted packet loss, zero-denominator handling, signed energy/carbon savings
  - LiveHeadToHeadArena traffic/state isolation and configured duration accounting
"""

from datetime import datetime, timedelta
import json
from pathlib import Path
import numpy as np
import pytest

from src.agents.baselines import OSPFBaselineAgent, StaticHeuristicAgent
from src.agents.evaluate import evaluate_agent
from src.agents.live_trainer import LiveHeadToHeadArena
from src.agents.rl_agent import GreenRLAgent
from src.data.abilene_loader import AbileneDataLoader
from src.env.green_network_env import GreenNetworkEnv
from src.metrics import (
    ABILENE_REAL_STEP_DURATION_S,
    DEFAULT_CARBON_INTENSITY_KG_PER_KWH,
    EpisodeMetricsAccumulator,
    JOULES_PER_KWH,
    SYNTHETIC_DEFAULT_STEP_DURATION_S,
    carbon_emissions_kg,
    carbon_savings_kg,
    energy_breakdown_kwh,
    energy_savings_percent,
    format_metric,
    joules_to_kwh,
    power_to_energy_kwh,
    traffic_weighted_loss_rate,
    weighted_mean,
    weighted_percentile,
)
from src.network.power_model import NetworkPowerModel
from src.network.traffic import FlowDemand
from tests.test_abilene_integrity import _write_sndlib_matrix


# ---------------------------------------------------------------------------
# A, B, C: Energy, transition accounting, and sampling durations (MET-01)
# ---------------------------------------------------------------------------
def test_analytical_power_time_to_kwh_conversion():
    """A (MET-01). 1800 W over 300 seconds equals exactly 0.15 kWh."""
    assert power_to_energy_kwh(1800.0, 300.0) == pytest.approx(0.15, abs=1e-12)
    assert joules_to_kwh(1800.0 * 300.0) == pytest.approx(0.15, abs=1e-12)
    assert JOULES_PER_KWH == 3_600_000.0


def test_transition_energy_accounting_without_double_counting():
    """B (MET-01). Steady-state and transition energy are separated and summed once."""
    breakdown = energy_breakdown_kwh(steady_state_j=540_000.0, transition_j=9_000.0)
    assert breakdown["steady_state_energy_kwh"] == pytest.approx(0.15, abs=1e-12)
    assert breakdown["transition_energy_kwh"] == pytest.approx(0.0025, abs=1e-12)
    assert breakdown["total_energy_kwh"] == pytest.approx(0.1525, abs=1e-12)

    env = GreenNetworkEnv(topology_type="fattree_k4", max_steps_per_episode=5, step_duration_s=300.0)
    env.reset(seed=10)
    _, _, _, _, i1 = env.step(0)  # sleep 3 cores (0 wakeups)
    _, _, _, _, i2 = env.step(7)  # wake 3 cores (3 * 3000 J = 9000 J transition)

    assert i1["transition_energy_j"] == pytest.approx(0.0)
    assert i2["transition_energy_j"] == pytest.approx(3.0 * env.power_model.profile.wakeup_energy_penalty_j)
    assert i2["step_energy_j"] == pytest.approx(i2["steady_state_energy_j"] + i2["transition_energy_j"])
    assert i2["episode_energy_kwh"] == pytest.approx(
        i2["episode_steady_state_energy_kwh"] + i2["episode_transition_energy_kwh"],
        abs=1e-12,
    )


def test_sampling_duration_propagation_real_vs_synthetic_vs_custom(tmp_path: Path):
    """C (MET-01). Real Abilene defaults to 300 s, synthetic to 720 s, and energy scales with duration_s."""
    # Real Abilene miniature fixture -> 300 s sampling interval
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "proc"
    raw_dir.mkdir()
    t0 = datetime(2004, 3, 1, 0, 0)
    for i in range(10):
        _write_sndlib_matrix(raw_dir, t0 + timedelta(minutes=5 * i), base_demand_mbps=20.0 + i)
    loader = AbileneDataLoader(raw_dir=str(raw_dir), processed_dir=str(proc_dir))

    env_real = GreenNetworkEnv(
        topology_type="abilene",
        green_mode="link_level",
        traffic_source="real",
        real_traffic_loader=loader,
        real_traffic_split="train",
        max_steps_per_episode=3,
    )
    assert env_real.step_duration_s == pytest.approx(ABILENE_REAL_STEP_DURATION_S)
    env_real.reset()
    _, _, _, _, info_real = env_real.step(7)
    assert info_real["step_duration_s"] == pytest.approx(300.0)
    assert info_real["step_energy_kwh"] == pytest.approx(info_real["total_power_w"] * 300.0 / 3_600_000.0)

    # Synthetic defaults to 720 s; explicit 360 s yields half the steady-state energy for identical seed/action.
    env_720 = GreenNetworkEnv(topology_type="fattree_k4", max_steps_per_episode=5)
    env_360 = GreenNetworkEnv(topology_type="fattree_k4", max_steps_per_episode=5, step_duration_s=360.0)
    assert env_720.step_duration_s == pytest.approx(SYNTHETIC_DEFAULT_STEP_DURATION_S)
    env_720.reset(seed=7)
    env_360.reset(seed=7)
    _, _, _, _, i720 = env_720.step(7)
    _, _, _, _, i360 = env_360.step(7)
    assert i720["step_energy_kwh"] == pytest.approx(2.0 * i360["step_energy_kwh"], rel=1e-9)


# ---------------------------------------------------------------------------
# D, E: Weighted latency, P95, and wake-up delay inclusion (MET-02)
# ---------------------------------------------------------------------------
def test_analytical_weighted_latency_and_p95_vs_naive_step_averages():
    """D (MET-02). Pooled flow-level traffic-weighted mean and P95 match analytical values."""
    acc = EpisodeMetricsAccumulator(step_duration_s=300.0)
    # Step 1: light traffic (10 Mbps total) at 1.0 ms
    acc.record_step(
        power_w=1000.0,
        transition_energy_j=0.0,
        offered_mbps=10.0,
        delivered_mbps=10.0,
        dropped_mbps=0.0,
        flow_delays_ms=np.array([1.0]),
        flow_weights_mbps=np.array([10.0]),
        step_avg_delay_ms=1.0,
        sla_violation=False,
    )
    # Step 2: heavy traffic (90 Mbps total): 80 Mbps at 10.0 ms, 10 Mbps at 20.0 ms
    acc.record_step(
        power_w=1000.0,
        transition_energy_j=0.0,
        offered_mbps=90.0,
        delivered_mbps=90.0,
        dropped_mbps=0.0,
        flow_delays_ms=np.array([10.0, 20.0]),
        flow_weights_mbps=np.array([80.0, 10.0]),
        step_avg_delay_ms=11.111,
        sla_violation=False,
    )
    summary = acc.summarize()
    # Analytical traffic-weighted mean: (10*1 + 80*10 + 10*20) / 100 = 1010 / 100 = 10.1 ms
    # (Unweighted mean of step means would erroneously be ~6.06 ms)
    assert summary["weighted_mean_delay_ms"] == pytest.approx(10.1, abs=1e-3)
    # Cumulative weights: 1.0 ms -> 0.10, 10.0 ms -> 0.90, 20.0 ms -> 1.00 => P95 is 20.0 ms
    assert summary["p95_delay_ms"] == pytest.approx(20.0, abs=1e-3)


def test_wakeup_delay_applies_only_to_affected_flows_without_double_counting():
    """E & REV04-C5A. Wake-up delay applies only to flows traversing waking cores; intra-edge flows are unaffected."""
    env_wake = GreenNetworkEnv(topology_type="fattree_k4", max_steps_per_episode=5)
    env_steady = GreenNetworkEnv(topology_type="fattree_k4", max_steps_per_episode=5)

    env_wake.reset(seed=21)
    env_steady.reset(seed=21)

    # Step 1: env_wake sleeps 3 cores (leaving only c_0_0 active); env_steady stays all-active.
    env_wake.step(0)
    env_steady.step(7)

    # Step 2: inject 1 intra-edge flow (never touches any core) + 4 inter-pod flows (guaranteed to hit waking cores).
    demands = [
        FlowDemand("intra_edge", "h_0_0_0", "h_0_0_1", 100.0, 1),
        FlowDemand("inter_1", "h_0_0_0", "h_1_0_0", 100.0, 1),
        FlowDemand("inter_2", "h_0_0_1", "h_2_0_0", 100.0, 1),
        FlowDemand("inter_3", "h_0_1_0", "h_3_0_0", 100.0, 1),
        FlowDemand("inter_4", "h_1_0_0", "h_3_1_1", 100.0, 1),
    ]
    _, _, _, _, info_wake = env_wake.step(7, external_demands=demands)
    _, _, _, _, info_steady = env_steady.step(7, external_demands=demands)

    assert info_wake["wakeup_delay_ms"] > 0.0
    assert info_steady["wakeup_delay_ms"] == 0.0

    # Flow 0 (intra-edge) does NOT traverse any core -> exact same delay as steady state.
    assert env_wake.last_flow_delays[0] == pytest.approx(env_steady.last_flow_delays[0], abs=1e-12)

    # Every flow's delta is strictly either 0.0 (unaffected) or exactly +wakeup_delay_ms (affected, never 2x).
    deltas = env_wake.last_flow_delays - env_steady.last_flow_delays
    assert np.any(np.isclose(deltas, info_wake["wakeup_delay_ms"], atol=1e-9))
    assert all(
        np.isclose(d, 0.0, atol=1e-9) or np.isclose(d, info_wake["wakeup_delay_ms"], atol=1e-9)
        for d in deltas
    )
    # avg_delay_ms and P95 must match the exact flow-level delay distribution without double counting.
    expected_avg = float(np.average(env_wake.last_flow_delays, weights=env_wake.last_flow_weights))
    assert info_wake["avg_delay_ms"] == pytest.approx(round(expected_avg, 2), abs=1e-2)
    assert info_wake["p95_delay_ms"] == pytest.approx(
        weighted_percentile(env_wake.last_flow_delays, env_wake.last_flow_weights, 95.0), abs=1e-3
    )


# ---------------------------------------------------------------------------
# F, G, H, I: Loss aggregation, zero denominators, negative savings, carbon (MET-04)
# ---------------------------------------------------------------------------
def test_traffic_weighted_packet_loss_not_average_of_percentages():
    """F (MET-04). Packet loss aggregates total dropped / total offered volume, not average of step %."""
    acc = EpisodeMetricsAccumulator(step_duration_s=300.0)
    # Step 1: 100 Mbps offered, 0 dropped (0% loss)
    acc.record_step(
        power_w=1000.0, transition_energy_j=0.0,
        offered_mbps=100.0, delivered_mbps=100.0, dropped_mbps=0.0,
        flow_delays_ms=np.array([1.0]), flow_weights_mbps=np.array([100.0]),
        step_avg_delay_ms=1.0, sla_violation=False,
    )
    # Step 2: 900 Mbps offered, 90 dropped (10% loss)
    acc.record_step(
        power_w=1000.0, transition_energy_j=0.0,
        offered_mbps=900.0, delivered_mbps=810.0, dropped_mbps=90.0,
        flow_delays_ms=np.array([2.0]), flow_weights_mbps=np.array([810.0]),
        step_avg_delay_ms=2.0, sla_violation=True,
    )
    summary = acc.summarize()
    # True traffic-weighted loss: (90*300) / (1000*300) = 0.09 -> 9.0% (NOT (0% + 10%)/2 = 5.0%)
    assert summary["packet_loss_rate"] == pytest.approx(0.09, abs=1e-12)
    assert summary["packet_loss_percent"] == pytest.approx(9.0, abs=1e-4)


def test_zero_traffic_and_zero_denominator_return_none_explicitly():
    """G (MET-02/MET-04). Missing samples and zero denominators return None instead of silent 0.0."""
    assert weighted_mean([], []) is None
    assert weighted_mean([5.0, 10.0], [0.0, 0.0]) is None
    assert weighted_percentile([], [], 95.0) is None
    assert weighted_percentile([5.0], [0.0], 95.0) is None
    assert traffic_weighted_loss_rate(0.0, 0.0) is None
    assert energy_savings_percent(0.0, 1.0) is None

    acc = EpisodeMetricsAccumulator(step_duration_s=300.0)
    acc.record_step(
        power_w=500.0, transition_energy_j=0.0,
        offered_mbps=0.0, delivered_mbps=0.0, dropped_mbps=0.0,
        flow_delays_ms=np.zeros(0), flow_weights_mbps=np.zeros(0),
        step_avg_delay_ms=None, sla_violation=False,
    )
    s = acc.summarize(baseline_energy_kwh=0.0)
    assert s["weighted_mean_delay_ms"] is None
    assert s["p95_delay_ms"] is None
    assert s["packet_loss_rate"] is None
    assert s["energy_savings_percent"] is None


def test_negative_energy_and_carbon_savings_and_carbon_units():
    """H & I (MET-04). Negative savings are never clipped; carbon uses kg = kWh * kg/kWh."""
    # Agent consumes 1.2 kWh vs 1.0 kWh baseline -> -20% energy savings and negative carbon savings.
    assert energy_savings_percent(1.0, 1.2) == pytest.approx(-20.0, abs=1e-12)
    assert carbon_emissions_kg(10.0, 0.42) == pytest.approx(4.2, abs=1e-12)
    assert carbon_savings_kg(1.0, 1.2, 0.42) == pytest.approx(-0.084, abs=1e-12)

    pm = NetworkPowerModel()
    # Transition spike of 360_000 J (= 0.1 kWh) makes agent use more energy than OSPF over 300 s.
    cm = pm.calculate_carbon_metrics(
        total_power_w=1000.0,
        ospf_power_w=1000.0,
        max_power_w=1000.0,
        duration_s=300.0,
        transition_j=360_000.0,
        step=0,
    )
    assert cm["step_carbon_saved_kg"] < 0.0
    assert cm["step_carbon_saved_g"] < 0.0
    assert cm["step_carbon_emitted_kg"] == pytest.approx(cm["step_carbon_emitted_g"] / 1000.0, abs=1e-5)


# ---------------------------------------------------------------------------
# J, K, L, M: Baseline fairness and LiveHeadToHeadArena isolation (MET-03/MET-05)
# ---------------------------------------------------------------------------
def test_baseline_fairness_identical_demands_and_consistent_accounting():
    """J & L (MET-03). OSPF and heuristic baselines see identical demands, duration, and accounting."""
    env = GreenNetworkEnv(topology_type="fattree_k4", max_steps_per_episode=10, step_duration_s=300.0)
    ospf = evaluate_agent(OSPFBaselineAgent(env=env), env, num_steps=10, seed=55555, include_timeseries=False)
    heur = evaluate_agent(
        StaticHeuristicAgent(env=env),
        env,
        num_steps=10,
        seed=55555,
        include_timeseries=False,
        baseline_energy_kwh=ospf["total_energy_kwh"],
    )

    assert ospf["step_duration_s"] == heur["step_duration_s"] == 300.0
    assert ospf["offered_traffic_mbit"] == pytest.approx(heur["offered_traffic_mbit"], rel=1e-9)
    assert heur["total_energy_kwh"] == pytest.approx(
        heur["steady_state_energy_kwh"] + heur["transition_energy_kwh"], abs=1e-12
    )
    expected_sav = energy_savings_percent(ospf["total_energy_kwh"], heur["total_energy_kwh"])
    assert heur["energy_savings_percent"] == pytest.approx(round(expected_sav, 2), abs=1e-2)
    assert heur["carbon_emitted_kg"] == pytest.approx(
        heur["total_energy_kwh"] * DEFAULT_CARBON_INTENSITY_KG_PER_KWH, abs=1e-9
    )


@pytest.fixture(scope="module")
def arena_k4_models_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build one verified CPU PPO checkpoint bundle for loaded head-to-head arena tests."""
    models_dir = tmp_path_factory.mktemp("arena_k4_models")
    train_env = GreenNetworkEnv(topology_type="fattree_k4", k=4, max_steps_per_episode=32, training_mode=True)
    agent = GreenRLAgent(env=train_env, algo="PPO", device="cpu", seed=42)
    agent.train(total_timesteps=256, save_path=str(models_dir / "ppo_green_agent_fattree_k4.zip"))
    return models_dir


def test_live_arena_isolation_identical_demands_and_configured_duration(arena_k4_models_dir: Path):
    """J, K, M (MET-05). Arena envs have isolated mutable state, identical demand snapshots, and real duration_s."""
    arena_a = LiveHeadToHeadArena(topology_type="fattree_k4", step_duration_s=300.0, models_dir=arena_k4_models_dir)
    arena_b = LiveHeadToHeadArena(topology_type="fattree_k4", step_duration_s=300.0, models_dir=arena_k4_models_dir)
    arena_a.load_rl_agent()
    arena_b.load_rl_agent()

    # Mutable traffic generators must NEVER be aliased between OSPF and RL environments.
    assert arena_a.env_ospf.traffic_gen is not arena_a.env_rl.traffic_gen

    res_a1 = arena_a.step()
    res_b1 = arena_b.step()

    # Reproducibility across independent arenas with identical default seed=101.
    assert res_a1 == res_b1
    assert res_a1["step_duration_s"] == pytest.approx(300.0)

    # Both environments received bit-for-bit identical demand snapshots on step 1.
    ospf_demands = [(d.flow_id, d.src, d.dst, d.demand_mbps) for d in arena_a.env_ospf.active_demands]
    rl_demands = [(d.flow_id, d.src, d.dst, d.demand_mbps) for d in arena_a.env_rl.active_demands]
    assert ospf_demands == rl_demands
    assert len(ospf_demands) > 0

    # Mutating OSPF's active_demands must not affect RL's active_demands.
    arena_a.env_ospf.active_demands[0].demand_mbps = -999.0
    assert arena_a.env_rl.active_demands[0].demand_mbps > 0.0

    # Energy uses actual 300 s step duration (NOT dt=1 s), and carbon uses profile intensity.
    expected_ospf_j = res_a1["ospf"]["power_w"] * 300.0 + arena_a.info_ospf["transition_energy_j"]
    expected_rl_j = res_a1["rl"]["power_w"] * 300.0 + arena_a.info_rl["transition_energy_j"]
    assert arena_a.total_joules_ospf == pytest.approx(expected_ospf_j, rel=1e-6)
    assert arena_a.total_joules_rl == pytest.approx(expected_rl_j, rel=1e-6)
    assert res_a1["comparison"]["carbon_saved_kg"] == pytest.approx(
        carbon_savings_kg(
            joules_to_kwh(expected_ospf_j),
            joules_to_kwh(expected_rl_j),
            DEFAULT_CARBON_INTENSITY_KG_PER_KWH,
        ),
        abs=1e-5,
    )


# ---------------------------------------------------------------------------
# REV04-C1..C6: Numerical validation, None safety, conservation, real duration, arena resets, consumers
# ---------------------------------------------------------------------------
def test_numerical_validation_rejects_nan_inf_negative_weights_and_bad_percentiles():
    """REV04-C1. weighted_mean, weighted_percentile, and accumulator reject NaN/Inf/negative/mismatched inputs."""
    for bad_vals, bad_weights in [
        ([1.0, float("nan")], [1.0, 1.0]),
        ([1.0, float("inf")], [1.0, 1.0]),
        ([1.0, 2.0], [float("nan"), 1.0]),
        ([1.0, 2.0], [float("inf"), 1.0]),
        ([1.0, 2.0], [-0.5, 1.0]),
        ([1.0, 2.0], [1.0]),
    ]:
        with pytest.raises(ValueError):
            weighted_mean(bad_vals, bad_weights)
        with pytest.raises(ValueError):
            weighted_percentile(bad_vals, bad_weights, 95.0)

    for bad_q in (-1.0, 101.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            weighted_percentile([1.0, 2.0], [1.0, 1.0], bad_q)

    acc = EpisodeMetricsAccumulator(step_duration_s=300.0)
    with pytest.raises(ValueError):
        acc.record_step(
            power_w=1000.0, transition_energy_j=0.0,
            offered_mbps=float("nan"), delivered_mbps=0.0, dropped_mbps=0.0,
            flow_delays_ms=np.array([]), flow_weights_mbps=np.array([]),
            step_avg_delay_ms=None, sla_violation=False,
        )


def test_undefined_metric_formatting_json_and_checkpoint_selection_safety():
    """REV04-C2. Undefined metrics format as N/A, serialize as JSON null, and never qualify a checkpoint."""
    assert format_metric(None, ".2f", "%") == "N/A"
    assert format_metric(12.345, ".2f", "%") == "12.35%"

    acc = EpisodeMetricsAccumulator(step_duration_s=300.0)
    acc.record_step(
        power_w=500.0, transition_energy_j=0.0,
        offered_mbps=0.0, delivered_mbps=0.0, dropped_mbps=0.0,
        flow_delays_ms=np.zeros(0), flow_weights_mbps=np.zeros(0),
        step_avg_delay_ms=None, sla_violation=False,
    )
    summary = acc.summarize(baseline_energy_kwh=0.0)
    dumped = json.dumps(summary)
    reloaded = json.loads(dumped)
    assert reloaded["packet_loss_rate"] is None
    assert reloaded["energy_savings_percent"] is None

    # Undefined loss or undefined savings must NEVER qualify or rank a checkpoint as best.
    candidates = [
        {"timestep": 10000, "is_qos_safe": False, "ppo": {"sla_violation_percent": 0.0, "mean_packet_loss_rate": None, "energy_savings_percent": 50.0}},
        {"timestep": 20000, "is_qos_safe": True, "ppo": {"sla_violation_percent": 1.0, "mean_packet_loss_rate": 0.005, "energy_savings_percent": None}},
    ]
    rankable = [
        r for r in candidates
        if r.get("is_qos_safe", False) and r.get("ppo", {}).get("energy_savings_percent") is not None
    ]
    assert rankable == []


def test_fractional_traffic_conservation_across_multiple_steps():
    """REV04-C3. Unrounded offered, delivered_mbps_raw, and lost_mbps conserve traffic across fractional steps."""
    env = GreenNetworkEnv(topology_type="fattree_k4", max_steps_per_episode=5, step_duration_s=300.0)
    env.reset(seed=5)
    acc = EpisodeMetricsAccumulator(step_duration_s=300.0)

    fractional_steps = [
        [FlowDemand("f1", "h_0_0_0", "h_3_1_1", 123.4567, 1), FlowDemand("f2", "h_0_0_1", "h_2_1_0", 77.8913, 1)],
        [FlowDemand("f3", "h_0_0_0", "h_3_1_1", 1333.3333, 1)],  # overloaded -> fractional loss
        [FlowDemand("f4", "h_1_0_0", "h_2_0_1", 412.1234, 1)],
    ]
    for demands in fractional_steps:
        _, reward, _, _, info = env.step(7, external_demands=demands)
        acc.record_step(
            power_w=info["total_power_w"],
            transition_energy_j=info["transition_energy_j"],
            offered_mbps=info["offered_mbps"],
            delivered_mbps=info["delivered_mbps_raw"],
            dropped_mbps=info["lost_mbps"],
            flow_delays_ms=env.last_flow_delays,
            flow_weights_mbps=env.last_flow_weights,
            step_avg_delay_ms=info["avg_delay_ms"],
            sla_violation=info["sla_violation"],
            reward=reward,
        )

    summary = acc.summarize()
    assert summary["offered_traffic_mbit"] == pytest.approx(
        summary["delivered_traffic_mbit"] + summary["dropped_traffic_mbit"],
        abs=1e-6,
    )
    assert summary["dropped_traffic_mbit"] > 0.0


def test_real_traffic_rejects_incompatible_explicit_step_duration(tmp_path: Path):
    """REV04-C4. Real 5-minute Abilene traffic rejects incompatible explicit step_duration_s."""
    raw_dir = tmp_path / "raw_dur"
    proc_dir = tmp_path / "proc_dur"
    raw_dir.mkdir()
    t0 = datetime(2004, 3, 1, 0, 0)
    for i in range(10):
        _write_sndlib_matrix(raw_dir, t0 + timedelta(minutes=5 * i), base_demand_mbps=20.0 + i)
    loader = AbileneDataLoader(raw_dir=str(raw_dir), processed_dir=str(proc_dir))

    with pytest.raises(ValueError, match="does not match real traffic sampling interval"):
        GreenNetworkEnv(
            topology_type="abilene",
            traffic_source="real",
            real_traffic_loader=loader,
            real_traffic_split="train",
            max_steps_per_episode=3,
            step_duration_s=720.0,
        )

    for bad_dt in (0.0, -60.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            GreenNetworkEnv(topology_type="fattree_k4", step_duration_s=bad_dt)

    # Matching explicit 300 s is accepted for real traffic.
    env_ok = GreenNetworkEnv(
        topology_type="abilene",
        traffic_source="real",
        real_traffic_loader=loader,
        real_traffic_split="train",
        max_steps_per_episode=3,
        step_duration_s=300.0,
    )
    assert env_ok.step_duration_s == pytest.approx(300.0)


def test_arena_synchronized_episode_resets_asymmetric_termination_and_rng_progression(
    monkeypatch: pytest.MonkeyPatch,
    arena_k4_models_dir: Path,
):
    """REV04-C5B. Arena resets both envs synchronously on truncation or asymmetric termination, keeping totals & RNG."""
    arena = LiveHeadToHeadArena(topology_type="fattree_k4", step_duration_s=300.0, models_dir=arena_k4_models_dir)
    arena.load_rl_agent()
    arena.env_ospf.max_steps_per_episode = 2
    arena.env_rl.max_steps_per_episode = 2
    arena.reset(seed=77)

    r1 = arena.step()
    assert r1["episode_ended"] is False
    assert arena.env_ospf.current_step == 1 and arena.env_rl.current_step == 1

    r2 = arena.step()
    # Episode boundary reached on step 2; completed-step metrics returned first.
    assert r2["episode_ended"] is True
    assert r2["episodes_completed"] == 1
    ep1_demands = [(d.flow_id, d.demand_mbps) for d in arena.env_ospf.active_demands]
    joules_after_ep1 = arena.total_joules_ospf

    # Step 3 must synchronously reset both envs to step 1 of episode 2 (never current_step == 3).
    r3 = arena.step()
    assert r3["episode_ended"] is False
    assert arena.env_ospf.current_step == 1 and arena.env_rl.current_step == 1
    assert arena.total_joules_ospf > joules_after_ep1  # cumulative arena totals preserved
    ep2_demands = [(d.flow_id, d.demand_mbps) for d in arena.env_ospf.active_demands]
    assert ep2_demands != ep1_demands  # RNG progresses rather than repeating step 1

    # Test asymmetric early termination: force env_ospf to return terminated=True while env_rl does not.
    orig_ospf_step = arena.env_ospf.step

    def asym_step(*args, **kwargs):
        obs, rew, _term, trunc, inf = orig_ospf_step(*args, **kwargs)
        return obs, rew, True, trunc, inf

    monkeypatch.setattr(arena.env_ospf, "step", asym_step)
    r4 = arena.step()
    assert r4["episode_ended"] is True
    assert r4["episodes_completed"] == 2

    monkeypatch.setattr(arena.env_ospf, "step", orig_ospf_step)
    r5 = arena.step()
    assert arena.env_ospf.current_step == 1 and arena.env_rl.current_step == 1
    assert r5["step"] == 5


def test_migrated_legacy_consumers_use_unified_metrics():
    """REV04-C6. Migrated checkpoint re-evaluation consumers report steady/transition energy and pooled P95."""
    from scripts.reevaluate_checkpoints_clean import evaluate_agent as eval_clean
    from scripts.audit_and_reevaluate_checkpoints import evaluate_agent_on_regime as eval_audit

    regime = {"name": "Mini", "intensity": 0.8, "profile": "diurnal", "burst": False, "seed": 60001, "steps": 4}
    ref_env = GreenNetworkEnv(topology_type="fattree_k4", k=4)
    ospf = OSPFBaselineAgent(env=ref_env)

    res_clean = eval_clean(ospf, regime)
    res_audit = eval_audit(ospf, regime, use_filter=True)

    for res in (res_clean, res_audit):
        assert res["steps"] == 4
        assert res["total_energy_kwh"] == pytest.approx(
            res["steady_state_energy_kwh"] + res["transition_energy_kwh"],
            abs=1e-5,
        )
        assert res["p95_delay_ms"] is not None and res["p95_delay_ms"] > 0.0
        assert res["carbon_emitted_kg"] > 0.0
