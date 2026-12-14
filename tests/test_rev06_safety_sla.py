"""Deterministic tests for REV-06 (RL-05 / BLOCKER-3): safety timing, override telemetry,
dwell/wake-up consistency, ECMP distribution, delivered/dropped conservation, and matched comparisons.
"""

import numpy as np

from src.env.green_network_env import GreenNetworkEnv
from src.network.traffic import FlowDemand
from src.agents.safety import SafeAgent
from src.agents.baselines import OSPFBaselineAgent
from src.agents.evaluate import evaluate_agent


def _heavy_inter_pod_demands() -> list[FlowDemand]:
    """Controlled inter-pod fixture that saturates 1 core (>1000 Mbps) but fits comfortably on 4 cores."""
    return [
        FlowDemand(flow_id="f1", src="h_0_0_0", dst="h_2_0_0", demand_mbps=350.0, duration_steps=2),
        FlowDemand(flow_id="f2", src="h_0_0_1", dst="h_3_0_0", demand_mbps=350.0, duration_steps=2),
        FlowDemand(flow_id="f3", src="h_1_0_0", dst="h_2_1_0", demand_mbps=350.0, duration_steps=2),
        FlowDemand(flow_id="f4", src="h_1_1_0", dst="h_3_1_1", demand_mbps=350.0, duration_steps=2),
    ]


def _light_inter_pod_demands() -> list[FlowDemand]:
    """Controlled light fixture easily served by 1 core with zero loss and low utilization."""
    return [
        FlowDemand(flow_id="l1", src="h_0_0_0", dst="h_2_0_0", demand_mbps=40.0, duration_steps=2),
        FlowDemand(flow_id="l2", src="h_1_0_0", dst="h_3_0_0", demand_mbps=40.0, duration_steps=2),
    ]


def test_causal_safety_timing_no_future_failure_leakage():
    """Safety mask at step t decision time must use observed failures from t-1, not future step t."""
    env = GreenNetworkEnv(topology_type="fattree_k4", k=4, max_steps_per_episode=6, use_safety_filter=True)
    fail_link = ("e_0_0", "a_0_0")
    canon = env._canon(fail_link)
    env.reset(seed=42, options={"failures": [{"link": fail_link, "start": 2, "end": 3}]})

    # Step 1: no failure yet
    env.step(7, external_demands=_light_inter_pod_demands())
    assert canon not in env._failed_now

    # Before step 2 executes, decision-time prediction must still see _failed_now (empty)
    outcomes_before_step2 = env.predict_action_outcomes()
    assert outcomes_before_step2[7] is not None
    assert outcomes_before_step2[7]["lost_mbps"] == 0.0

    # After step 2 executes, failure is observed in _failed_now
    _, _, _, _, info2 = env.step(7, external_demands=_light_inter_pod_demands())
    assert canon in env._failed_now
    assert f"{canon[0]}->{canon[1]}" in info2["failed_links"]


def test_forced_override_and_reason_telemetry():
    """Controlled heavy demand must force an override from action 0 and report consistent reason/mask."""
    env = GreenNetworkEnv(
        topology_type="fattree_k4",
        k=4,
        max_steps_per_episode=10,
        use_safety_filter=True,
        override_penalty_weight=2.0,
    )
    env.reset(seed=101)
    # Establish heavy demand telemetry at step 1
    env.step(7, external_demands=_heavy_inter_pod_demands())

    # Request unsafe 1-core action 0 at step 2
    _, _, _, _, info = env.step(0, external_demands=_heavy_inter_pod_demands())
    assert info["requested_action"] == 0
    assert info["action_overridden"] is True
    assert info["action"] != 0
    assert info["override_reason"] is not None
    assert info["feasibility_mask"][0] is False
    assert info["feasibility_mask"][info["action"]] is True
    assert info["reward_components"]["override_penalty"] == 2.0


def test_no_override_under_light_controlled_demand():
    """Controlled light demand must permit action 0 with action_overridden=False and override_reason=None."""
    env = GreenNetworkEnv(topology_type="fattree_k4", k=4, max_steps_per_episode=10, use_safety_filter=True)
    env.reset(seed=102)
    env.step(7, external_demands=_light_inter_pod_demands())

    _, _, _, _, info = env.step(0, external_demands=_light_inter_pod_demands())
    assert info["requested_action"] == 0
    assert info["action_overridden"] is False
    assert info["action"] == 0
    assert info["override_reason"] is None
    assert info["feasibility_mask"][0] is True


def test_dwell_and_wakeup_transition_energy_and_delay():
    """Verify min_dwell flapping penalty, waking_cores detection, transition energy, and wake-up delay."""
    env = GreenNetworkEnv(topology_type="fattree_k4", k=4, max_steps_per_episode=10, min_dwell_steps=3)
    env.reset(seed=103)

    # Step 1: drop to 1 core (c_0_0 active, 3 cores sleeping)
    _, _, _, _, i1 = env.step(0, external_demands=_light_inter_pod_demands())
    assert len(i1["active_cores"]) == 1
    assert i1["waking_cores"] == []
    assert i1["transition_energy_j"] == 0.0

    # Step 2: immediately wake all 4 cores before min_dwell_steps=3 -> triggers flapping + wake-up cost
    _, _, _, _, i2 = env.step(7, external_demands=_heavy_inter_pod_demands())
    assert len(i2["active_cores"]) == 4
    assert len(i2["waking_cores"]) == 3
    assert i2["switch_wakeups"] == 3
    assert i2["transition_energy_j"] == 3 * env.power_model.profile.wakeup_energy_penalty_j
    assert i2["wakeup_delay_ms"] > 0.0
    assert i2["reward_components"]["flapping_penalty"] > 0.0


def test_delivered_dropped_conservation_and_ecmp_balance():
    """Verify offered == delivered + lost conservation under both normal and overloaded conditions, and ECMP spread."""
    env = GreenNetworkEnv(topology_type="fattree_k4", k=4, max_steps_per_episode=10)
    env.reset(seed=104)

    # Normal load: 100% delivered, ECMP spreads across >1 core
    _, _, _, _, i_norm = env.step(7, external_demands=_heavy_inter_pod_demands())
    assert abs((i_norm["delivered_mbps_raw"] + i_norm["lost_mbps"]) - i_norm["offered_mbps"]) < 1e-6
    assert i_norm["lost_mbps"] == 0.0
    core_links_used = sum(
        1 for (u, v), load in env.link_loads.items()
        if (u.startswith("c_") or v.startswith("c_")) and load > 0.0
    )
    assert core_links_used >= 4

    # Overload fixture (>1000 Mbps on a single host link) must conserve offered == delivered + lost
    overload = [
        FlowDemand(flow_id="ov1", src="h_0_0_0", dst="h_2_0_0", demand_mbps=900.0, duration_steps=1),
        FlowDemand(flow_id="ov2", src="h_0_0_0", dst="h_3_0_0", demand_mbps=900.0, duration_steps=1),
    ]
    _, _, _, _, i_ov = env.step(7, external_demands=overload)
    assert abs((i_ov["delivered_mbps_raw"] + i_ov["lost_mbps"]) - i_ov["offered_mbps"]) < 1e-6
    assert i_ov["lost_mbps"] > 0.0


def test_raw_vs_shielded_vs_ospf_matched_traffic_k4_and_k6():
    """Compare raw always-green, SafeAgent-shielded, and OSPF under identical seed & traffic on k=4 and k=6."""
    class AlwaysGreen:
        name = "always-green"
        def predict(self, obs, deterministic=True):
            return 0

    for topo, k_val, intensity in [("fattree_k4", 4, 1.4), ("fattree_k6", 6, 1.45)]:
        env = GreenNetworkEnv(topology_type=topo, k=k_val, max_steps_per_episode=20)
        opts = {"intensity": intensity, "profile": "diurnal", "burst": False}
        raw = evaluate_agent(AlwaysGreen(), env, num_steps=20, seed=100010, options=opts, include_timeseries=False)
        safe = evaluate_agent(SafeAgent(AlwaysGreen(), env), env, num_steps=20, seed=100010, options=opts, include_timeseries=False)
        ospf = evaluate_agent(OSPFBaselineAgent(env=env), env, num_steps=20, seed=100010, options=opts, include_timeseries=False)

        assert safe["sla_violation_rate"] <= raw["sla_violation_rate"]
        assert safe["mean_packet_loss_percent"] <= raw["mean_packet_loss_percent"] + 1e-6
        assert ospf["switch_toggles"] == 0

