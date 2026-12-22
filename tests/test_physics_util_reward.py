"""Unit tests for the lookup-table-free ``physics_util`` reward mode."""

import pytest
from src.env.reward_engine import GreenRewardEngine


def _make_engine(mode: str) -> GreenRewardEngine:
    return GreenRewardEngine(
        reward_cfg={
            "energy": 1.0,
            "waste": 1.0,
            "delay": 1.0,
            "loss": 1.0,
            "congestion": 1.0,
            "switching": 1.0,
            "wakeup": 1.0,
            "override": 1.0,
        },
        reward_scale=1.0,
        energy_weight=2.5,
        delay_weight=1.0,
        loss_weight=5.0,
        sla_delay_ms=3.5,
        min_dwell_steps=3,
        override_penalty_weight=0.0,
        reward_mode=mode,
    )


def _compute(eng: GreenRewardEngine, active_cores: int, util: float, demand: float = 500.0):
    return eng.compute(
        is_link_level=False,
        sleeping_links_now_count=0,
        total_backbone_links=18.0,
        active_core_count=active_cores,
        total_core_count=9.0,
        core_switches=["c_0_0", "c_0_1"],
        link_utilizations={("c_0_0", "a_0"): util},
        total_demand_mbps=demand,
        predicted_next_demand_mbps=demand,
        prev_step_demands_total=demand,
        avg_delay_ms=0.6,
        packet_loss_rate=0.0,
        max_utilization=util,
        congested_links_count=0,
        action_changed=False,
        steps_in_action=5,
        overridden=False,
        switch_wakeups=0,
        port_wakeups=0,
        traffic_growth_rate=0.0,
    )


def test_physics_util_invalid_mode_raises():
    with pytest.raises(ValueError, match="Unsupported reward_mode"):
        _make_engine("does_not_exist")


def test_physics_util_prefers_fewer_cores_when_low_util():
    eng = _make_engine("physics_util")
    r_1, c_1 = _compute(eng, active_cores=1, util=0.10, demand=9999.0)
    r_9, c_9 = _compute(eng, active_cores=9, util=0.10, demand=9999.0)
    assert r_1 > r_9
    assert c_1["waste_penalty"] == 0.0
    assert c_9["waste_penalty"] > 0.0


def test_physics_util_penalizes_near_saturation_without_lookup_table():
    eng = _make_engine("physics_util")
    _, c_low_demand_hot = _compute(eng, active_cores=2, util=0.90, demand=50.0)
    _, c_full_hot = _compute(eng, active_cores=9, util=0.90, demand=50.0)
    assert c_low_demand_hot["waste_penalty"] > 0.0
    assert c_full_hot["waste_penalty"] == 0.0


def test_physics_util_zero_waste_in_sweet_spot():
    eng = _make_engine("physics_util")
    _, comps = _compute(eng, active_cores=4, util=0.55, demand=500.0)
    assert comps["waste_penalty"] == 0.0

