"""Unit and integration tests for optional carbon-aware reward mode (Level 3)."""

from __future__ import annotations

import math
import pytest

from src.config import get_config_section
from src.env.green_network_env import GreenNetworkEnv
from src.env.reward_engine import GreenRewardEngine


def _base_engine_kwargs() -> dict:
    return dict(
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
    )


def _sample_compute_kwargs(*, active_core_count: int = 4) -> dict:
    return dict(
        is_link_level=False,
        sleeping_links_now_count=0,
        total_backbone_links=16.0,
        active_core_count=active_core_count,
        total_core_count=4.0,
        core_switches=["c_0_0", "c_0_1", "c_1_0", "c_1_1"],
        link_utilizations={("c_0_0", "a_0_0"): 0.25},
        total_demand_mbps=400.0,
        predicted_next_demand_mbps=400.0,
        prev_step_demands_total=400.0,
        avg_delay_ms=2.0,
        packet_loss_rate=0.0,
        max_utilization=0.25,
        congested_links_count=0,
        action_changed=False,
        steps_in_action=5,
        overridden=False,
        switch_wakeups=0,
        port_wakeups=0,
        traffic_growth_rate=0.0,
    )


def test_config_json_has_backward_compatible_carbon_defaults() -> None:
    """config.json must expose carbon-aware keys with backward-compatible disabled defaults."""
    rew_cfg = get_config_section("reward")
    assert rew_cfg["carbon_aware_enabled"] is False
    assert float(rew_cfg["carbon_intensity_weight"]) == 0.0
    assert float(rew_cfg["carbon_intensity_reference_g_per_kwh"]) == 400.0


def test_disabled_carbon_aware_is_bit_for_bit_identical_to_baseline() -> None:
    """When carbon_aware_enabled=False, reward and components match baseline identically."""
    base_engine = GreenRewardEngine(**_base_engine_kwargs())
    disabled_engine = GreenRewardEngine(
        **_base_engine_kwargs(),
        carbon_aware_enabled=False,
        carbon_intensity_weight=0.75,
        carbon_intensity_reference_g_per_kwh=400.0,
    )
    kwargs = _sample_compute_kwargs(active_core_count=4)
    r_base, c_base = base_engine.compute(**kwargs, carbon_intensity_g_per_kwh=600.0)
    r_dis, c_dis = disabled_engine.compute(**kwargs, carbon_intensity_g_per_kwh=600.0)

    assert r_dis == r_base
    assert c_dis == c_base
    assert c_dis["carbon_multiplier"] == 1.0


def test_enabled_carbon_aware_stronger_penalty_at_high_intensity_preserves_sla() -> None:
    """Enabled carbon-aware mode scales energy penalty strictly higher at 600 vs 200 gCO2/kWh."""
    engine = GreenRewardEngine(
        **_base_engine_kwargs(),
        carbon_aware_enabled=True,
        carbon_intensity_weight=0.5,
        carbon_intensity_reference_g_per_kwh=400.0,
    )

    # All 4 cores active at low demand -> waste_penalty > 0, energy_reward == 0
    kwargs_waste = _sample_compute_kwargs(active_core_count=4)
    kwargs_waste["avg_delay_ms"] = 5.0  # SLA delay breach to verify SLA penalty preservation
    kwargs_waste["packet_loss_rate"] = 0.05

    r_low, c_low = engine.compute(**kwargs_waste, carbon_intensity_g_per_kwh=200.0)
    r_high, c_high = engine.compute(**kwargs_waste, carbon_intensity_g_per_kwh=600.0)

    assert math.isfinite(r_low) and math.isfinite(r_high)
    assert c_low["carbon_multiplier"] == pytest.approx(1.0)
    assert c_high["carbon_multiplier"] == pytest.approx(1.25)
    assert c_high["waste_penalty"] > c_low["waste_penalty"]
    assert r_high < r_low

    # SLA delay and packet loss penalties must remain untouched by carbon scaling
    assert c_high["delay_penalty"] == pytest.approx(c_low["delay_penalty"])
    assert c_high["loss_penalty"] == pytest.approx(c_low["loss_penalty"])


def test_green_network_env_carbon_aware_integration() -> None:
    """GreenNetworkEnv propagates carbon_aware config and exposes carbon_multiplier in info."""
    env_default = GreenNetworkEnv(topology_type="fattree_k4", max_steps_per_episode=10)
    assert env_default.carbon_aware_enabled is False
    _, reset_info = env_default.reset(seed=42)
    assert reset_info["carbon_multiplier"] == 1.0
    assert reset_info["reward_components"]["carbon_multiplier"] == 1.0

    _, r_def, _, _, info_def = env_default.step(7)
    assert info_def["carbon_multiplier"] == 1.0
    assert info_def["reward_components"]["carbon_multiplier"] == 1.0

    env_carbon = GreenNetworkEnv(
        topology_type="fattree_k4",
        max_steps_per_episode=10,
        carbon_aware_enabled=True,
        carbon_intensity_weight=0.5,
        carbon_intensity_reference_g_per_kwh=400.0,
    )
    env_carbon.power_model.profile.base_carbon_intensity_g_per_kwh = 600.0
    env_carbon.reset(seed=42)
    _, r_carb, _, _, info_carb = env_carbon.step(7)

    assert math.isfinite(r_carb)
    assert info_carb["carbon_multiplier"] > 1.0
    assert info_carb["reward_components"]["carbon_multiplier"] == info_carb["carbon_multiplier"]
    # With 4 cores active on low/moderate step demand, high carbon yields >= waste penalty (<= reward)
    assert r_carb <= r_def
