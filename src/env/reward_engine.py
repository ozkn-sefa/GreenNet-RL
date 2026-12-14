"""Multi-objective green networking reward engine (CC-01).

Centralizes energy, waste/capacity-matching, delay/SLA, packet-loss, congestion,
switching/flapping, wake-up, and override-penalty calculations with explicit typing.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Set, Tuple
import numpy as np

from src.config import get_config_section


class GreenRewardEngine:
    """Computes step reward and per-component diagnostics for ``GreenNetworkEnv``."""

    def __init__(
        self,
        *,
        reward_cfg: Mapping[str, float],
        reward_scale: float,
        energy_weight: float,
        delay_weight: float,
        loss_weight: float,
        sla_delay_ms: float,
        min_dwell_steps: int,
        override_penalty_weight: float,
        carbon_aware_enabled: bool = False,
        carbon_intensity_weight: float = 0.0,
        carbon_intensity_reference_g_per_kwh: float = 400.0,
    ) -> None:
        self.reward_cfg = dict(reward_cfg)
        self.reward_scale = float(reward_scale)
        self.energy_weight = float(energy_weight)
        self.delay_weight = float(delay_weight)
        self.loss_weight = float(loss_weight)
        self.sla_delay_ms = float(sla_delay_ms)
        self.min_dwell_steps = int(min_dwell_steps)
        self.override_penalty_weight = float(override_penalty_weight)
        self.carbon_aware_enabled = bool(carbon_aware_enabled)
        ci_w = float(carbon_intensity_weight)
        if not np.isfinite(ci_w) or ci_w < 0.0:
            raise ValueError(f"carbon_intensity_weight must be finite and non-negative, got {carbon_intensity_weight!r}.")
        ci_ref = float(carbon_intensity_reference_g_per_kwh)
        if not np.isfinite(ci_ref) or ci_ref <= 0.0:
            raise ValueError(
                f"carbon_intensity_reference_g_per_kwh must be finite and positive, got {carbon_intensity_reference_g_per_kwh!r}."
            )
        self.carbon_intensity_weight = ci_w
        self.carbon_intensity_reference_g_per_kwh = ci_ref
        self.coeffs: Dict[str, float] = {
            str(k): float(v) for k, v in get_config_section("reward")["coefficients"].items()
        }

    def compute_carbon_multiplier(self, carbon_intensity_g_per_kwh: Optional[float] = None) -> float:
        """Compute bounded monotonic carbon multiplier (>= 1.0; exactly 1.0 when disabled)."""
        if not self.carbon_aware_enabled or self.carbon_intensity_weight <= 0.0:
            return 1.0
        ci = (
            self.carbon_intensity_reference_g_per_kwh
            if carbon_intensity_g_per_kwh is None
            else float(carbon_intensity_g_per_kwh)
        )
        if not np.isfinite(ci) or ci < 0.0:
            raise ValueError(f"carbon_intensity_g_per_kwh must be finite and non-negative, got {carbon_intensity_g_per_kwh!r}.")
        excess_ratio = max(0.0, (ci - self.carbon_intensity_reference_g_per_kwh) / self.carbon_intensity_reference_g_per_kwh)
        return float(1.0 + self.carbon_intensity_weight * excess_ratio)

    @staticmethod
    def _estimate_k6_safe_cores(decision_demand: float) -> int:
        if decision_demand < 130.0:
            return 1
        if decision_demand < 280.0:
            return 2
        if decision_demand < 460.0:
            return 3
        if decision_demand < 850.0:
            return 4
        if decision_demand < 1500.0:
            return 6
        if decision_demand < 2300.0:
            return 7
        if decision_demand < 3100.0:
            return 8
        return 9

    def compute(
        self,
        *,
        is_link_level: bool,
        sleeping_links_now_count: int,
        total_backbone_links: float,
        active_core_count: int,
        total_core_count: float,
        core_switches: Sequence[str],
        link_utilizations: Mapping[Tuple[str, str], float],
        total_demand_mbps: float,
        predicted_next_demand_mbps: float,
        prev_step_demands_total: Optional[float],
        avg_delay_ms: float,
        packet_loss_rate: float,
        max_utilization: float,
        congested_links_count: int,
        action_changed: bool,
        steps_in_action: int,
        overridden: bool,
        switch_wakeups: int,
        port_wakeups: int,
        traffic_growth_rate: float,
        carbon_intensity_g_per_kwh: Optional[float] = None,
    ) -> Tuple[float, Dict[str, float]]:
        """Compute scalar step reward and full ``reward_components`` dictionary."""
        cfg = self.reward_cfg
        c = self.coeffs
        if is_link_level:
            link_saving_ratio = sleeping_links_now_count / max(1.0, total_backbone_links)
            energy_reward = link_saving_ratio * c["energy_base_reward"] * (self.energy_weight / 2.5) * cfg["energy"]
            waste_penalty = 0.0
        else:
            core_saving_ratio = (total_core_count - active_core_count) / max(1.0, total_core_count)
            energy_reward = core_saving_ratio * c["energy_base_reward"] * (self.energy_weight / 2.5) * cfg["energy"]

            effective_demand_for_waste = max(total_demand_mbps, predicted_next_demand_mbps)
            if int(total_core_count) == 9:
                obs_demand = (
                    prev_step_demands_total
                    if (prev_step_demands_total is not None and prev_step_demands_total > 0)
                    else total_demand_mbps
                )
                decision_demand = 0.70 * obs_demand + 0.30 * effective_demand_for_waste
                estimated_safe_cores = self._estimate_k6_safe_cores(decision_demand)
                waste_penalty = 0.0
                if active_core_count > estimated_safe_cores:
                    waste_penalty = (active_core_count - estimated_safe_cores) * c["waste_penalty_per_core"] * cfg["waste"]
                elif active_core_count < estimated_safe_cores:
                    waste_penalty = (estimated_safe_cores - active_core_count) * c["deficit_penalty_per_core"] * cfg["congestion"]
            else:
                estimated_safe_cores = max(1, int(np.ceil(effective_demand_for_waste / 1100.0)))
                core_set: Set[str] = set(core_switches)
                backbone_utils = [
                    u for (u_node, v_node), u in link_utilizations.items()
                    if u_node in core_set or v_node in core_set
                ]
                backbone_max_util = max(backbone_utils) if backbone_utils else max_utilization
                waste_penalty = 0.0
                if active_core_count > estimated_safe_cores and backbone_max_util < 0.70:
                    waste_penalty = (active_core_count - estimated_safe_cores) * c["waste_penalty_per_core"] * cfg["waste"]

        carbon_multiplier = self.compute_carbon_multiplier(carbon_intensity_g_per_kwh)
        if carbon_multiplier != 1.0:
            energy_reward = float(energy_reward * carbon_multiplier)
            waste_penalty = float(waste_penalty * carbon_multiplier)

        delay_penalty = (avg_delay_ms / c["delay_norm_ms"]) * self.delay_weight * cfg["delay"]
        if avg_delay_ms > self.sla_delay_ms:
            delay_penalty += (avg_delay_ms - self.sla_delay_ms) * c["sla_delay_excess_coeff"] * cfg["delay"]

        loss_penalty = (packet_loss_rate * c["loss_scale"]) * self.loss_weight * cfg["loss"]
        congestion_penalty = (congested_links_count * c["congestion_per_link"] * cfg["congestion"]) if congested_links_count > 0 else 0.0
        switching_penalty = c["switching_cost"] * cfg["switching"] if action_changed else 0.0

        flapping_penalty = 0.0
        if action_changed and steps_in_action < self.min_dwell_steps and not overridden:
            flapping_penalty = float(self.min_dwell_steps - steps_in_action) * c["flapping_per_step"] * cfg.get("switching", 1.0)

        wakeup_mult = c["wakeup_mult_base"]
        if switch_wakeups > 0:
            if traffic_growth_rate > 0.08 and max_utilization < 0.75 and packet_loss_rate <= 1e-5:
                wakeup_mult = c["wakeup_mult_proactive"]
            elif max_utilization >= 0.85 or packet_loss_rate > 0.005:
                wakeup_mult = c["wakeup_mult_reactive"]
        wakeup_penalty = wakeup_mult * switch_wakeups * cfg["wakeup"]
        port_wakeup_penalty = c["port_wakeup_coeff"] * port_wakeups * cfg["wakeup"]

        override_penalty = 0.0
        if overridden and self.override_penalty_weight > 0.0:
            override_penalty = self.override_penalty_weight * cfg.get("override", 1.0)

        reward = float(
            energy_reward
            - waste_penalty
            - delay_penalty
            - loss_penalty
            - congestion_penalty
            - switching_penalty
            - flapping_penalty
            - wakeup_penalty
            - port_wakeup_penalty
            - override_penalty
        ) * self.reward_scale

        components: Dict[str, float] = {
            "energy_reward": float(energy_reward),
            "waste_penalty": float(waste_penalty),
            "delay_penalty": float(delay_penalty),
            "loss_penalty": float(loss_penalty),
            "congestion_penalty": float(congestion_penalty),
            "switching_penalty": float(switching_penalty),
            "flapping_penalty": float(flapping_penalty),
            "wakeup_penalty": float(wakeup_penalty),
            "port_wakeup_penalty": float(port_wakeup_penalty),
            "override_penalty": float(override_penalty),
            "carbon_multiplier": float(carbon_multiplier),
            "net_reward": float(reward),
        }
        return reward, components

