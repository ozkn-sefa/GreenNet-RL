"""Multi-objective green networking reward engine (CC-01).

Centralizes energy, waste/capacity-matching, delay/SLA, packet-loss, congestion,
switching/flapping, wake-up, and override-penalty calculations with explicit typing.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Set, Tuple
import numpy as np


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
        reward_mode: str = "legacy",
    ) -> None:
        self.reward_cfg = dict(reward_cfg)
        self.reward_scale = float(reward_scale)
        self.energy_weight = float(energy_weight)
        self.delay_weight = float(delay_weight)
        self.loss_weight = float(loss_weight)
        self.sla_delay_ms = float(sla_delay_ms)
        self.min_dwell_steps = int(min_dwell_steps)
        self.override_penalty_weight = float(override_penalty_weight)
        mode = str(reward_mode).lower().strip()
        if mode not in ("legacy", "physics_util"):
            raise ValueError(f"Unsupported reward_mode={reward_mode!r}; expected 'legacy' or 'physics_util'.")
        self.reward_mode = mode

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
        cap_scale: float = 1.0,
    ) -> Tuple[float, Dict[str, float]]:
        """Compute scalar step reward and full ``reward_components`` dictionary."""
        cfg = self.reward_cfg
        if is_link_level:
            link_saving_ratio = sleeping_links_now_count / max(1.0, total_backbone_links)
            energy_reward = link_saving_ratio * 16.0 * (self.energy_weight / 2.5) * cfg["energy"]
            waste_penalty = 0.0
        else:
            core_saving_ratio = (total_core_count - active_core_count) / max(1.0, total_core_count)
            energy_reward = core_saving_ratio * 16.0 * (self.energy_weight / 2.5) * cfg["energy"]

            core_set: Set[str] = set(core_switches)
            backbone_utils = [
                u for (u_node, v_node), u in link_utilizations.items()
                if u_node in core_set or v_node in core_set
            ]
            backbone_max_util = max(backbone_utils) if backbone_utils else max_utilization

            if self.reward_mode == "physics_util":
                # Lookup-table-free physics/utilization reward:
                # uses ONLY measured backbone utilization, energy, delay, loss, and switching.
                waste_penalty = 0.0
                if active_core_count > 1 and backbone_max_util < 0.35:
                    idle_headroom = (0.35 - backbone_max_util) / 0.35
                    waste_penalty = idle_headroom * (active_core_count - 1) * 0.8 * cfg["waste"]
                elif active_core_count < total_core_count and backbone_max_util > 0.72:
                    headroom_deficit = (backbone_max_util - 0.72) / 0.28
                    waste_penalty = headroom_deficit * 6.0 * cfg["congestion"]
            else:
                scale = max(1e-6, float(cap_scale))
                effective_demand_for_waste = max(total_demand_mbps, predicted_next_demand_mbps)
                if int(total_core_count) == 9:
                    obs_demand = (
                        prev_step_demands_total
                        if (prev_step_demands_total is not None and prev_step_demands_total > 0)
                        else total_demand_mbps
                    )
                    decision_demand = 0.70 * obs_demand + 0.30 * effective_demand_for_waste
                    estimated_safe_cores = self._estimate_k6_safe_cores(decision_demand / scale)
                    waste_penalty = 0.0
                    if active_core_count > estimated_safe_cores:
                        waste_penalty = (active_core_count - estimated_safe_cores) * 3.5 * cfg["waste"]
                    elif active_core_count < estimated_safe_cores:
                        waste_penalty = (estimated_safe_cores - active_core_count) * 4.5 * cfg["congestion"]
                else:
                    estimated_safe_cores = max(1, int(np.ceil(effective_demand_for_waste / (1100.0 * scale))))
                    waste_penalty = 0.0
                    if active_core_count > estimated_safe_cores and backbone_max_util < 0.70:
                        waste_penalty = (active_core_count - estimated_safe_cores) * 3.5 * cfg["waste"]

        delay_penalty = (avg_delay_ms / 2.5) * self.delay_weight * cfg["delay"]
        if avg_delay_ms > self.sla_delay_ms:
            delay_penalty += (avg_delay_ms - self.sla_delay_ms) * 6.0 * cfg["delay"]

        loss_penalty = (packet_loss_rate * 50.0) * self.loss_weight * cfg["loss"]
        congestion_penalty = (congested_links_count * 1.5 * cfg["congestion"]) if congested_links_count > 0 else 0.0
        switching_penalty = 0.2 * cfg["switching"] if action_changed else 0.0

        flapping_penalty = 0.0
        if action_changed and steps_in_action < self.min_dwell_steps and not overridden:
            flapping_penalty = float(self.min_dwell_steps - steps_in_action) * 1.5 * cfg.get("switching", 1.0)

        wakeup_mult = 0.5
        if switch_wakeups > 0:
            if traffic_growth_rate > 0.08 and max_utilization < 0.75 and packet_loss_rate <= 1e-5:
                wakeup_mult = 0.30
            elif max_utilization >= 0.85 or packet_loss_rate > 0.005:
                wakeup_mult = 0.75
        wakeup_penalty = wakeup_mult * switch_wakeups * cfg["wakeup"]
        port_wakeup_penalty = 0.05 * port_wakeups * cfg["wakeup"]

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
            "net_reward": float(reward),
        }
        return reward, components

