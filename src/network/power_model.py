"""
Power consumption model for data center switches and network links.

IMPORTANT: This is an analytical SIMULATION model. None of the power states
below (switch deep-sleep, EEE LPI, wake-up energy) are measured on hardware or
actually enforced by Open vSwitch/Mininet. Parameters are assumptions typical of
the IEEE 802.3az / green-networking literature and are configurable.

Three distinct, mutually exclusive mechanisms are modelled:
  1. Switch deep sleep  : whole chassis asleep -> `switch_sleep_power_w`, all ports off.
  2. Port admin-down    : link/port disabled (peer asleep, failed, or turned off) -> `port_off_power_w`.
  3. EEE / LPI          : link is UP but idle; port power interpolates between
                          `port_lpi_power_w` and `port_active_power_w` with the active-time fraction.

Units: power in W, energy in J (= W * s), reporting in kWh (= J / 3.6e6).
"""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional, Tuple

from src.metrics import (
    DEFAULT_CARBON_INTENSITY_G_PER_KWH,
    JOULES_PER_KWH,
    carbon_emissions_kg,
    carbon_savings_kg,
    energy_savings_percent as compute_energy_savings_percent,
    joules_to_kwh,
    watts_to_joules,
)


class PortState(str, Enum):
    ACTIVE = "active"   # link up, carrying traffic (EEE active fraction applies)
    LPI = "lpi"         # link up, EEE Low Power Idle (no traffic)
    OFF = "off"         # port administratively down / peer asleep / failed link


@dataclass
class SwitchPowerProfile:
    """Hardware energy profile for ONE 1U data-center switch (each Fat-Tree node = one such switch).

    Anchored to vendor datasheet *typical* power figures (see sources); values not in any datasheet
    are marked ASSUMPTION and are configurable:
      * Arista 7050S-64 (48xSFP+ + 4xQSFP+): ~125 W typical; per-port <2 W (DAC) / <3 W (optical) /
        <5 W (40G QSFP+) / <6 W (10GBASE-T).
      * Cisco Nexus 93180YC-EX: ~210 W typical (max ~470 W).  => a 1U 10G switch is ~125-210 W.
      * IEEE Std 802.3az-2010 (EEE / Low Power Idle) defines the idle-port saving mechanism only; the
        residual LPI power below is an ASSUMPTION.
    Fully active node with 6 used ports = 140 + 6 x 3 = 158 W (inside the 125-210 W datasheet range).
    """
    model_name: str = "1U-10G-DC-Switch (Arista 7050 / Nexus 93180 class)"
    chassis_base_power_w: float = 140.0   # Idle floor (fans, CPU, ASIC); datasheet typical range 125-210 W incl. ports
    switch_sleep_power_w: float = 8.0     # ASSUMPTION: low-power standby (management plane alive); no vendor datasheet
    port_active_power_w: float = 3.0      # Datasheet: <3 W per 10G optical port (Arista 7050), <2 W DAC, <6 W 10GBASE-T
    port_lpi_power_w: float = 0.5         # ASSUMPTION: EEE LPI residual (~85% below active), IEEE 802.3az
    port_off_power_w: float = 0.0         # Power per administratively-down port
    eee_min_active_fraction: float = 0.05  # LPI refresh/wake overhead: min fraction of time in active
    lpi_util_threshold: float = 0.0       # utilization <= threshold => port is in pure LPI
    # Transition costs (Fast-Wake Low-Power Standby: chassis stays at 8W Suspend-to-RAM, not cold power-off)
    wakeup_energy_penalty_j: float = 350.0   # standby -> active (ASIC wake + link training), ~140 W * ~2.5 s (derived)
    port_wakeup_energy_j: float = 2.0        # admin-down -> up of a single port (link training)
    wakeup_latency_s: float = 2.5            # physical fast-wake time from 8W low-power standby
    wakeup_sync_delay_ms: float = 0.45       # transient ASIC/table sync delay while switch is waking up
    wakeup_capacity_factor: float = 0.90     # effective forwarding capacity ratio during wake-up window
    # Carbon emission parameters (Türkiye / EU grid average ~420 g CO2 / kWh)
    base_carbon_intensity_g_per_kwh: float = 420.0


class NetworkPowerModel:
    """
    Computes real-time network power (W), transition energy (J), carbon emissions (g CO2),
    and accumulated energy (J / kWh).
    """

    def __init__(self, profile: SwitchPowerProfile = None):
        self.profile = profile or SwitchPowerProfile()
        self.total_energy_consumed_joules = 0.0
        self.total_carbon_emitted_g = 0.0
        self.total_carbon_saved_g = 0.0

    # ------------------------------------------------------------------ ports
    def port_state(self, link_up: bool, utilization: float = 1.0) -> PortState:
        """EEE/port-off classification. If utilization is unknown (None) the port is treated as active."""
        if not link_up:
            return PortState.OFF
        if utilization is not None and utilization <= self.profile.lpi_util_threshold:
            return PortState.LPI
        return PortState.ACTIVE

    def calculate_port_power(self, link_up: bool, utilization: Optional[float] = None) -> float:
        """
        Port power in W.
          OFF    -> port_off_power_w
          LPI    -> port_lpi_power_w
          ACTIVE -> LPI + (active - LPI) * clip(util + eee_min_active_fraction, 0, 1)
        With utilization=None the port is assumed fully active (legacy behaviour).
        """
        p = self.profile
        if not link_up:
            return p.port_off_power_w
        if utilization is None:
            return p.port_active_power_w
        if utilization <= p.lpi_util_threshold:
            return p.port_lpi_power_w
        frac = min(1.0, max(0.0, utilization) + p.eee_min_active_fraction)
        return p.port_lpi_power_w + (p.port_active_power_w - p.port_lpi_power_w) * frac

    # --------------------------------------------------------------- switches
    def calculate_switch_power(self, is_active: bool, active_ports_count: int, total_ports_count: int) -> float:
        """
        Legacy per-switch API. Active ports are fully active; the remaining ports are
        administratively OFF (previously mis-modelled as LPI). Sleeping switch = deep sleep.
        """
        if not is_active:
            return self.profile.switch_sleep_power_w
        off_ports = max(0, total_ports_count - active_ports_count)
        return (
            self.profile.chassis_base_power_w
            + active_ports_count * self.profile.port_active_power_w
            + off_ports * self.profile.port_off_power_w
        )

    def calculate_total_power(
        self,
        switch_states: Dict[str, bool],
        link_states: Dict[tuple, bool],
        switch_port_counts: Dict[str, int],
        link_utilizations: Optional[Dict[tuple, float]] = None,
    ) -> Dict[str, float]:
        """
        Total power across switches. If `link_utilizations` is given, EEE/LPI scaling applies
        to active ports; otherwise active ports draw full port power.
        Returns a breakdown dictionary (power in W).
        """
        prof = self.profile
        total_switch_power = 0.0
        active_switches = 0
        sleeping_switches = 0
        ports_active = ports_lpi = ports_off = 0

        # Port power per awake switch; ports of sleeping switches are covered by deep-sleep power.
        port_power: Dict[str, float] = {s: 0.0 for s in switch_states}
        linked_ports: Dict[str, int] = {s: 0 for s in switch_states}
        for link, is_up in link_states.items():
            util = link_utilizations.get(link) if link_utilizations is not None else None
            for node in link:
                if node in port_power and switch_states.get(node, True):
                    linked_ports[node] += 1
                    port_power[node] += self.calculate_port_power(is_up, util)
                    if not is_up:
                        ports_off += 1
                    elif util is not None and util <= prof.lpi_util_threshold:
                        ports_lpi += 1
                    else:
                        ports_active += 1

        for sw_id, is_active in switch_states.items():
            total_ports = switch_port_counts.get(sw_id, 8)
            if is_active:
                total_switch_power += prof.chassis_base_power_w + port_power[sw_id]
                active_switches += 1
                # ports without any link entry are administratively off (power = port_off_power_w)
                unlinked = max(0, total_ports - linked_ports[sw_id])
                total_switch_power += unlinked * prof.port_off_power_w
                ports_off += unlinked
            else:
                total_switch_power += prof.switch_sleep_power_w
                sleeping_switches += 1
                ports_off += total_ports

        # Reference: everything awake with all ports fully active (no sleep, no EEE)
        max_possible_power = sum(
            prof.chassis_base_power_w + (switch_port_counts.get(s, 8) * prof.port_active_power_w)
            for s in switch_states
        )

        energy_savings_pct = compute_energy_savings_percent(max_possible_power, total_switch_power)
        energy_savings_percent = energy_savings_pct if energy_savings_pct is not None else 0.0

        return {
            "total_power_w": round(total_switch_power, 2),
            "max_power_w": round(max_possible_power, 2),
            "energy_savings_percent": round(energy_savings_percent, 2),
            "active_switches": active_switches,
            "sleeping_switches": sleeping_switches,
            "ports_active": ports_active,
            "ports_lpi": ports_lpi,
            "ports_off": ports_off,
        }

    # ------------------------------------------------------------ transitions
    def transition_energy_j(
        self,
        prev_switch_states: Optional[Dict[str, bool]],
        new_switch_states: Dict[str, bool],
        prev_link_states: Optional[Dict[tuple, bool]] = None,
        new_link_states: Optional[Dict[tuple, bool]] = None,
    ) -> Dict[str, float]:
        """
        Energy (J) spent on state changes between two steps:
          - switch sleep -> active:  wakeup_energy_penalty_j each (its ports are included)
          - port off -> up (only for links whose endpoints did not just wake): port_wakeup_energy_j each
        Also returns counts of switch and port transitions (both directions) for switching metrics.
        """
        prof = self.profile
        switch_wakeups = 0
        switch_sleeps = 0
        woken: set = set()
        if prev_switch_states is not None:
            for sw, now_on in new_switch_states.items():
                was_on = prev_switch_states.get(sw, True)
                if now_on and not was_on:
                    switch_wakeups += 1
                    woken.add(sw)
                elif was_on and not now_on:
                    switch_sleeps += 1

        port_wakeups = 0
        port_sleeps = 0
        if prev_link_states is not None and new_link_states is not None:
            for link, up in new_link_states.items():
                was_up = prev_link_states.get(link, True)
                if up == was_up:
                    continue
                if up and not (link[0] in woken or link[1] in woken):
                    port_wakeups += 1
                elif not up and not (link[0] in self._slept(prev_switch_states, new_switch_states)
                                     or link[1] in self._slept(prev_switch_states, new_switch_states)):
                    port_sleeps += 1

        energy = switch_wakeups * prof.wakeup_energy_penalty_j + port_wakeups * prof.port_wakeup_energy_j
        return {
            "transition_energy_j": float(energy),
            "switch_wakeups": switch_wakeups,
            "switch_sleeps": switch_sleeps,
            "port_wakeups": port_wakeups,
            "port_sleeps": port_sleeps,
            "waking_switches": sorted(woken),
        }

    @staticmethod
    def _slept(prev: Optional[Dict[str, bool]], new: Dict[str, bool]) -> set:
        if prev is None:
            return set()
        return {s for s, on in new.items() if (not on) and prev.get(s, True)}

    def step_energy_j(self, power_w: float, duration_s: float, transition_j: float = 0.0) -> float:
        """Energy of one control interval in J: P * dt + transition energy. Accumulates the total."""
        e = watts_to_joules(power_w, duration_s) + float(transition_j)
        self.total_energy_consumed_joules += e
        return e

    # ------------------------------------------------------------ carbon emissions
    def get_grid_carbon_intensity(self, step: int = 0) -> float:
        """
        Returns grid carbon intensity in g CO2 / kWh.
        Models realistic diurnal renewable energy mix (solar peak during midday lowers grid carbon
        intensity; evening/night fossil peak raises intensity around base_carbon_intensity_g_per_kwh).
        """
        import math
        base = self.profile.base_carbon_intensity_g_per_kwh
        # 120 steps = 24h cycle; midday solar lowers carbon intensity by ~15%, evening peak raises by ~15%
        cycle = (step % 120) / 120.0
        variation = -0.14 * math.sin(2.0 * math.pi * cycle - (math.pi / 2.0))
        return round(float(base * (1.0 + variation)), 2)

    def calculate_carbon_metrics(
        self,
        total_power_w: float,
        ospf_power_w: float,
        max_power_w: float,
        duration_s: float,
        transition_j: float = 0.0,
        step: int = 0,
    ) -> Dict[str, float]:
        """
        Computes real-time and cumulative carbon emission metrics (g CO2).
        Accounts for both steady-state switch power and wake-up transition energy spikes.
        """
        ci_g_per_kwh = self.get_grid_carbon_intensity(step)
        ci_g_per_wh = ci_g_per_kwh / 1000.0

        # Effective power including transition surge over the control interval
        trans_power_equiv_w = (transition_j / duration_s) if duration_s > 0 else 0.0
        effective_power_w = total_power_w + trans_power_equiv_w

        # Hourly emission rates (g CO2 / hour)
        current_co2_g_hr = effective_power_w * ci_g_per_wh
        ospf_co2_g_hr = ospf_power_w * ci_g_per_wh
        max_co2_g_hr = max_power_w * ci_g_per_wh

        # Signed CO2 difference vs OSPF and vs Max (allows negative savings when transition spikes exceed baseline)
        saved_vs_ospf_g_hr = ospf_co2_g_hr - current_co2_g_hr
        saved_vs_max_g_hr = max_co2_g_hr - current_co2_g_hr

        # Step energy in kWh -> exact kg and g of CO2 for this step (ci_kg_per_kwh = ci_g_per_kwh / 1000)
        ci_kg_per_kwh = ci_g_per_kwh / 1000.0
        step_kwh = joules_to_kwh(watts_to_joules(total_power_w, duration_s) + transition_j)
        ospf_step_kwh = joules_to_kwh(watts_to_joules(ospf_power_w, duration_s))
        step_emitted_kg = carbon_emissions_kg(step_kwh, ci_kg_per_kwh)
        step_saved_vs_ospf_kg = carbon_savings_kg(ospf_step_kwh, step_kwh, ci_kg_per_kwh)
        step_emitted_g = step_emitted_kg * 1000.0
        step_saved_vs_ospf_g = step_saved_vs_ospf_kg * 1000.0

        self.total_carbon_emitted_g += step_emitted_g
        self.total_carbon_saved_g += step_saved_vs_ospf_g

        return {
            "carbon_intensity_g_kwh": round(ci_g_per_kwh, 1),
            "carbon_intensity_kg_kwh": round(ci_kg_per_kwh, 4),
            "carbon_emission_g_hr": round(current_co2_g_hr, 1),
            "ospf_carbon_g_hr": round(ospf_co2_g_hr, 1),
            "saved_carbon_vs_ospf_g_hr": round(saved_vs_ospf_g_hr, 1),
            "saved_carbon_total_g_hr": round(saved_vs_max_g_hr, 1),
            "saved_carbon_daily_kg": round((saved_vs_ospf_g_hr * 24.0) / 1000.0, 2),
            "saved_carbon_total_daily_kg": round((saved_vs_max_g_hr * 24.0) / 1000.0, 2),
            "step_carbon_emitted_g": round(step_emitted_g, 3),
            "step_carbon_saved_g": round(step_saved_vs_ospf_g, 3),
            "step_carbon_emitted_kg": round(step_emitted_kg, 6),
            "step_carbon_saved_kg": round(step_saved_vs_ospf_kg, 6),
            "episode_carbon_emitted_g": round(self.total_carbon_emitted_g, 2),
            "episode_carbon_saved_g": round(self.total_carbon_saved_g, 2),
        }

    @property
    def total_energy_kwh(self) -> float:
        return joules_to_kwh(self.total_energy_consumed_joules)

    def reset_energy_counter(self):
        self.total_energy_consumed_joules = 0.0
        self.total_carbon_emitted_g = 0.0
        self.total_carbon_saved_g = 0.0
