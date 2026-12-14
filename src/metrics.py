"""Unified, scientifically consistent metrics engine for GreenNet-RL.

Centralizes power, energy, latency, traffic-weighted packet loss, savings, and
carbon emission calculations so environment steps, offline benchmarks, validation
scripts, and live arena comparisons share identical units and formulas.

Units:
  - Power: Watts (W)
  - Duration: seconds (s)
  - Energy: Joules (J = W * s) and kilowatt-hours (kWh = J / 3_600_000)
  - Latency: milliseconds (ms), flow-level traffic-weighted estimates (not packet-level)
  - Traffic rate: Mbps; traffic volume: Mbit (= Mbps * s)
  - Carbon intensity: kg CO2 / kWh; carbon emissions: kg CO2

NOTE: Power states (deep sleep, port-off, IEEE 802.3az EEE/LPI) and grid carbon
intensity are analytical simulation assumptions, not empirical hardware measurements.
"""

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Union
import numpy as np

from src.config import get_config_section

_ENV_CFG = get_config_section("environment")
_PWR_CFG = get_config_section("power_model")

JOULES_PER_KWH: float = 3_600_000.0
SYNTHETIC_DEFAULT_STEP_DURATION_S: float = float(_ENV_CFG["step_duration_s"])
DEFAULT_CARBON_INTENSITY_G_PER_KWH: float = float(_PWR_CFG["base_carbon_intensity_g_per_kwh"])
DEFAULT_CARBON_INTENSITY_KG_PER_KWH: float = DEFAULT_CARBON_INTENSITY_G_PER_KWH / 1000.0


def _validate_finite(name: str, value: float) -> float:
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return val


def validate_duration_s(duration_s: float) -> float:
    """Validate that a sampling duration in seconds is finite and strictly positive."""
    val = _validate_finite("duration_s", duration_s)
    if val <= 0.0:
        raise ValueError(f"duration_s must be positive, got {duration_s!r}")
    return val


def watts_to_joules(power_w: float, duration_s: float) -> float:
    """Convert steady-state power (W) over ``duration_s`` (s) into Joules (J)."""
    p = _validate_finite("power_w", power_w)
    dt = _validate_finite("duration_s", duration_s)
    if dt < 0.0:
        raise ValueError(f"duration_s must be non-negative, got {duration_s!r}")
    return p * dt


def joules_to_kwh(joules: float) -> float:
    """Convert energy in Joules (J) to kilowatt-hours (kWh)."""
    return _validate_finite("joules", joules) / JOULES_PER_KWH


def power_to_energy_kwh(power_w: float, duration_s: float) -> float:
    """Compute energy in kWh from power (W) and duration (s): ``power_w * duration_s / 3_600_000``."""
    return watts_to_joules(power_w, duration_s) / JOULES_PER_KWH


def energy_breakdown_kwh(steady_state_j: float, transition_j: float) -> Dict[str, float]:
    """Return distinct steady-state, transition, and total energy in kWh without double counting."""
    ss_j = _validate_finite("steady_state_j", steady_state_j)
    tr_j = _validate_finite("transition_j", transition_j)
    total_j = ss_j + tr_j
    return {
        "steady_state_energy_kwh": joules_to_kwh(ss_j),
        "transition_energy_kwh": joules_to_kwh(tr_j),
        "total_energy_kwh": joules_to_kwh(total_j),
    }


def energy_savings_percent(baseline_energy: float, agent_energy: float) -> Optional[float]:
    """Compute signed energy savings percentage relative to ``baseline_energy``.

    Formula: ``100 * (baseline_energy - agent_energy) / baseline_energy``.
    Returns negative values when ``agent_energy > baseline_energy``.
    Returns ``None`` when ``baseline_energy <= 0`` (explicit zero-denominator handling).
    """
    base = _validate_finite("baseline_energy", baseline_energy)
    agent = _validate_finite("agent_energy", agent_energy)
    if base <= 0.0:
        return None
    return 100.0 * (base - agent) / base


def carbon_emissions_kg(
    energy_kwh: float,
    intensity_kg_per_kwh: float = DEFAULT_CARBON_INTENSITY_KG_PER_KWH,
) -> float:
    """Compute carbon emissions in kg CO2: ``energy_kwh * intensity_kg_per_kwh``."""
    e = _validate_finite("energy_kwh", energy_kwh)
    ci = _validate_finite("intensity_kg_per_kwh", intensity_kg_per_kwh)
    if ci < 0.0:
        raise ValueError(f"intensity_kg_per_kwh must be non-negative, got {intensity_kg_per_kwh!r}")
    return e * ci


def carbon_savings_kg(
    baseline_energy_kwh: float,
    agent_energy_kwh: float,
    intensity_kg_per_kwh: float = DEFAULT_CARBON_INTENSITY_KG_PER_KWH,
) -> float:
    """Compute signed carbon savings in kg CO2 without clipping negative values."""
    base_kg = carbon_emissions_kg(baseline_energy_kwh, intensity_kg_per_kwh)
    agent_kg = carbon_emissions_kg(agent_energy_kwh, intensity_kg_per_kwh)
    return base_kg - agent_kg


def format_metric(value: Optional[float], fmt: str = ".2f", suffix: str = "") -> str:
    """Format an optional numeric metric for CLI display without masking ``None`` as zero."""
    if value is None:
        return "N/A"
    return f"{value:{fmt}}{suffix}"


def _validate_weighted_inputs(
    values: Union[Sequence[float], np.ndarray],
    weights: Union[Sequence[float], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Validate 1D finite values and finite non-negative weights of identical length."""
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    if v.ndim != 1 or w.ndim != 1:
        raise ValueError(f"values and weights must be 1D sequences, got shapes {v.shape} and {w.shape}.")
    if v.size != w.size:
        raise ValueError(f"values and weights must have identical length, got {v.size} and {w.size}.")
    if v.size > 0:
        if not np.all(np.isfinite(v)):
            raise ValueError("values must contain only finite numbers (NaN/Inf rejected).")
        if not np.all(np.isfinite(w)):
            raise ValueError("weights must contain only finite numbers (NaN/Inf rejected).")
        if np.any(w < 0.0):
            raise ValueError("weights must be non-negative.")
    return v, w


def weighted_mean(
    values: Union[Sequence[float], np.ndarray],
    weights: Union[Sequence[float], np.ndarray],
) -> Optional[float]:
    """Compute traffic-weighted arithmetic mean; returns None on empty or zero-weight input."""
    v, w = _validate_weighted_inputs(values, weights)
    if v.size == 0:
        return None
    total_w = float(w.sum())
    if total_w <= 0.0:
        return None
    return float(np.average(v, weights=w))


def weighted_percentile(
    values: Union[Sequence[float], np.ndarray],
    weights: Union[Sequence[float], np.ndarray],
    q: float,
) -> Optional[float]:
    """Compute traffic-weighted lower-cumulative percentile (q in [0, 100]) over flow samples.

    Population: delivered flow-level latency samples in milliseconds, weighted by delivered
    traffic volume (Mbps or Mbit). Returns ``None`` when no positive-weight samples exist
    rather than silently reporting ``0.0``. Rejects NaN, Inf, negative weights, and
    mismatched shapes explicitly.
    """
    q_val = _validate_finite("q", q)
    if q_val < 0.0 or q_val > 100.0:
        raise ValueError(f"Percentile q must be in [0, 100], got {q!r}")

    v, w = _validate_weighted_inputs(values, weights)
    if v.size == 0:
        return None
    mask = w > 0.0
    if not np.any(mask):
        return None
    v = v[mask]
    w = w[mask]
    order = np.argsort(v, kind="mergesort")
    v_sorted, w_sorted = v[order], w[order]
    cum = np.cumsum(w_sorted) / float(w_sorted.sum())
    idx = int(np.searchsorted(cum, q_val / 100.0, side="left"))
    return float(v_sorted[min(idx, len(v_sorted) - 1)])


def traffic_weighted_loss_rate(
    offered_volume: float,
    dropped_volume: float,
) -> Optional[float]:
    """Compute traffic-weighted loss fraction ``dropped / offered``; None if ``offered <= 0``."""
    off = _validate_finite("offered_volume", offered_volume)
    drop = _validate_finite("dropped_volume", dropped_volume)
    if off <= 0.0:
        return None
    return float(min(1.0, max(0.0, drop / off)))


@dataclass
class EpisodeMetricsAccumulator:
    """Cohesive accumulator for consistent episode-level energy, latency, traffic, and carbon metrics."""

    step_duration_s: float
    carbon_intensity_kg_per_kwh: float = DEFAULT_CARBON_INTENSITY_KG_PER_KWH
    steps: int = 0
    total_duration_s: float = 0.0
    steady_state_energy_j: float = 0.0
    transition_energy_j: float = 0.0
    offered_traffic_mbit: float = 0.0
    delivered_traffic_mbit: float = 0.0
    dropped_traffic_mbit: float = 0.0
    sla_violations: int = 0
    congested_links_total: int = 0
    total_reward: float = 0.0
    _delay_chunks: List[np.ndarray] = field(default_factory=list)
    _weight_chunks: List[np.ndarray] = field(default_factory=list)
    _powers_w: List[float] = field(default_factory=list)
    _step_avg_delays_ms: List[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.step_duration_s = validate_duration_s(self.step_duration_s)

    def record_step(
        self,
        *,
        power_w: float,
        transition_energy_j: float,
        offered_mbps: float,
        delivered_mbps: float,
        dropped_mbps: float,
        flow_delays_ms: np.ndarray,
        flow_weights_mbps: np.ndarray,
        step_avg_delay_ms: Optional[float],
        sla_violation: bool,
        congested_links: int = 0,
        reward: float = 0.0,
        duration_s: Optional[float] = None,
    ) -> None:
        """Record one simulation control interval using consistent duration and traffic weighting."""
        dt = self.step_duration_s if duration_s is None else validate_duration_s(duration_s)
        off_val = _validate_finite("offered_mbps", offered_mbps)
        deliv_val = _validate_finite("delivered_mbps", delivered_mbps)
        drop_val = _validate_finite("dropped_mbps", dropped_mbps)
        if off_val < 0.0 or deliv_val < 0.0 or drop_val < 0.0:
            raise ValueError(
                f"Traffic rates must be non-negative, got offered={off_val}, delivered={deliv_val}, dropped={drop_val}."
            )
        d_arr, w_arr = _validate_weighted_inputs(flow_delays_ms, flow_weights_mbps)

        self.steps += 1
        self.total_duration_s += dt
        self.steady_state_energy_j += watts_to_joules(power_w, dt)
        self.transition_energy_j += _validate_finite("transition_energy_j", transition_energy_j)
        self.offered_traffic_mbit += off_val * dt
        self.delivered_traffic_mbit += deliv_val * dt
        self.dropped_traffic_mbit += drop_val * dt
        if sla_violation:
            self.sla_violations += 1
        self.congested_links_total += int(congested_links)
        self.total_reward += _validate_finite("reward", reward)
        self._powers_w.append(_validate_finite("power_w", power_w))
        if step_avg_delay_ms is not None:
            self._step_avg_delays_ms.append(_validate_finite("step_avg_delay_ms", step_avg_delay_ms))

        if d_arr.size > 0:
            # Weight flow latencies by delivered traffic volume (Mbit = Mbps * dt)
            self._delay_chunks.append(d_arr)
            self._weight_chunks.append(w_arr * dt)

    def summarize(self, baseline_energy_kwh: Optional[float] = None) -> Dict[str, Any]:
        """Compute unified episode summary metrics."""
        energy = energy_breakdown_kwh(self.steady_state_energy_j, self.transition_energy_j)
        total_kwh = energy["total_energy_kwh"]
        mean_power_w = (
            (self.steady_state_energy_j / self.total_duration_s)
            if self.total_duration_s > 0.0
            else None
        )
        effective_power_w = (
            ((self.steady_state_energy_j + self.transition_energy_j) / self.total_duration_s)
            if self.total_duration_s > 0.0
            else None
        )

        pooled_delays = np.concatenate(self._delay_chunks) if self._delay_chunks else np.zeros(0, dtype=float)
        pooled_weights = np.concatenate(self._weight_chunks) if self._weight_chunks else np.zeros(0, dtype=float)

        w_mean_delay = weighted_mean(pooled_delays, pooled_weights)
        p95_delay = weighted_percentile(pooled_delays, pooled_weights, 95.0)
        p99_delay = weighted_percentile(pooled_delays, pooled_weights, 99.0)
        max_step_delay = max(self._step_avg_delays_ms) if self._step_avg_delays_ms else None

        loss_rate = traffic_weighted_loss_rate(self.offered_traffic_mbit, self.dropped_traffic_mbit)
        loss_pct = (loss_rate * 100.0) if loss_rate is not None else None
        sla_rate = (self.sla_violations / self.steps) if self.steps > 0 else None

        carbon_kg = carbon_emissions_kg(total_kwh, self.carbon_intensity_kg_per_kwh)
        savings_pct = (
            energy_savings_percent(baseline_energy_kwh, total_kwh)
            if baseline_energy_kwh is not None
            else None
        )
        c_savings_kg = (
            carbon_savings_kg(baseline_energy_kwh, total_kwh, self.carbon_intensity_kg_per_kwh)
            if baseline_energy_kwh is not None
            else None
        )

        return {
            "steps": self.steps,
            "step_duration_s": self.step_duration_s,
            "total_duration_s": self.total_duration_s,
            "mean_power_w": round(mean_power_w, 2) if mean_power_w is not None else None,
            "effective_mean_power_w": round(effective_power_w, 2) if effective_power_w is not None else None,
            "steady_state_energy_kwh": energy["steady_state_energy_kwh"],
            "transition_energy_kwh": energy["transition_energy_kwh"],
            "total_energy_kwh": total_kwh,
            "offered_traffic_mbit": self.offered_traffic_mbit,
            "delivered_traffic_mbit": self.delivered_traffic_mbit,
            "dropped_traffic_mbit": self.dropped_traffic_mbit,
            "packet_loss_rate": loss_rate,
            "packet_loss_percent": round(loss_pct, 4) if loss_pct is not None else None,
            "weighted_mean_delay_ms": round(w_mean_delay, 3) if w_mean_delay is not None else None,
            "max_delay_ms": round(max_step_delay, 3) if max_step_delay is not None else None,
            "p95_delay_ms": round(p95_delay, 3) if p95_delay is not None else None,
            "p99_delay_ms": round(p99_delay, 3) if p99_delay is not None else None,
            "sla_violations": self.sla_violations,
            "sla_violation_rate": sla_rate,
            "total_congested_events": self.congested_links_total,
            "carbon_intensity_kg_per_kwh": self.carbon_intensity_kg_per_kwh,
            "carbon_emitted_kg": carbon_kg,
            "energy_savings_percent": round(savings_pct, 2) if savings_pct is not None else None,
            "carbon_savings_kg": c_savings_kg,
            "cumulative_reward": round(self.total_reward, 2),
        }
