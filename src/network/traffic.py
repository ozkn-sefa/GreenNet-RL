"""
Dynamic Traffic Matrix & Flow Generator for Data Center Networks.

Supports both:
  - Legacy synthetic profiles (``diurnal``, ``datacenter_pareto``, ``flash_crowd``)
    preserving CC-02 host-quota accounting and REV-06 k=4/k=6 calibrations.
  - Empirical & hybrid datacenter profiles (``dctcp_web_search``, ``vl2_data_mining``,
    ``fb_hadoop``, ``hybrid_dc``) driven by published heavy-tailed CDFs (DCTCP, VL2,
    FB_Hadoop), Alibaba-style chronological cluster load/burst splits, multi-step
    persistent elephant flows, and Fat-Tree rack/pod/cross-pod locality (plus NSFNET).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Set, Tuple, TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    from src.data.dc_traffic_loader import EmpiricalFlowCDF, TemporalTraceSplit


LEGACY_WORKLOAD_PROFILES: Tuple[str, ...] = (
    "diurnal",
    "datacenter_pareto",
    "flash_crowd",
)

EMPIRICAL_WORKLOAD_PROFILES: Tuple[str, ...] = (
    "dctcp_web_search",
    "vl2_data_mining",
    "fb_hadoop",
    "hybrid_dc",
)

ALL_WORKLOAD_PROFILES: Tuple[str, ...] = LEGACY_WORKLOAD_PROFILES + EMPIRICAL_WORKLOAD_PROFILES


@dataclass(frozen=True)
class LocalityConfig:
    """Traffic locality tier probabilities for hierarchical datacenter topologies."""

    intra_rack_prob: float = 0.20
    intra_pod_prob: float = 0.25
    inter_pod_prob: float = 0.55

    def __post_init__(self) -> None:
        probs = (float(self.intra_rack_prob), float(self.intra_pod_prob), float(self.inter_pod_prob))
        if any((not math.isfinite(p)) or p < 0.0 for p in probs):
            raise ValueError(f"Locality probabilities must be finite and non-negative, got {probs}.")
        total = sum(probs)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Locality probabilities must sum to 1.0, got {total:.6f} ({probs}).")


PROFILE_DEFAULT_LOCALITY: Dict[str, LocalityConfig] = {
    "dctcp_web_search": LocalityConfig(intra_rack_prob=0.25, intra_pod_prob=0.30, inter_pod_prob=0.45),
    "vl2_data_mining": LocalityConfig(intra_rack_prob=0.15, intra_pod_prob=0.25, inter_pod_prob=0.60),
    "fb_hadoop": LocalityConfig(intra_rack_prob=0.15, intra_pod_prob=0.20, inter_pod_prob=0.65),
    "hybrid_dc": LocalityConfig(intra_rack_prob=0.20, intra_pod_prob=0.25, inter_pod_prob=0.55),
}


@dataclass
class FlowDemand:
    flow_id: str
    src: str
    dst: str
    demand_mbps: float
    duration_steps: int
    is_burst: bool = False
    flow_size_bytes: Optional[int] = None
    locality_tier: Optional[str] = None


def _parse_fattree_host(host: str) -> Optional[Tuple[str, str, str]]:
    """Parses Fat-Tree host names of the form ``h_{pod}_{edge}_{idx}`` -> ``(pod, edge, idx)``."""
    parts = host.split("_")
    if len(parts) == 4 and parts[0] == "h":
        return parts[1], parts[2], parts[3]
    return None


class TrafficGenerator:
    """
    Generates dynamic traffic patterns across hosts in the data center.
    Supports baseline loads, inter-pod vs intra-pod probability, diurnal waves,
    injected bursts, empirical flow-size CDFs, multi-step persistent elephant flows,
    rack/pod/cross-pod locality, and leakage-free chronological cluster trace splits.
    """

    def __init__(
        self,
        hosts: List[str],
        base_demand_mbps: float = 80.0,
        inter_pod_ratio: float = 0.65,
        seed: int = 42,
        empirical_cdf: Optional["EmpiricalFlowCDF"] = None,
        temporal_split: Optional["TemporalTraceSplit"] = None,
        locality_config: Optional[LocalityConfig] = None,
        split: Optional[str] = None,
        enforce_split_seed: bool = False,
        empirical_data_root: Optional[str] = None,
        allow_cdf_fallback: bool = True,
        temporal_start_step: int = 0,
        temporal_loop: bool = True,
    ):
        self.hosts = list(hosts)
        self.base_demand_mbps = base_demand_mbps
        self.inter_pod_ratio = inter_pod_ratio
        self.seed = int(seed)

        resolved_split: Optional[str] = None
        if split is not None or temporal_split is not None or enforce_split_seed:
            from src.data.dc_traffic_loader import (
                SplitLeakageError,
                validate_seed_for_split,
                validate_split_name,
            )

            if split is not None:
                resolved_split = validate_split_name(split)
            if temporal_split is not None:
                if resolved_split is not None and temporal_split.split_name != resolved_split:
                    raise SplitLeakageError(
                        f"Split mismatch: generator split='{resolved_split}' != "
                        f"temporal_split.split_name='{temporal_split.split_name}'."
                    )
                resolved_split = temporal_split.split_name
            if enforce_split_seed:
                if resolved_split is None:
                    raise SplitLeakageError("enforce_split_seed=True requires split or temporal_split.")
                validate_seed_for_split(self.seed, resolved_split)

        self.split: Optional[str] = resolved_split
        self.enforce_split_seed = bool(enforce_split_seed)
        self.np_random = np.random.RandomState(self.seed)
        self.current_step = 0
        self.burst_mode = False
        self.burst_multiplier = 3.5
        self.traffic_intensity = 1.0  # Dynamic traffic load factor (0.2x to 3.0x)
        self.workload_profile = "diurnal"
        self._active_persistent_flows: List[FlowDemand] = []
        self._last_multiplier: float = 1.0

        # Empirical & hybrid datacenter traffic configuration
        self.empirical_data_root = empirical_data_root
        self.allow_cdf_fallback = bool(allow_cdf_fallback)
        self._explicit_empirical_cdf: Optional["EmpiricalFlowCDF"] = empirical_cdf
        self.empirical_cdf: Optional["EmpiricalFlowCDF"] = empirical_cdf
        self.temporal_split: Optional["TemporalTraceSplit"] = temporal_split
        self.temporal_start_step = max(0, int(temporal_start_step))
        self.temporal_loop = bool(temporal_loop)
        self._explicit_locality_config: Optional[LocalityConfig] = locality_config
        self.locality_config: Optional[LocalityConfig] = locality_config

        # Precompute topology locality buckets (Fat-Tree k=4/k=6 and flat/WAN)
        self._host_meta: Dict[str, Optional[Tuple[str, str, str]]] = {
            h: _parse_fattree_host(h) for h in self.hosts
        }
        self._is_fattree_hosts: bool = bool(self.hosts) and all(
            meta is not None for meta in self._host_meta.values()
        )
        self._rack_peers: Dict[str, List[str]] = {}
        self._pod_peers: Dict[str, List[str]] = {}
        self._inter_pod_peers: Dict[str, List[str]] = {}
        self._build_locality_index()

        self._host_probs: Optional[np.ndarray] = None
        self._refresh_host_weights()

    def _build_locality_index(self) -> None:
        """Precomputes intra-rack, intra-pod (cross-rack), and inter-pod peer lists per host."""
        self._rack_peers.clear()
        self._pod_peers.clear()
        self._inter_pod_peers.clear()
        if not self._is_fattree_hosts:
            return
        for h in self.hosts:
            pod_h, edge_h, _ = self._host_meta[h]  # type: ignore[misc]
            self._rack_peers[h] = [
                other for other in self.hosts
                if other != h and self._host_meta[other][0] == pod_h and self._host_meta[other][1] == edge_h  # type: ignore[index]
            ]
            self._pod_peers[h] = [
                other for other in self.hosts
                if other != h and self._host_meta[other][0] == pod_h and self._host_meta[other][1] != edge_h  # type: ignore[index]
            ]
            self._inter_pod_peers[h] = [
                other for other in self.hosts
                if other != h and self._host_meta[other][0] != pod_h  # type: ignore[index]
            ]

    def _refresh_host_weights(self) -> None:
        """Builds normalized host sampling probabilities from the active temporal split if available."""
        if self.temporal_split is not None and self.temporal_split.entity_weights and self.hosts:
            w_map = self.temporal_split.map_entity_weights_to_hosts(self.hosts)
            arr = np.asarray([w_map[h] for h in self.hosts], dtype=np.float64)
            total = float(np.sum(arr))
            if total > 0.0 and np.all(np.isfinite(arr)):
                self._host_probs = arr / total
                return
        self._host_probs = None

    def _is_empirical_profile(self) -> bool:
        return self.workload_profile in EMPIRICAL_WORKLOAD_PROFILES

    def _resolve_active_cdf(self) -> "EmpiricalFlowCDF":
        """Returns the active empirical CDF for the current empirical/hybrid profile."""
        from src.data.dc_traffic_loader import resolve_empirical_cdf

        if self.workload_profile == "hybrid_dc":
            if self._explicit_empirical_cdf is not None:
                return self._explicit_empirical_cdf
            return resolve_empirical_cdf(
                "dctcp_web_search",
                root_dir=self.empirical_data_root,
                allow_fallback=self.allow_cdf_fallback,
            )
        if self.empirical_cdf is not None and self.workload_profile in (
            "dctcp_web_search",
            "vl2_data_mining",
            "fb_hadoop",
        ):
            return self.empirical_cdf
        return resolve_empirical_cdf(
            self.workload_profile,
            root_dir=self.empirical_data_root,
            allow_fallback=self.allow_cdf_fallback,
        )

    def _active_locality_config(self) -> LocalityConfig:
        if self._explicit_locality_config is not None:
            return self._explicit_locality_config
        return PROFILE_DEFAULT_LOCALITY.get(
            self.workload_profile,
            LocalityConfig(intra_rack_prob=0.20, intra_pod_prob=0.25, inter_pod_prob=0.55),
        )

    def set_workload_profile(self, profile: str):
        """Sets active traffic profile (legacy synthetic or empirical/hybrid datacenter)."""
        if profile in ALL_WORKLOAD_PROFILES:
            if profile != self.workload_profile:
                self._active_persistent_flows = []
            self.workload_profile = profile
            if profile in ("dctcp_web_search", "vl2_data_mining", "fb_hadoop"):
                from src.data.dc_traffic_loader import resolve_empirical_cdf

                self.empirical_cdf = resolve_empirical_cdf(
                    profile,
                    root_dir=self.empirical_data_root,
                    allow_fallback=self.allow_cdf_fallback,
                )
            elif profile == "hybrid_dc":
                self.empirical_cdf = self._resolve_active_cdf()

    def set_burst_mode(self, enabled: bool):
        if self.burst_mode != bool(enabled):
            self._active_persistent_flows = []
        self.burst_mode = bool(enabled)

    def set_intensity(self, intensity: float):
        """Sets traffic intensity multiplier (e.g. 0.35 for light, 0.85 for normal, 2.2 for peak)."""
        new_val = max(0.1, min(5.0, float(intensity)))
        if abs(new_val - self.traffic_intensity) > 0.12:
            self._active_persistent_flows = []
        self.traffic_intensity = new_val

    def _get_temporal_step_signal(self, step: int) -> Tuple[float, bool]:
        """Reads ``(load_factor, is_burst)`` strictly from ``self.temporal_split``."""
        assert self.temporal_split is not None
        local_idx = self.temporal_start_step + max(0, int(step) - 1)
        return self.temporal_split.get_step(local_idx, loop=self.temporal_loop)

    def get_diurnal_factor(self, step: int) -> float:
        """
        Returns the temporal load multiplier for ``step``.
        When a ``temporal_split`` is attached and an empirical/hybrid profile is active,
        reads strictly from the non-overlapping trace split; otherwise preserves the
        legacy diurnal/Pareto/flash_crowd curves.
        """
        if self.temporal_split is not None and self._is_empirical_profile():
            load_factor, _ = self._get_temporal_step_signal(step)
            return float(load_factor)

        if self.workload_profile == "flash_crowd":
            return 2.5
        elif self.workload_profile == "datacenter_pareto":
            period = 120
            cycle = (step % period) / period
            factor = 0.60 + 0.50 * np.sin(2 * np.pi * cycle - (np.pi / 2))
            return float(np.clip(factor, 0.25, 1.4))
        else:
            period = 120
            cycle = (step % period) / period
            factor = 0.75 + 0.45 * np.sin(2 * np.pi * cycle - (np.pi / 2))
            return float(np.clip(factor, 0.3, 1.3))

    def _sample_empirical_flow_spec(self, cdf: "EmpiricalFlowCDF") -> Tuple[int, float, int]:
        """Samples ``(flow_size_bytes, raw_mbps, duration_steps)`` from an empirical CDF."""
        size_bytes = float(cdf.sample_bytes(self.np_random, size=1)[0])
        size_bytes = max(1.0, size_bytes)
        max_b = max(10_000.0, cdf.max_bytes)

        log_pos = math.log10(size_bytes + 10.0) / math.log10(max_b + 10.0)
        log_pos = float(np.clip(log_pos, 0.0, 1.0))

        if size_bytes >= 2_000_000.0 or log_pos >= 0.78:
            raw_mbps = float(self.np_random.uniform(240.0, 760.0)) * (0.75 + 0.35 * log_pos)
            duration_steps = int(self.np_random.randint(4, 11))
            if size_bytes >= 50_000_000.0:
                duration_steps = int(self.np_random.randint(7, 13))
        elif size_bytes >= 100_000.0 or log_pos >= 0.50:
            raw_mbps = float(self.np_random.uniform(60.0, 220.0)) * (0.75 + 0.35 * log_pos)
            duration_steps = int(self.np_random.randint(2, 5))
        else:
            raw_mbps = float(self.np_random.uniform(10.0, 60.0))
            duration_steps = 1

        return int(round(size_bytes)), float(raw_mbps), duration_steps

    def _sample_host_pair_with_locality(
        self,
        selected_pairs: Set[Tuple[str, str]],
        src_counts: Dict[str, int],
        dst_counts: Dict[str, int],
        max_flows_per_host: int,
    ) -> Optional[Tuple[str, str, str]]:
        """Samples ``(src, dst, locality_tier)`` respecting Fat-Tree rack/pod/cross-pod locality."""
        if len(self.hosts) < 2:
            return None

        if self._host_probs is not None:
            src = str(self.np_random.choice(self.hosts, p=self._host_probs))
        else:
            src = str(self.hosts[int(self.np_random.randint(0, len(self.hosts)))])

        if src_counts.get(src, 0) >= max_flows_per_host:
            return None

        if not self._is_fattree_hosts:
            candidates = [
                h for h in self.hosts
                if h != src
                and (src, h) not in selected_pairs
                and dst_counts.get(h, 0) < max_flows_per_host
            ]
            if not candidates:
                return None
            dst = str(candidates[int(self.np_random.randint(0, len(candidates)))])
            return src, dst, "wan_or_flat"

        loc = self._active_locality_config()
        u = float(self.np_random.rand())
        if u < loc.intra_rack_prob:
            tier_order = ("intra_rack", "intra_pod", "inter_pod")
        elif u < loc.intra_rack_prob + loc.intra_pod_prob:
            tier_order = ("intra_pod", "inter_pod", "intra_rack")
        else:
            tier_order = ("inter_pod", "intra_pod", "intra_rack")

        tier_map = {
            "intra_rack": self._rack_peers.get(src, []),
            "intra_pod": self._pod_peers.get(src, []),
            "inter_pod": self._inter_pod_peers.get(src, []),
        }

        for tier in tier_order:
            pool = [
                h for h in tier_map[tier]
                if (src, h) not in selected_pairs and dst_counts.get(h, 0) < max_flows_per_host
            ]
            if pool:
                dst = str(pool[int(self.np_random.randint(0, len(pool)))])
                return src, dst, tier

        return None

    def generate_step_demands(self, active_flow_count: int = 12) -> List[FlowDemand]:
        """
        Samples a set of communication demands between hosts for the current step.
        Scales proportionally with diurnal/trace load factor and interactive traffic intensity.
        """
        self.current_step += 1
        host_count = len(self.hosts)
        empirical_mode = self._is_empirical_profile()

        trace_burst = False
        if self.temporal_split is not None and empirical_mode:
            diurnal_factor, trace_burst = self._get_temporal_step_signal(self.current_step)
        else:
            diurnal_factor = self.get_diurnal_factor(self.current_step)

        if empirical_mode:
            is_burst = self.burst_mode or trace_burst
        elif host_count > 16:
            stochastic_burst = (self.workload_profile == "flash_crowd")
            is_burst = self.burst_mode or stochastic_burst
        else:
            stochastic_burst = (self.np_random.rand() < 0.05) or (self.workload_profile == "flash_crowd")
            is_burst = self.burst_mode or stochastic_burst

        if host_count > 16 and not empirical_mode:
            natural_wave = 1.0 + 0.10 * float(np.sin(self.current_step * 0.45))
            if self.burst_mode:
                burst_osc = 0.5 * (1.0 + float(np.sin(self.current_step * 0.85)))
                base_burst_mbps = 750.0 + float(self.traffic_intensity) * 950.0
                target_total_mbps = min(3550.0, base_burst_mbps + burst_osc * 1450.0)
            else:
                inten = float(self.traffic_intensity)
                if inten <= 0.26:
                    base_mbps = 48.0 * (inten / 0.22)
                elif inten <= 0.42:
                    base_mbps = 115.0 * (inten / 0.35)
                elif inten <= 0.68:
                    base_mbps = 235.0 * (inten / 0.55)
                elif inten <= 0.98:
                    base_mbps = 490.0 * (inten / 0.85)
                elif inten <= 1.28:
                    base_mbps = 880.0 * (inten / 1.15)
                elif inten <= 1.65:
                    base_mbps = 1480.0 * (inten / 1.45)
                elif inten <= 2.05:
                    base_mbps = 2250.0 * (inten / 1.85)
                else:
                    base_mbps = min(3550.0, 3200.0 * (inten / 2.40))
                target_total_mbps = base_mbps * natural_wave

            base_flows = max(12, int(round(host_count * 0.40)))
            eff_inten = 1.85 if self.burst_mode else float(self.traffic_intensity)
            target_flow_count = int(np.clip(round(base_flows * (eff_inten ** 0.70)), 10, 42))
            multiplier = target_total_mbps / max(1.0, target_flow_count * self.base_demand_mbps)
        elif empirical_mode:
            multiplier = diurnal_factor * self.traffic_intensity
            if self.burst_mode:
                multiplier *= 1.85
            elif trace_burst:
                multiplier *= 1.35
            base_flows = max(10, int(round(host_count * 0.45)))
            eff_scale = float(np.clip(diurnal_factor * self.traffic_intensity, 0.25, 3.0))
            target_flow_count = int(np.clip(round(base_flows * (eff_scale ** 0.65)), 8, min(48, host_count * 2)))
            if is_burst:
                target_flow_count = min(max(target_flow_count, int(round(target_flow_count * 1.25))), host_count * 2)
        else:
            # Preserved REV-06 k=4 synthetic calibration
            multiplier = diurnal_factor * self.traffic_intensity
            if is_burst:
                multiplier *= self.burst_multiplier
            target_flow_count = max(6, int(round(active_flow_count * (self.traffic_intensity ** 0.85))))
            if is_burst:
                target_flow_count = int(round(target_flow_count * 1.6))

        demands: List[FlowDemand] = []
        selected_pairs: Set[Tuple[str, str]] = set()
        src_counts: Dict[str, int] = {}
        dst_counts: Dict[str, int] = {}
        max_flows_per_host = max(2, int(np.ceil(target_flow_count / max(1, host_count / 2))))

        enable_persistence = (host_count > 16) or empirical_mode
        if enable_persistence and self._active_persistent_flows:
            scale_ratio = float(np.clip(multiplier / max(0.05, self._last_multiplier), 0.35, 2.5))
            max_carry = int(round(target_flow_count * (0.65 if empirical_mode else 0.55)))
            for pf in self._active_persistent_flows:
                if len(demands) >= max_carry:
                    break
                if pf.duration_steps > 1 and (pf.src, pf.dst) not in selected_pairs:
                    new_mbps = float(np.clip(pf.demand_mbps * scale_ratio, 5.0, 950.0))
                    carried = FlowDemand(
                        flow_id=pf.flow_id,
                        src=pf.src,
                        dst=pf.dst,
                        demand_mbps=round(new_mbps, 1),
                        duration_steps=pf.duration_steps - 1,
                        is_burst=is_burst,
                        flow_size_bytes=pf.flow_size_bytes,
                        locality_tier=pf.locality_tier,
                    )
                    demands.append(carried)
                    selected_pairs.add((pf.src, pf.dst))
                    src_counts[pf.src] = src_counts.get(pf.src, 0) + 1
                    dst_counts[pf.dst] = dst_counts.get(pf.dst, 0) + 1

        active_cdf = self._resolve_active_cdf() if empirical_mode else None

        attempts = 0
        max_attempts = max(250, target_flow_count * 15)
        while len(demands) < target_flow_count and attempts < max_attempts:
            attempts += 1
            if empirical_mode:
                sampled = self._sample_host_pair_with_locality(
                    selected_pairs=selected_pairs,
                    src_counts=src_counts,
                    dst_counts=dst_counts,
                    max_flows_per_host=max_flows_per_host,
                )
                if sampled is None:
                    continue
                src, dst, locality_tier = sampled
                src_counts[src] = src_counts.get(src, 0) + 1
                dst_counts[dst] = dst_counts.get(dst, 0) + 1
                selected_pairs.add((src, dst))

                assert active_cdf is not None
                size_bytes, raw_mbps, duration_steps = self._sample_empirical_flow_spec(active_cdf)
                final_mbps = float(np.clip(raw_mbps * multiplier, 5.0, 950.0))
                demands.append(
                    FlowDemand(
                        flow_id=f"flow_{self.current_step}_{len(demands)}",
                        src=src,
                        dst=dst,
                        demand_mbps=round(final_mbps, 1),
                        duration_steps=duration_steps,
                        is_burst=is_burst,
                        flow_size_bytes=size_bytes,
                        locality_tier=locality_tier,
                    )
                )
                continue

            # Legacy synthetic path (CC-02 host quota check BEFORE consuming quota)
            src, dst = self.np_random.choice(self.hosts, size=2, replace=False)
            if (src, dst) in selected_pairs:
                continue
            if src_counts.get(src, 0) >= max_flows_per_host or dst_counts.get(dst, 0) >= max_flows_per_host:
                continue

            src_pod = src.split("_")[1] if len(src.split("_")) > 1 else src
            dst_pod = dst.split("_")[1] if len(dst.split("_")) > 1 else dst
            is_inter_pod = (src_pod != dst_pod)

            # Modulate probability based on inter_pod_ratio BEFORE consuming host/pair quotas (CC-02)
            if is_inter_pod and self.np_random.rand() > self.inter_pod_ratio:
                continue

            src_counts[src] = src_counts.get(src, 0) + 1
            dst_counts[dst] = dst_counts.get(dst, 0) + 1
            selected_pairs.add((src, dst))

            if self.workload_profile == "datacenter_pareto":
                if self.np_random.rand() < 0.80:
                    raw_mbps = float(self.np_random.uniform(15.0, 75.0))
                else:
                    raw_mbps = float(self.np_random.uniform(400.0, 850.0))
            else:
                raw_mbps = float(self.np_random.lognormal(mean=np.log(self.base_demand_mbps), sigma=0.5))

            final_mbps = float(np.clip(raw_mbps * multiplier, 5.0, 950.0))

            flow = FlowDemand(
                flow_id=f"flow_{self.current_step}_{len(demands)}",
                src=src,
                dst=dst,
                demand_mbps=round(final_mbps, 1),
                duration_steps=int(self.np_random.randint(1, 4)),
                is_burst=is_burst,
            )
            demands.append(flow)

        if enable_persistence:
            self._active_persistent_flows = list(demands)
            self._last_multiplier = float(multiplier)
        return demands
