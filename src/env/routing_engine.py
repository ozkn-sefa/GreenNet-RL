"""Pure flow-level ECMP routing, queueing delay, and QoS evaluation engine (CC-01).

Extracted from ``GreenNetworkEnv`` to isolate deterministic graph routing from
Gymnasium step orchestration while preserving identical numerical behavior.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, FrozenSet, List, Sequence, Tuple
import numpy as np

from src.metrics import weighted_percentile
from src.network.traffic import FlowDemand


def queue_delay_ms(util: float) -> float:
    """Bounded queueing delay for finite switch buffers (capped at 15 ms)."""
    if util < 0.80:
        q = (util / (1.0 - util + 1e-3)) * 0.2
    else:
        q = 1.0 + (util - 0.80) * 8.0
    return min(15.0, max(0.0, q))


class FlowRoutingEngine:
    """Stateless ECMP demand router and flow-weighted QoS calculator."""

    def __init__(
        self,
        *,
        links: Sequence[Tuple[str, str]],
        edge_lookup: Dict[Tuple[str, str], Tuple[str, str]],
        prop_delay_ms: Dict[Tuple[str, str], float],
        link_capacity_mbps: float,
        congestion_threshold: float,
        paths_resolver: Callable[[int, FrozenSet[Tuple[str, str]]], Dict[Tuple[str, str], List[List[str]]]],
        full_duplex: bool = False,
        ecmp_mode: str = "single_hash",
    ) -> None:
        self.links = list(links)
        self.edge_lookup = edge_lookup
        self.prop_delay_ms = prop_delay_ms
        self.link_capacity_mbps = float(link_capacity_mbps)
        self.congestion_threshold = float(congestion_threshold)
        self._paths_resolver = paths_resolver
        self.full_duplex = bool(full_duplex)
        mode = str(ecmp_mode).lower().strip()
        if mode not in ("single_hash", "equal_split"):
            raise ValueError(f"Unsupported ecmp_mode={ecmp_mode!r}; expected 'single_hash' or 'equal_split'.")
        self.ecmp_mode = mode

    def route_demands(
        self,
        demands: Sequence[FlowDemand],
        action: int,
        failed: FrozenSet[Tuple[str, str]],
        scale: float = 1.0,
    ) -> Dict[str, Any]:
        """Route demands over the active subgraph without mutating environment state."""
        paths = self._paths_resolver(action, failed)
        dir_loads: Dict[Tuple[str, str], float] = {}
        routed_parts: List[Tuple[FlowDemand, List[Tuple[str, str]], float]] = []
        dropped_unroutable = 0.0
        total_demand = 0.0

        for d in demands:
            mbps = d.demand_mbps * scale
            total_demand += mbps
            candidates = paths.get((d.src, d.dst), [])
            if not candidates:
                dropped_unroutable += mbps
                continue
            if self.ecmp_mode == "equal_split" and len(candidates) > 1:
                share = mbps / float(len(candidates))
                selected = [(p, share) for p in candidates]
            else:
                # Deterministic ECMP hash (stable across processes, unlike hash(str))
                h = sum(ord(c) * (i + 1) for i, c in enumerate(d.flow_id))
                selected = [(candidates[h % len(candidates)], mbps)]

            for path, p_mbps in selected:
                if self.full_duplex:
                    edges = [(path[i], path[i + 1]) for i in range(len(path) - 1)]
                else:
                    edges = [self.edge_lookup[(path[i], path[i + 1])] for i in range(len(path) - 1)]
                for e in edges:
                    dir_loads[e] = dir_loads.get(e, 0.0) + p_mbps
                routed_parts.append((d, edges, p_mbps))

        cap = self.link_capacity_mbps
        if self.full_duplex:
            dir_utils = {e: ld / cap for e, ld in dir_loads.items()}
            dir_fwd = {e: (min(1.0, cap / ld) if ld > 0 else 1.0) for e, ld in dir_loads.items()}
            dir_hop_delay = {
                e: self.prop_delay_ms[self.edge_lookup[e]] + queue_delay_ms(dir_utils[e])
                for e in dir_loads
            }
            loads: Dict[Tuple[str, str], float] = {l: 0.0 for l in self.links}
            for (u, v), ld in dir_loads.items():
                canon = self.edge_lookup[(u, v)]
                if ld > loads[canon]:
                    loads[canon] = ld
            utils = {l: loads[l] / cap for l in self.links}
            fwd = dir_fwd
            hop_delay = dir_hop_delay
        else:
            loads = {l: dir_loads.get(l, 0.0) for l in self.links}
            utils = {l: loads[l] / cap for l in self.links}
            fwd = {l: (min(1.0, cap / loads[l]) if loads[l] > 0 else 1.0) for l in self.links}
            hop_delay = {l: self.prop_delay_ms[l] + queue_delay_ms(utils[l]) for l in self.links}

        delays: List[float] = []
        weights: List[float] = []
        flow_nodes: List[FrozenSet[str]] = []
        lost = dropped_unroutable
        for _d, edges, mbps in routed_parts:
            frac = 1.0
            delay = 0.0
            nodes_on_path: set[str] = set()
            for e in edges:
                frac = min(frac, fwd[e])
                delay += hop_delay[e]
                nodes_on_path.add(e[0])
                nodes_on_path.add(e[1])
            lost += mbps * (1.0 - frac)
            delays.append(delay)
            weights.append(mbps * frac)
            flow_nodes.append(frozenset(nodes_on_path))

        delays_a = np.array(delays, dtype=float)
        weights_a = np.array(weights, dtype=float)
        if weights_a.sum() > 0:
            avg_delay = float(np.average(delays_a, weights=weights_a))
        elif delays_a.size:
            avg_delay = float(delays_a.mean())
        else:
            avg_delay = 0.0

        max_util = max(utils.values()) if utils else 0.0
        bottleneck = max(utils, key=utils.get) if utils else None
        return {
            "loads": loads,
            "utils": utils,
            "avg_delay_ms": avg_delay,
            "p95_delay_ms": weighted_percentile(delays_a, weights_a, 95),
            "p99_delay_ms": weighted_percentile(delays_a, weights_a, 99),
            "delay_samples": delays_a,
            "delay_weights": weights_a,
            "flow_nodes": flow_nodes,
            "loss_rate": float(min(1.0, lost / total_demand)) if total_demand > 0 else 0.0,
            "lost_mbps": float(lost),
            "delivered_mbps": float(max(0.0, total_demand - lost)),
            "total_demand_mbps": float(total_demand),
            "max_utilization": float(max_util),
            "bottleneck_link": bottleneck,
            "congested_links": int(sum(1 for u in utils.values() if u > self.congestion_threshold)),
        }

