"""
Custom Gymnasium Environment for Energy-Efficient SDN Traffic Routing (Green Networking).
Controls active core switch configurations and dynamically optimizes power vs QoS trade-offs.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import networkx as nx
from typing import Dict, List, Tuple, Any, Optional, Iterable, FrozenSet, Sequence

from src.network.topology import FatTreeTopology, TopologyFactory
from src.network.power_model import NetworkPowerModel, SwitchPowerProfile, joules_to_kwh
from src.network.traffic import TrafficGenerator, FlowDemand, LocalityConfig
from src.data.dc_traffic_loader import (
    EmpiricalFlowCDF,
    SEED_RANGES,
    TemporalTraceSplit,
    validate_seed_for_split,
    validate_split_name,
)
from src.metrics import (
    ABILENE_REAL_STEP_DURATION_S,
    SYNTHETIC_DEFAULT_STEP_DURATION_S,
    energy_savings_percent as compute_energy_savings_percent,
    validate_duration_s,
    watts_to_joules,
    weighted_percentile as metrics_weighted_percentile,
)

# Training episodes draw traffic seeds from [0, TRAIN_SEED_LIMIT); evaluation scripts must use
# seeds >= TRAIN_SEED_LIMIT so train/test traffic realizations never overlap.
TRAIN_SEED_LIMIT = 50_000

DEFAULT_REWARD_CFG: Dict[str, float] = {
    "energy": 1.0, "waste": 1.0, "delay": 1.0, "loss": 1.0,
    "congestion": 1.0, "switching": 1.0, "wakeup": 1.0,
    "override": 1.0,
}


def weighted_percentile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Traffic-weighted percentile (q in [0, 100]) using the unified metrics definition.

    Returns 0.0 when no positive-weight samples exist to preserve legacy callers;
    prefer ``src.metrics.weighted_percentile`` when missing samples must remain ``None``.
    """
    result = metrics_weighted_percentile(values, weights, q)
    return 0.0 if result is None else result


class GreenNetworkEnv(gym.Env):
    """
    Gymnasium Environment for Green SDN Routing.
    Observation Space:
        - Core switch active states (binary flags)
        - Link utilization ratios (all links)
        - Traffic demand statistics (diurnal factor, total volume, inter-pod ratio)
    Action Space:
        - Discrete configurations selecting which Core Switches are ACTIVE vs SLEEP.
    Reward:
        - Positive reward for sleeping core switches; penalties for waste, delay (SLA), loss,
          congestion, action switching and switch wake-ups.

    QoS model (consistent per step):
        - Flows are ECMP-hashed on shortest paths of the active (and non-failed) subgraph.
        - Link load -> utilization; per-hop delay = propagation + bounded M/M/1-style queueing.
        - End-to-end flow delay = sum of per-hop delays along its path.
          `avg_delay_ms` is the TRAFFIC-WEIGHTED mean of end-to-end flow delays.
        - Loss: an overloaded link forwards capacity/load of its offered load; a flow's delivered
          fraction is the minimum forwarding fraction along its path (its bottleneck). Flows without
          a path are fully lost. The bottleneck link (max utilization) therefore drives both delay and loss.
    Energy model: see src/network/power_model.py (simulated; step duration `step_duration_s`).
    """

    metadata = {"render_modes": ["human", "rgb_array"]}

    # Legacy k=4 action table (kept for reference; the effective table is built in __init__ as self.core_actions)
    CORE_ACTIONS = [
        ["c_0_0"],
        ["c_0_1"],
        ["c_1_0"],
        ["c_1_1"],
        ["c_0_0", "c_1_0"],
        ["c_0_1", "c_1_1"],
        ["c_0_0", "c_0_1", "c_1_0"],
        ["c_0_0", "c_0_1", "c_1_0", "c_1_1"]
    ]

    def __init__(
        self,
        k: int = 4,
        topology_type: str = "fattree_k4",
        link_capacity_mbps: Optional[float] = None,
        energy_weight: float = 2.5,
        delay_weight: float = 1.0,
        loss_weight: float = 5.0,
        congestion_threshold: float = 0.85,
        max_steps_per_episode: int = 150,
        training_mode: bool = False,
        step_duration_s: Optional[float] = None,
        sla_delay_ms: Optional[float] = None,
        sla_loss_rate: float = 0.01,
        reward_cfg: Optional[Dict[str, float]] = None,
        use_safety_filter: bool = False,
        safe_util_limit: float = 0.85,
        safety_headroom: float = 1.25,
        reward_scale: float = 1.0,
        traffic_source: str = "synthetic",
        real_traffic_loader: Optional[Any] = None,
        real_traffic_split: str = "train",
        real_traffic_loop: bool = False,
        green_mode: str = "switch_sleep",
        min_dwell_steps: int = 3,
        use_dynamic_headroom: bool = False,
        override_penalty_weight: float = 0.0,
        hybrid_temporal_split: Optional[TemporalTraceSplit] = None,
        hybrid_empirical_cdf: Optional[EmpiricalFlowCDF] = None,
        hybrid_locality_config: Optional[LocalityConfig] = None,
        hybrid_profile: str = "hybrid_dc",
        hybrid_empirical_root: Optional[str] = None,
    ):
        super().__init__()

        self.reward_scale = float(reward_scale)  # uniform scaling of the step reward (value-function conditioning)
        if not np.isfinite(self.reward_scale) or self.reward_scale <= 0.0:
            raise ValueError(f"reward_scale must be finite and positive, got {reward_scale!r}.")
        self.k = k
        self.topology_type = topology_type
        self.green_mode = str(green_mode).lower()
        self.min_dwell_steps = int(min_dwell_steps)
        self.steps_in_action = 0
        self.link_capacity_mbps = float(link_capacity_mbps) if link_capacity_mbps is not None else None
        for w_name, w_val in (
            ("energy_weight", energy_weight),
            ("delay_weight", delay_weight),
            ("loss_weight", loss_weight),
            ("override_penalty_weight", override_penalty_weight),
        ):
            fv = float(w_val)
            if not np.isfinite(fv) or fv < 0.0:
                raise ValueError(f"{w_name} must be finite and non-negative, got {w_val!r}.")
        self.energy_weight = float(energy_weight)
        self.delay_weight = float(delay_weight)
        self.loss_weight = float(loss_weight)
        self.congestion_threshold = congestion_threshold
        if isinstance(max_steps_per_episode, bool) or not isinstance(max_steps_per_episode, int) or max_steps_per_episode < 1:
            raise ValueError(f"max_steps_per_episode must be a positive integer, got {max_steps_per_episode!r}")
        self.max_steps_per_episode = max_steps_per_episode
        self.training_mode = training_mode
        self._step_duration_explicit = step_duration_s is not None
        self.step_duration_s = (
            validate_duration_s(step_duration_s)
            if step_duration_s is not None
            else SYNTHETIC_DEFAULT_STEP_DURATION_S
        )
        self.sla_loss_rate = float(sla_loss_rate)
        self.reward_cfg = dict(DEFAULT_REWARD_CFG)
        if reward_cfg:
            unknown_keys = set(reward_cfg.keys()) - set(DEFAULT_REWARD_CFG.keys())
            if unknown_keys:
                raise ValueError(f"Unknown reward_cfg keys: {sorted(unknown_keys)}.")
            for k_cfg, v_cfg in reward_cfg.items():
                fv_cfg = float(v_cfg)
                if not np.isfinite(fv_cfg) or fv_cfg < 0.0:
                    raise ValueError(f"reward_cfg['{k_cfg}'] must be finite and non-negative, got {v_cfg!r}.")
                self.reward_cfg[k_cfg] = fv_cfg
        self.use_safety_filter = use_safety_filter
        self.safe_util_limit = safe_util_limit
        self.safety_headroom = safety_headroom
        self.use_dynamic_headroom = bool(use_dynamic_headroom)
        self.override_penalty_weight = float(override_penalty_weight)
        self._prev_step_demands_total: Optional[float] = None

        # Real & hybrid datacenter traffic integration
        self.traffic_source = str(traffic_source).lower()
        if self.traffic_source not in {"synthetic", "real", "hybrid_dc"}:
            raise ValueError(
                f"Unsupported traffic_source '{traffic_source}'. Expected 'synthetic', 'real', or 'hybrid_dc'."
            )
        self.real_traffic_loader = real_traffic_loader
        self.real_traffic_split = str(real_traffic_split).lower()
        self.real_traffic_loop = bool(real_traffic_loop)
        self.hybrid_temporal_split = hybrid_temporal_split
        self.hybrid_empirical_cdf = hybrid_empirical_cdf
        self.hybrid_locality_config = hybrid_locality_config
        self.hybrid_profile = str(hybrid_profile)
        self.hybrid_empirical_root = hybrid_empirical_root
        self.real_source: Optional[Any] = None
        if self.traffic_source == "real" or self.real_traffic_loader is not None:
            self._init_real_traffic_source()
        self._sync_and_validate_step_duration()

        # Initialize network components via TopologyFactory
        if topology_type and topology_type != "fattree_k4":
            self.topology = TopologyFactory.create(topology_type, link_capacity_mbps=self.link_capacity_mbps)
        else:
            cap = self.link_capacity_mbps if self.link_capacity_mbps is not None else 1000.0
            self.topology = FatTreeTopology(k=k, link_capacity_mbps=cap)

        if self.link_capacity_mbps is None:
            self.link_capacity_mbps = float(getattr(self.topology, "link_capacity_mbps", 1000.0))

        self.power_model = NetworkPowerModel()
        self.traffic_gen = TrafficGenerator(hosts=self.topology.hosts)

        # Precompute lists
        self.core_switches = self.topology.core_switches
        self.all_switches = self.topology.switches
        self.switch_ports = self.topology.get_switch_port_counts()
        self.links = self.topology.get_links()
        self._edge_lookup: Dict[Tuple[str, str], Tuple[str, str]] = {}
        for (u, v) in self.links:
            self._edge_lookup[(u, v)] = (u, v)
            self._edge_lookup[(v, u)] = (u, v)

        # Per-link propagation delay (ms). Fat-tree: 0.1 ms/hop (intra-DC); WAN: topology link delay.
        is_fat_tree = isinstance(self.topology, FatTreeTopology)
        self._prop_delay_ms: Dict[Tuple[str, str], float] = {
            l: (0.1 if is_fat_tree else float(self.topology.graph.edges[l].get("delay", 1.0)))
            for l in self.links
        }
        if sla_delay_ms is None:
            if is_fat_tree:
                sla_delay_ms = 3.5
            else:  # WAN: 1.5x mean shortest-path propagation + 2 ms queueing budget
                hs = self.topology.hosts
                lens = []
                for s in hs:
                    for d in hs:
                        if s != d:
                            lens.append(nx.shortest_path_length(self.topology.graph, s, d, weight="delay"))
                sla_delay_ms = 1.5 * float(np.mean(lens)) + 2.0
        self.sla_delay_ms = float(sla_delay_ms)

        # Build topology-aware graduated core action sets (or link-level sleep sets for WAN)
        num_cores = len(self.core_switches)
        self.is_link_level = (self.green_mode == "link_level")
        self.sleeping_links: List[List[Tuple[str, str]]] = [[] for _ in range(8)]

        if self.is_link_level and "abilene" in self.topology_type.lower():
            # Dedicated Abilene Link/Port Energy Optimization
            # All 12 router chassis stay ON for 100% host reachability.
            # Actions 0..7 select strategic redundant link sleep combinations & EEE/LPI.
            self.sleeping_links = [
                [self._canon(('SNVAng', 'STTLng')), self._canon(('NYCMng', 'WASHng')), self._canon(('CHINng', 'IPLSng'))], # Act 0: 3 links sleep + EEE
                [self._canon(('DNVRng', 'SNVAng')), self._canon(('ATLAng', 'CHINng'))],                                     # Act 1: 2 links sleep
                [self._canon(('SNVAng', 'STTLng')), self._canon(('NYCMng', 'WASHng'))],                                     # Act 2: 2 links sleep
                [self._canon(('NYCMng', 'WASHng'))],                                                                         # Act 3: 1 link sleep
                [self._canon(('DNVRng', 'STTLng'))],                                                                         # Act 4: 1 link sleep
                [self._canon(('SNVAng', 'STTLng'))],                                                                         # Act 5: 1 link sleep
                [],                                                                                                           # Act 6: 0 links sleep (pure adaptive EEE/LPI)
                [],                                                                                                           # Act 7: 0 links sleep (All active / OSPF)
            ]
            self.core_actions = [list(self.core_switches) for _ in range(8)]
        elif num_cores == 4:
            self.core_actions = [
                [self.core_switches[0]],                         # Act 0: 1 Core (75% saving)
                [self.core_switches[1]],                         # Act 1: 1 Core
                [self.core_switches[0], self.core_switches[2]], # Act 2: 2 Cores (50% saving)
                [self.core_switches[1], self.core_switches[3]], # Act 3: 2 Cores
                [self.core_switches[0], self.core_switches[1], self.core_switches[2]], # Act 4: 3 Cores (25% saving)
                [self.core_switches[0], self.core_switches[2], self.core_switches[3]], # Act 5: 3 Cores
                list(self.core_switches),                        # Act 6: 4 Cores (100% capacity)
                list(self.core_switches)                         # Act 7: 4 Cores (100% capacity)
            ]
        elif num_cores == 9: # k=6 FatTree: 9 Cores (c_0_0 to c_2_2)
            self.core_actions = [
                [self.core_switches[0]],                         # Act 0: 1 Core (89% saving)
                [self.core_switches[0], self.core_switches[4]], # Act 1: 2 Cores (78% saving)
                [self.core_switches[0], self.core_switches[4], self.core_switches[8]], # Act 2: 3 Cores (67% saving)
                [self.core_switches[0], self.core_switches[1], self.core_switches[3], self.core_switches[4]], # Act 3: 4 Cores (56% saving)
                self.core_switches[:6],                          # Act 4: 6 Cores (33% saving)
                self.core_switches[:7],                          # Act 5: 7 Cores (22% saving)
                self.core_switches[:8],                          # Act 6: 8 Cores (11% saving)
                list(self.core_switches)                         # Act 7: 9 Cores (ALL 9 CORES ACTIVE - 100% capacity)
            ]
        else:
            self.core_actions = []
            for i in range(8):
                count = max(1, int(round((i + 1) * num_cores / 8.0)))
                self.core_actions.append(list(self.core_switches[:count]))

        # Action Space: 8 discrete network operating modes
        self.action_space = spaces.Discrete(len(self.core_actions))
        self.full_action = int(max(range(len(self.core_actions)), key=lambda a: (len(self.core_actions[a]), a)))

        # Observation Space:
        # len(core_switches) + len(links) + 3
        self.num_obs_features = len(self.core_switches) + len(self.links) + 3
        self.observation_space = spaces.Box(
            low=0.0,
            high=5.0,
            shape=(self.num_obs_features,),
            dtype=np.float32
        )

        # Internal state tracking
        self.current_step = 0
        self.current_action = 7  # default to full capacity
        self.prev_action: Optional[int] = None
        self._eval_seed: Optional[int] = None
        self.switch_states: Dict[str, bool] = {s: True for s in self.all_switches}
        self._prev_switch_states: Dict[str, bool] = dict(self.switch_states)
        self._prev_link_states: Dict[Tuple[str, str], bool] = {l: True for l in self.links}

        # Failure state: scheduled events + manually injected failures (links stored in canonical form)
        self.failure_events: List[Dict[str, Any]] = []
        self.manual_failed_links: set = set()
        self._failed_now: FrozenSet[Tuple[str, str]] = frozenset()

        # Episode accumulators / metrics
        self.episode_energy_j = 0.0
        self.episode_steady_state_energy_j = 0.0
        self.episode_transition_energy_j = 0.0
        self.episode_switch_toggles = 0
        self.episode_action_changes = 0
        self.last_flow_delays: np.ndarray = np.zeros(0)
        self.last_flow_weights: np.ndarray = np.zeros(0)

        # Precompute ECMP paths for each action configuration (no failures) to achieve 500x speedup
        self._action_paths: Dict[int, Dict[Tuple[str, str], List[List[str]]]] = {}
        self._path_cache: Dict[Tuple[int, FrozenSet[Tuple[str, str]]], Dict[Tuple[str, str], List[List[str]]]] = {}
        self._precompute_action_paths()

        self.link_loads: Dict[Tuple[str, str], float] = {l: 0.0 for l in self.links}
        self.link_utilizations: Dict[Tuple[str, str], float] = {l: 0.0 for l in self.links}
        self.active_demands: List[FlowDemand] = []
        self._demand_history: List[float] = []
        self.last_traffic_growth_rate: float = 0.0
        self.predicted_next_demand_mbps: float = 0.0
        self.waking_cores: List[str] = []

    # ------------------------------------------------------------------ paths
    def _compute_paths(self, act_idx: int, failed: FrozenSet[Tuple[str, str]]) -> Dict[Tuple[str, str], List[List[str]]]:
        hosts = self.topology.hosts
        active_cores = set(self.core_actions[act_idx])
        sleep_links = set(self.sleeping_links[act_idx]) if getattr(self, "is_link_level", False) else set()
        subgraph = nx.Graph()
        for (u, v) in self.links:
            if (u, v) in failed or (u, v) in sleep_links:
                continue
            u_active = (u not in self.core_switches) or (u in active_cores)
            v_active = (v not in self.core_switches) or (v in active_cores)
            if u_active and v_active:
                subgraph.add_edge(u, v)

        path_dict = {}
        for src in hosts:
            for dst in hosts:
                if src != dst:
                    try:
                        path_dict[(src, dst)] = list(nx.all_shortest_paths(subgraph, source=src, target=dst))
                    except (nx.NetworkXNoPath, nx.NodeNotFound):
                        path_dict[(src, dst)] = []
        return path_dict

    def _precompute_action_paths(self):
        """Precomputes all shortest paths for each of the 8 discrete core configurations (no failures)."""
        empty: FrozenSet[Tuple[str, str]] = frozenset()
        for act_idx in range(len(self.core_actions)):
            self._action_paths[act_idx] = self._compute_paths(act_idx, empty)
            self._path_cache[(act_idx, empty)] = self._action_paths[act_idx]

    def _paths_for(self, action: int, failed: FrozenSet[Tuple[str, str]]) -> Dict[Tuple[str, str], List[List[str]]]:
        key = (action, failed)
        if key not in self._path_cache:
            self._path_cache[key] = self._compute_paths(action, failed)
        return self._path_cache[key]

    # --------------------------------------------------------------- failures
    def _canon(self, link: Iterable[str]) -> Tuple[str, str]:
        u, v = link
        if (u, v) not in self._edge_lookup:
            raise ValueError(f"Unknown link: {link}")
        return self._edge_lookup[(u, v)]

    def set_failed_links(self, links: Iterable[Iterable[str]]):
        """Manually fail links (persist until cleared). Pass [] to recover."""
        self.manual_failed_links = {self._canon(l) for l in links}

    def set_failure_events(self, events: Optional[List[Dict[str, Any]]]):
        """events: [{"link": (u, v), "start": step, "end": step_or_None}]; active for start <= step < end."""
        parsed = []
        for e in events or []:
            parsed.append({
                "link": self._canon(e["link"]),
                "start": int(e.get("start", 0)),
                "end": None if e.get("end") is None else int(e["end"]),
            })
        self.failure_events = parsed

    def _failed_links_at(self, step: int) -> FrozenSet[Tuple[str, str]]:
        failed = set(self.manual_failed_links)
        for e in self.failure_events:
            if e["start"] <= step and (e["end"] is None or step < e["end"]):
                failed.add(e["link"])
        return frozenset(failed)

    # ---------------------------------------------------------------- routing
    @staticmethod
    def _queue_delay_ms(util: float) -> float:
        """Bounded queueing delay (finite switch buffer, max 15 ms)."""
        if util < 0.80:
            q = (util / (1.0 - util + 1e-3)) * 0.2
        else:
            q = 1.0 + (util - 0.80) * 8.0
        return min(15.0, max(0.0, q))

    def _route_demands(
        self,
        demands: List[FlowDemand],
        action: int,
        failed: FrozenSet[Tuple[str, str]],
        scale: float = 1.0,
    ) -> Dict[str, Any]:
        """
        Pure routing/QoS evaluation (no env state mutation).
        Returns link loads/utils, traffic-weighted end-to-end delay, loss, per-flow samples.
        """
        paths = self._paths_for(action, failed)
        loads = {l: 0.0 for l in self.links}
        routed: List[Tuple[FlowDemand, List[Tuple[str, str]], float]] = []  # (demand, edge path, mbps)
        dropped_unroutable = 0.0
        total_demand = 0.0

        for d in demands:
            mbps = d.demand_mbps * scale
            total_demand += mbps
            candidates = paths.get((d.src, d.dst), [])
            if not candidates:
                dropped_unroutable += mbps
                continue
            # Deterministic ECMP hash (stable across processes, unlike hash(str))
            h = sum(ord(c) * (i + 1) for i, c in enumerate(d.flow_id))
            path = candidates[h % len(candidates)]
            edges = [self._edge_lookup[(path[i], path[i + 1])] for i in range(len(path) - 1)]
            for e in edges:
                loads[e] += mbps
            routed.append((d, edges, mbps))

        cap = self.link_capacity_mbps
        utils = {l: loads[l] / cap for l in self.links}
        fwd = {l: (min(1.0, cap / loads[l]) if loads[l] > 0 else 1.0) for l in self.links}
        hop_delay = {l: self._prop_delay_ms[l] + self._queue_delay_ms(utils[l]) for l in self.links}

        delays, weights, flow_nodes = [], [], []
        lost = dropped_unroutable
        for d, edges, mbps in routed:
            frac = 1.0
            delay = 0.0
            nodes_on_path: set = set()
            for e in edges:
                frac = min(frac, fwd[e])  # the path bottleneck limits delivery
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

    # -------------------------------------------------------- safe-action API
    def _compute_dynamic_headroom(self) -> float:
        """
        Dynamically adjusts safety headroom based strictly on historical telemetry
        (previous step demand vs older step demand). NO future traffic leakage.
        If past traffic exhibits a rising trend, headroom expands from base up to 2.5x.
        """
        if not self.active_demands:
            return self.safety_headroom
        curr_total = float(sum(d.demand_mbps for d in self.active_demands))
        base_h = self.safety_headroom
        if self._prev_step_demands_total is None or self._prev_step_demands_total <= 0:
            return base_h
        growth = (curr_total - self._prev_step_demands_total) / self._prev_step_demands_total
        if growth > 0:
            dyn_h = base_h * (1.0 + min(1.0, growth))
            return float(min(2.5, dyn_h))
        return base_h

    def predict_action_outcomes(self, headroom: Optional[float] = None) -> List[Optional[Dict[str, Any]]]:
        """Predicted QoS of every action if the last observed demand matrix (x headroom) repeated."""
        if not self.active_demands:
            return [None] * len(self.core_actions)
        if headroom is not None:
            h = headroom
        elif self.use_dynamic_headroom:
            h = self._compute_dynamic_headroom()
        else:
            h = self.safety_headroom
        failed = self._failed_links_at(self.current_step)
        return [self._route_demands(self.active_demands, a, failed, scale=h) for a in range(len(self.core_actions))]

    def action_mask(self) -> np.ndarray:
        """
        Boolean mask of SLA-safe actions (True = allowed), predicted on the last telemetry
        (observed demands scaled by `safety_headroom`). Safe means: no unroutable/lost traffic,
        max link utilization <= safe_util_limit and delay within SLA.
        With no telemetry yet or no safe action, only the full-capacity action(s) are allowed.
        """
        n = len(self.core_actions)
        mask = np.zeros(n, dtype=bool)
        outcomes = self.predict_action_outcomes()
        for a, o in enumerate(outcomes):
            if o is None:
                continue
            if (o["lost_mbps"] <= 1e-9 and o["max_utilization"] <= self.safe_util_limit
                    and o["avg_delay_ms"] <= self.sla_delay_ms):
                mask[a] = True
        if not mask.any():
            if getattr(self, "is_link_level", False):
                min_sleep = min(len(self.sleeping_links[a]) for a in range(n))
                for a in range(n):
                    if len(self.sleeping_links[a]) == min_sleep:
                        mask[a] = True
            else:
                full_n = len(self.core_actions[self.full_action])
                for a in range(n):
                    if len(self.core_actions[a]) == full_n:
                        mask[a] = True
        return mask

    def safe_action(self, action: int) -> Tuple[int, bool]:
        """Returns (safe_action, overridden). Unsafe requests become the lowest-power allowed action
        with at least as many active cores/links as requested (else the lowest-power allowed action)."""
        action = int(action)
        mask = self.action_mask()
        if mask[action]:
            return action, False

        if getattr(self, "is_link_level", False):
            allowed = [a for a in range(len(mask)) if mask[a]]
            higher = [a for a in allowed if a >= action]
            pool = higher if higher else allowed
            best = min(pool) if pool else self.full_action
            return int(best), True

        requested_cores = len(self.core_actions[action])
        max_cores = len(self.core_actions[self.full_action])

        # If requested action is already at full capacity, never downgrade it
        if requested_cores >= max_cores:
            return self.full_action, False

        allowed = [a for a in range(len(mask)) if mask[a]]
        if not allowed:
            return self.full_action, True

        bigger = [a for a in allowed if len(self.core_actions[a]) >= requested_cores]
        if bigger:
            best = min(bigger, key=lambda a: (len(self.core_actions[a]), a))
        else:
            best = max(allowed, key=lambda a: (len(self.core_actions[a]), a))
        return int(best), True

    def _sync_and_validate_step_duration(self) -> None:
        """Align and validate ``step_duration_s`` against active traffic sampling metadata."""
        if self.traffic_source == "real" and self.real_source is not None:
            expected_s = float(self.real_source.expected_delta_min * 60.0)
            if self._step_duration_explicit:
                if abs(self.step_duration_s - expected_s) > 1e-6:
                    raise ValueError(
                        f"Explicit step_duration_s ({self.step_duration_s} s) does not match "
                        f"real traffic sampling interval ({expected_s} s)."
                    )
            else:
                self.step_duration_s = expected_s
        elif not self._step_duration_explicit:
            self.step_duration_s = SYNTHETIC_DEFAULT_STEP_DURATION_S

    def _init_real_traffic_source(self, split: Optional[str] = None, start_step: int = 0):
        """Initializes or rebinds RealTrafficSource for Abilene data with strict continuity."""
        if self.real_traffic_loader is None:
            from src.data.abilene_loader import AbileneDataLoader
            self.real_traffic_loader = AbileneDataLoader()
        from src.data.abilene_loader import RealTrafficSource
        target_split = split or self.real_traffic_split
        self.real_source = RealTrafficSource(
            loader=self.real_traffic_loader,
            split=target_split,
            topology_type=self.topology_type,
            start_step=start_step,
            loop=self.real_traffic_loop,
            strict_continuity=True,
        )

    def _select_real_episode_start(self, options: Dict[str, Any]) -> int:
        """Selects and validates a real-traffic episode starting index within the active split.

        - Explicit ``options["step"]``: validated against split bounds and continuity.
        - Explicit ``options["window_index"]``: selects deterministic non-overlapping evaluation window.
        - ``training_mode=True``: samples uniformly from all valid contiguous episode starts using ``self.np_random``.
        - ``training_mode=False``: deterministically selects the first valid contiguous window start.
        """
        assert self.real_source is not None
        has_step = "step" in options and options["step"] is not None
        has_window_idx = "window_index" in options and options["window_index"] is not None
        if has_step and has_window_idx:
            raise ValueError("Specify at most one of 'step' or 'window_index' in reset options.")

        loader = self.real_source.loader
        split = self.real_traffic_split
        episode_len = self.max_steps_per_episode
        delta_min = self.real_source.expected_delta_min

        if has_step:
            explicit_step = options["step"]
            start_step, _ = loader.validate_split_window(
                split=split,
                start_step=explicit_step,
                window_length=episode_len,
                expected_delta_min=delta_min,
                require_contiguous=True,
            )
            return start_step

        if has_window_idx:
            win_idx = options["window_index"]
            if isinstance(win_idx, bool) or not isinstance(win_idx, int):
                raise ValueError(f"window_index must be an integer, got {win_idx!r}")
            eval_starts = loader.get_evaluation_window_starts(
                split=split,
                window_length=episode_len,
                expected_delta_min=delta_min,
                require_contiguous=True,
            )
            if win_idx < 0 or win_idx >= len(eval_starts):
                raise IndexError(
                    f"window_index {win_idx} out of range for split '{split}' "
                    f"(available deterministic windows: {len(eval_starts)})."
                )
            return eval_starts[win_idx]

        valid_starts = loader.get_valid_window_starts(
            split=split,
            window_length=episode_len,
            expected_delta_min=delta_min,
            require_contiguous=True,
        )
        if self.training_mode:
            choice_idx = int(self.np_random.integers(0, len(valid_starts)))
            return valid_starts[choice_idx]
        return valid_starts[0]

    # ------------------------------------------------------------------ reset
    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        options (all optional): intensity (float), profile (str), burst (bool),
        traffic_source ('synthetic'|'real'), split ('train'|'val'|'test'),
        step (int), window_index (int),
        failures (list of {"link": (u, v), "start": int, "end": int|None}).
        """
        super().reset(seed=seed)
        options = options or {}
        self.current_step = 0
        self.current_action = 7  # full capacity
        self.prev_action = None
        self.steps_in_action = 0
        self._prev_step_demands_total = None

        if "traffic_source" in options:
            requested_source = str(options["traffic_source"]).lower()
            if requested_source not in {"synthetic", "real", "hybrid_dc"}:
                raise ValueError(
                    f"Unsupported traffic_source '{options['traffic_source']}'. "
                    "Expected 'synthetic', 'real', or 'hybrid_dc'."
                )
            self.traffic_source = requested_source
        if "split" in options:
            self.real_traffic_split = str(options["split"]).lower()

        if self.traffic_source == "real":
            # Strictly use real traffic data with validated split boundaries and continuity
            if self.real_source is None or self.real_source.split != self.real_traffic_split:
                self._init_real_traffic_source(split=self.real_traffic_split, start_step=0)
            self._sync_and_validate_step_duration()
            start_step = self._select_real_episode_start(options)
            self.real_source.reset(start_step=start_step, window_length=self.max_steps_per_episode)
        elif self.traffic_source == "hybrid_dc":
            self._sync_and_validate_step_duration()
            active_split = (
                self.hybrid_temporal_split.split_name
                if self.hybrid_temporal_split is not None and "split" not in options
                else validate_split_name(self.real_traffic_split)
            )
            lo_seed, hi_seed = SEED_RANGES[active_split]
            if seed is not None:
                traffic_seed = validate_seed_for_split(int(seed), active_split)
                self._eval_seed = traffic_seed
            else:
                traffic_seed = int(self.np_random.integers(lo_seed, hi_seed))

            if "step" in options:
                t_start = int(options["step"])
            elif self.training_mode and self.hybrid_temporal_split is not None:
                max_start = max(1, self.hybrid_temporal_split.length - self.max_steps_per_episode + 1)
                t_start = int(self.np_random.integers(0, max_start))
            else:
                t_start = 0

            intensity = float(
                options.get(
                    "intensity",
                    float(self.np_random.uniform(0.60, 1.60)) if self.training_mode else 1.0,
                )
            )
            profile = str(options.get("profile", self.hybrid_profile))
            burst = bool(options.get("burst", False))

            self.traffic_gen = TrafficGenerator(
                hosts=self.topology.hosts,
                seed=traffic_seed,
                empirical_cdf=self.hybrid_empirical_cdf,
                temporal_split=self.hybrid_temporal_split,
                locality_config=self.hybrid_locality_config,
                split=active_split,
                enforce_split_seed=True,
                empirical_data_root=self.hybrid_empirical_root,
                allow_cdf_fallback=(self.hybrid_empirical_root is None),
                temporal_start_step=t_start,
                temporal_loop=True,
            )
            self.traffic_gen.set_intensity(intensity)
            self.traffic_gen.set_workload_profile(profile)
            self.traffic_gen.set_burst_mode(burst)
        else:
            self._sync_and_validate_step_duration()
            if self.training_mode:
                # Randomize traffic intensity and profiles so the RL agent experiences light, medium, heavy & burst loads:
                intensity = float(self.np_random.uniform(0.35, 2.7))
                profile = str(self.np_random.choice(["diurnal", "datacenter_pareto", "flash_crowd"], p=[0.45, 0.35, 0.20]))
                burst = bool(self.np_random.random() < 0.15)
                # Fresh traffic realization every episode, always inside the TRAIN seed range
                traffic_seed = int(self.np_random.integers(0, TRAIN_SEED_LIMIT))
            else:
                intensity = getattr(self.traffic_gen, "traffic_intensity", 1.0) if hasattr(self, "traffic_gen") else 1.0
                profile = getattr(self.traffic_gen, "workload_profile", "diurnal") if hasattr(self, "traffic_gen") else "diurnal"
                burst = getattr(self.traffic_gen, "burst_mode", False) if hasattr(self, "traffic_gen") else False
                if seed is not None:
                    self._eval_seed = int(seed)
                    traffic_seed = int(seed)
                else:
                    # Derive fresh implicit seeds from the env's isolated Gymnasium RNG
                    # so consecutive unseeded evaluation resets never repeat seed=42.
                    traffic_seed = int(self.np_random.integers(0, 2**31 - 1))

            intensity = float(options.get("intensity", intensity))
            profile = str(options.get("profile", profile))
            burst = bool(options.get("burst", burst))

            self.traffic_gen = TrafficGenerator(hosts=self.topology.hosts, seed=traffic_seed)
            self.traffic_gen.set_intensity(intensity)
            self.traffic_gen.set_workload_profile(profile)
            self.traffic_gen.set_burst_mode(burst)

        if "failures" in options:
            self.set_failure_events(options["failures"])
        self._failed_now = self._failed_links_at(0)

        # Reset all switches to active
        self.switch_states = {s: True for s in self.all_switches}
        self._prev_switch_states = dict(self.switch_states)
        self._prev_link_states = {l: (l not in self._failed_now) for l in self.links}
        self.link_loads = {l: 0.0 for l in self.links}
        self.link_utilizations = {l: 0.0 for l in self.links}
        self.active_demands = []
        self._demand_history = []
        self.last_traffic_growth_rate = 0.0
        self.predicted_next_demand_mbps = 0.0
        self.waking_cores = []
        self.power_model.reset_energy_counter()
        self.episode_energy_j = 0.0
        self.episode_steady_state_energy_j = 0.0
        self.episode_transition_energy_j = 0.0
        self.episode_switch_toggles = 0
        self.episode_action_changes = 0

        obs = self._build_observation(diurnal_factor=1.0, total_demand=0.0, inter_pod_count=0)
        info = self._build_info_dict(energy_info={"total_power_w": 0, "energy_savings_percent": 0}, avg_delay_ms=1.0, packet_loss_rate=0.0)
        info["traffic_source"] = self.traffic_source
        info["reward_components"] = {
            "energy_reward": 0.0,
            "waste_penalty": 0.0,
            "delay_penalty": 0.0,
            "loss_penalty": 0.0,
            "congestion_penalty": 0.0,
            "switching_penalty": 0.0,
            "flapping_penalty": 0.0,
            "wakeup_penalty": 0.0,
            "port_wakeup_penalty": 0.0,
            "override_penalty": 0.0,
            "net_reward": 0.0,
        }
        if self.traffic_source == "real":
            info["real_split"] = self.real_traffic_split
            if self.real_source is not None:
                info["real_window_start"] = self.real_source.window_start
                info["real_window_end"] = self.real_source.window_end
                info["real_sampling_interval_s"] = self.real_source.expected_delta_min * 60
        elif self.traffic_source == "hybrid_dc":
            info["hybrid_split"] = self.traffic_gen.split
            info["hybrid_profile"] = self.traffic_gen.workload_profile
        return obs, info

    # ------------------------------------------------------------------- step
    def step(
        self,
        action: int,
        external_demands: Optional[Sequence[FlowDemand]] = None,
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self.current_step += 1
        requested_action = int(action)
        overridden = False
        if self.use_safety_filter:
            action, overridden = self.safe_action(requested_action)
        self.current_action = int(action)

        # 1. Apply Action: Configure Switch and Link States
        if getattr(self, "is_link_level", False):
            for s in self.all_switches:
                self.switch_states[s] = True
            sleep_now = set(self.sleeping_links[self.current_action])
        else:
            active_cores = set(self.core_actions[self.current_action])
            for c in self.core_switches:
                self.switch_states[c] = (c in active_cores)
            for s in self.topology.agg_switches + self.topology.edge_switches:
                self.switch_states[s] = True
            sleep_now = set()

        # Identify switches that are waking up in this step (SLEEP -> ACTIVE transition)
        self.waking_cores = sorted([
            c for c in self.core_switches
            if self.switch_states.get(c, False) and not self._prev_switch_states.get(c, True)
        ])

        # 2. Determine Link States based on Switch States, sleep links, and failures
        failed = self._failed_links_at(self.current_step)
        self._failed_now = failed
        link_states: Dict[Tuple[str, str], bool] = {}
        for (u, v) in self.links:
            u_active = self.switch_states.get(u, True)
            v_active = self.switch_states.get(v, True)
            link_states[(u, v)] = bool(u_active and v_active and (u, v) not in failed and (u, v) not in sleep_now)

        # 3. Generate Step Traffic
        if external_demands is not None:
            demands = [
                FlowDemand(
                    flow_id=d.flow_id,
                    src=d.src,
                    dst=d.dst,
                    demand_mbps=float(d.demand_mbps),
                    duration_steps=int(d.duration_steps),
                    is_burst=bool(d.is_burst),
                )
                for d in external_demands
            ]
            real_info = {"traffic_source": self.traffic_source}
        elif self.traffic_source == "real":
            if self.real_source is None:
                self._init_real_traffic_source()
            demands = self.real_source.get_step_demands()
            real_info = self.real_source.get_active_info()
        else:
            demands = self.traffic_gen.generate_step_demands(active_flow_count=16)
            real_info = {"traffic_source": self.traffic_source}
        if self.active_demands:
            self._prev_step_demands_total = float(sum(d.demand_mbps for d in self.active_demands))
        self.active_demands = demands

        inter_pod_count = 0
        for demand in demands:
            src_pod = demand.src.split("_")[1] if len(demand.src.split("_")) > 1 else demand.src
            dst_pod = demand.dst.split("_")[1] if len(demand.dst.split("_")) > 1 else demand.dst
            if src_pod != dst_pod:
                inter_pod_count += 1

        # 4. Route demands over the active subgraph; QoS from end-to-end paths
        res = self._route_demands(demands, self.current_action, failed)
        self.link_loads = res["loads"]
        self.link_utilizations = res["utils"]
        self.last_flow_delays = res["delay_samples"]
        self.last_flow_weights = res["delay_weights"]

        total_demand_mbps = res["total_demand_mbps"]
        base_avg_delay_ms = res["avg_delay_ms"]
        packet_loss_rate = res["loss_rate"]
        max_utilization = res["max_utilization"]
        congested_links_count = res["congested_links"]

        # 4b. Proactive Traffic Trend & Forecasting (Sliding history + diurnal slope)
        self._demand_history.append(total_demand_mbps)
        if len(self._demand_history) > 6:
            self._demand_history.pop(0)

        short_growth = 0.0
        if len(self._demand_history) >= 2:
            prev_d = self._demand_history[-2]
            short_growth = (total_demand_mbps - prev_d) / max(250.0, prev_d)

        if self.traffic_source == "real":
            diurnal_slope = 0.0
        else:
            curr_diurnal = self.traffic_gen.get_diurnal_factor(self.current_step)
            next_diurnal = self.traffic_gen.get_diurnal_factor(self.current_step + 1)
            diurnal_slope = (next_diurnal - curr_diurnal) / max(0.2, curr_diurnal)

        self.last_traffic_growth_rate = float(np.clip(0.65 * short_growth + 0.35 * diurnal_slope, -0.5, 1.0))
        self.predicted_next_demand_mbps = round(
            float(total_demand_mbps * (1.0 + max(0.0, self.last_traffic_growth_rate) + max(0.0, diurnal_slope))), 1
        )

        # 4c. Non-Instantaneous Switch Wake-Up Synchronization Delay
        # Waking a physical switch chassis requires ~20s (ASIC init + link training + OpenFlow flow-table sync).
        # During the wake-up transition step, flows traversing waking switches experience transient sync delay.
        wakeup_delay_ms = 0.0
        if self.waking_cores and total_demand_mbps > 0:
            active_core_list = self.core_actions[self.current_action]
            waking_fraction = len(self.waking_cores) / max(1, len(active_core_list))
            wakeup_delay_ms = round(
                float(waking_fraction * self.power_model.profile.wakeup_sync_delay_ms * (0.4 + 0.8 * min(1.5, max_utilization))),
                3,
            )
        # Apply transient wake-up sync delay ONLY to routed flows traversing waking core switches.
        # Unaffected intra-edge / intra-pod / warm-core flows retain their exact path delay.
        waking_set = set(self.waking_cores)
        if wakeup_delay_ms > 0.0 and self.last_flow_delays.size > 0 and waking_set:
            affected_mask = np.array(
                [bool(nodes & waking_set) for nodes in res["flow_nodes"]],
                dtype=bool,
            )
            if np.any(affected_mask):
                self.last_flow_delays = np.where(
                    affected_mask,
                    self.last_flow_delays + wakeup_delay_ms,
                    self.last_flow_delays,
                )
        if self.last_flow_weights.sum() > 0:
            avg_delay_ms = float(np.average(self.last_flow_delays, weights=self.last_flow_weights))
        elif self.last_flow_delays.size > 0:
            avg_delay_ms = float(self.last_flow_delays.mean())
        else:
            avg_delay_ms = base_avg_delay_ms
        step_p95_delay_ms = weighted_percentile(self.last_flow_delays, self.last_flow_weights, 95.0)
        step_p99_delay_ms = weighted_percentile(self.last_flow_delays, self.last_flow_weights, 99.0)

        # 4d. Same-Step OSPF Baseline Evaluation (All Switches Active under identical traffic)
        if self.current_action == self.full_action:
            ospf_res = res
        else:
            ospf_res = self._route_demands(demands, self.full_action, failed)

        ospf_switch_states = {s: True for s in self.all_switches}
        ospf_link_states = {l: (l not in failed) for l in self.links}
        ospf_utils_for_power = None if getattr(self, "is_link_level", False) else {
            l: min(1.0, u) for l, u in ospf_res["utils"].items()
        }
        ospf_power_info = self.power_model.calculate_total_power(
            switch_states=ospf_switch_states,
            link_states=ospf_link_states,
            switch_port_counts=self.switch_ports,
            link_utilizations=ospf_utils_for_power,
        )
        ospf_power_w = float(ospf_power_info["total_power_w"])

        # 5. Power, Energy & Carbon Emissions (with EEE/LPI, port-off, deep sleep and transition costs)
        if getattr(self, "is_link_level", False) and self.current_action == self.full_action:
            utils_for_power = None
        else:
            utils_for_power = {l: min(1.0, u) for l, u in self.link_utilizations.items()}

        power_info = self.power_model.calculate_total_power(
            switch_states=self.switch_states,
            link_states=link_states,
            switch_port_counts=self.switch_ports,
            link_utilizations=utils_for_power,
        )
        net_sleep_savings_w = round(ospf_power_w - power_info["total_power_w"], 2)
        net_sleep_pct = compute_energy_savings_percent(ospf_power_w, power_info["total_power_w"])
        net_sleep_savings_pct = round(net_sleep_pct, 2) if net_sleep_pct is not None else 0.0
        power_info["ospf_power_w"] = round(ospf_power_w, 2)
        power_info["net_sleep_savings_w"] = net_sleep_savings_w
        power_info["net_sleep_savings_percent"] = net_sleep_savings_pct

        trans = self.power_model.transition_energy_j(
            self._prev_switch_states, self.switch_states, self._prev_link_states, link_states
        )
        steady_state_energy_j = watts_to_joules(power_info["total_power_w"], self.step_duration_s)
        transition_energy_j = float(trans["transition_energy_j"])
        step_energy_j = self.power_model.step_energy_j(
            power_info["total_power_w"], self.step_duration_s, transition_energy_j
        )
        carbon_metrics = self.power_model.calculate_carbon_metrics(
            total_power_w=power_info["total_power_w"],
            ospf_power_w=ospf_power_w,
            max_power_w=power_info["max_power_w"],
            duration_s=self.step_duration_s,
            transition_j=transition_energy_j,
            step=self.current_step,
        )
        self.episode_steady_state_energy_j += steady_state_energy_j
        self.episode_transition_energy_j += transition_energy_j
        self.episode_energy_j += step_energy_j
        toggles = trans["switch_wakeups"] + trans["switch_sleeps"] + trans.get("port_wakeups", 0) + trans.get("port_sleeps", 0)
        self.episode_switch_toggles += toggles
        self._prev_switch_states = dict(self.switch_states)
        self._prev_link_states = dict(link_states)

        # 6. Multi-Objective Reward (Energy + Carbon + Proactive Wake-up vs Late Wake-up)
        cfg = self.reward_cfg
        if getattr(self, "is_link_level", False):
            # Link-level energy reward: saving proportional to sleeping ports
            total_backbone_links = max(1.0, float(len(self.sleeping_links[0]) if self.sleeping_links[0] else len(self.links)))
            link_saving_ratio = len(sleep_now) / total_backbone_links
            energy_reward = link_saving_ratio * 16.0 * (self.energy_weight / 2.5) * cfg["energy"]
            waste_penalty = 0.0
        else:
            active_core_count = len(self.core_actions[self.current_action])
            total_core_count = float(len(self.core_switches))
            core_saving_ratio = (total_core_count - active_core_count) / max(1.0, total_core_count)
            energy_reward = core_saving_ratio * 16.0 * (self.energy_weight / 2.5) * cfg["energy"]

            # Over-provisioning / Waste Penalty (Uses predicted next demand so proactive pre-warming isn't penalized as waste!)
            effective_demand_for_waste = max(total_demand_mbps, self.predicted_next_demand_mbps)
            if int(total_core_count) == 9:
                # Causally aligned proactive demand (observed at decision time + current trend)
                obs_demand = self._prev_step_demands_total if (self._prev_step_demands_total is not None and self._prev_step_demands_total > 0) else total_demand_mbps
                decision_demand = 0.70 * obs_demand + 0.30 * effective_demand_for_waste
                if decision_demand < 130.0:
                    estimated_safe_cores = 1
                elif decision_demand < 280.0:
                    estimated_safe_cores = 2
                elif decision_demand < 460.0:
                    estimated_safe_cores = 3
                elif decision_demand < 850.0:
                    estimated_safe_cores = 4
                elif decision_demand < 1500.0:
                    estimated_safe_cores = 6
                elif decision_demand < 2300.0:
                    estimated_safe_cores = 7
                elif decision_demand < 3100.0:
                    estimated_safe_cores = 8
                else:
                    estimated_safe_cores = 9

                # Fat-Tree k=6 (9 cores): waste_penalty encodes symmetric deviation from the
                # causally estimated safe core band — over-provisioning uses cfg["waste"] (3.5/core),
                # while under-provisioning uses cfg["congestion"] (4.5/core) as a proactive capacity-
                # deficit term distinct from reactive link-level congestion_penalty below.
                waste_penalty = 0.0
                if active_core_count > estimated_safe_cores:
                    waste_penalty = (active_core_count - estimated_safe_cores) * 3.5 * cfg["waste"]
                elif active_core_count < estimated_safe_cores:
                    # Exceeds marginal energy_reward (1.78/core) so global optimum is strictly at estimated_safe_cores
                    waste_penalty = (estimated_safe_cores - active_core_count) * 4.5 * cfg["congestion"]
            else:
                estimated_safe_cores = max(1, int(np.ceil(effective_demand_for_waste / 1100.0)))
                # Gate excess-core waste penalty on core-incident backbone link utilization
                # so unrelated intra-edge/access congestion cannot erase excess-core penalties.
                core_set = set(self.core_switches)
                backbone_utils = [
                    u for (u_node, v_node), u in self.link_utilizations.items()
                    if u_node in core_set or v_node in core_set
                ]
                backbone_max_util = max(backbone_utils) if backbone_utils else max_utilization
                waste_penalty = 0.0
                if active_core_count > estimated_safe_cores and backbone_max_util < 0.70:
                    waste_penalty = (active_core_count - estimated_safe_cores) * 3.5 * cfg["waste"]

        # Delay Penalty with SLA threshold (end-to-end, traffic-weighted, includes wake-up sync delay)
        delay_penalty = (avg_delay_ms / 2.5) * self.delay_weight * cfg["delay"]
        if avg_delay_ms > self.sla_delay_ms:
            delay_penalty += (avg_delay_ms - self.sla_delay_ms) * 6.0 * cfg["delay"]

        loss_penalty = (packet_loss_rate * 50.0) * self.loss_weight * cfg["loss"]
        congestion_penalty = (congested_links_count * 1.5 * cfg["congestion"]) if congested_links_count > 0 else 0.0

        # Route Flapping / Switching Penalty (Hysteresis) + dwell time enforcement + wake-up cost
        action_changed = self.prev_action is not None and self.current_action != self.prev_action
        switching_penalty = 0.2 * cfg["switching"] if action_changed else 0.0

        flapping_penalty = 0.0
        if action_changed:
            if self.steps_in_action < self.min_dwell_steps and not overridden:
                flapping_penalty = float(self.min_dwell_steps - self.steps_in_action) * 1.5 * cfg.get("switching", 1.0)
            self.steps_in_action = 0
            self.episode_action_changes += 1
        else:
            self.steps_in_action += 1

        # Wake-up cost: discounted by 40% if triggered proactively on rising trend BEFORE congestion;
        # penalized higher if triggered reactively AFTER congestion/loss already occurred.
        wakeup_mult = 0.5
        if trans["switch_wakeups"] > 0:
            if self.last_traffic_growth_rate > 0.08 and max_utilization < 0.75 and packet_loss_rate <= 1e-5:
                wakeup_mult = 0.30  # Proactive early wake-up discount
            elif max_utilization >= 0.85 or packet_loss_rate > 0.005:
                wakeup_mult = 0.75  # Reactive late wake-up surcharge
        wakeup_penalty = wakeup_mult * trans["switch_wakeups"] * cfg["wakeup"]
        port_wakeup_penalty = 0.05 * trans.get("port_wakeups", 0) * cfg["wakeup"]
        self.prev_action = self.current_action

        override_penalty = 0.0
        if overridden and self.override_penalty_weight > 0.0:
            override_penalty = self.override_penalty_weight * cfg.get("override", 1.0)

        reward = float(energy_reward - waste_penalty - delay_penalty - loss_penalty
                       - congestion_penalty - switching_penalty - flapping_penalty
                       - wakeup_penalty - port_wakeup_penalty - override_penalty) * self.reward_scale

        # 7. Check Episode Termination
        terminated = False
        truncated = (self.current_step >= self.max_steps_per_episode)

        # 8. Next Observation & Info
        if self.traffic_source == "real":
            diurnal = float(np.clip(total_demand_mbps / 2000.0, 0.2, 3.0))
        else:
            diurnal = self.traffic_gen.get_diurnal_factor(self.current_step)
        obs = self._build_observation(
            diurnal_factor=diurnal,
            total_demand=total_demand_mbps,
            inter_pod_count=inter_pod_count
        )
        info = self._build_info_dict(
            energy_info=power_info,
            avg_delay_ms=avg_delay_ms,
            packet_loss_rate=packet_loss_rate,
            congested_links=congested_links_count,
            max_utilization=max_utilization,
            total_demand=total_demand_mbps
        )
        sla_violation = bool(avg_delay_ms > self.sla_delay_ms or packet_loss_rate > self.sla_loss_rate)
        bl = res["bottleneck_link"]
        info.update({
            "traffic_source": self.traffic_source,
            "step_duration_s": float(self.step_duration_s),
            "p95_delay_ms": round(float(step_p95_delay_ms), 3),
            "p99_delay_ms": round(float(step_p99_delay_ms), 3),
            "offered_mbps": float(total_demand_mbps),
            "delivered_mbps": round(res["delivered_mbps"], 1),
            "delivered_mbps_raw": float(res["delivered_mbps"]),
            "lost_mbps": float(res["lost_mbps"]),
            "bottleneck_link": f"{bl[0]}->{bl[1]}" if bl else None,
            "steady_state_energy_j": float(steady_state_energy_j),
            "steady_state_energy_kwh": joules_to_kwh(steady_state_energy_j),
            "transition_energy_j": transition_energy_j,
            "transition_energy_kwh": joules_to_kwh(transition_energy_j),
            "step_energy_j": float(step_energy_j),
            "step_energy_kwh": joules_to_kwh(step_energy_j),
            "episode_steady_state_energy_kwh": joules_to_kwh(self.episode_steady_state_energy_j),
            "episode_transition_energy_kwh": joules_to_kwh(self.episode_transition_energy_j),
            "episode_energy_kwh": joules_to_kwh(self.episode_energy_j),
            "switch_wakeups": int(trans["switch_wakeups"]),
            "switch_toggles": int(toggles),
            "port_wakeups": int(trans["port_wakeups"]),
            "waking_cores": list(self.waking_cores),
            "wakeup_delay_ms": float(wakeup_delay_ms),
            "wakeup_latency_s": float(self.power_model.profile.wakeup_latency_s),
            "ospf_power_w": round(ospf_power_w, 2),
            "net_sleep_savings_w": net_sleep_savings_w,
            "net_sleep_savings_percent": net_sleep_savings_pct,
            "traffic_growth_rate": round(self.last_traffic_growth_rate, 3),
            "predicted_next_demand_mbps": self.predicted_next_demand_mbps,
            "carbon_metrics": carbon_metrics,
            "action_changed": bool(action_changed),
            "episode_switch_toggles": int(self.episode_switch_toggles),
            "episode_action_changes": int(self.episode_action_changes),
            "green_mode": self.green_mode,
            "is_link_level": getattr(self, "is_link_level", False),
            "steps_in_action": self.steps_in_action,
            "sleeping_links": [f"{u}->{v}" for (u, v) in (self.sleeping_links[self.current_action] if getattr(self, "is_link_level", False) else [])],
            "energy_model_assumptions": (
                "Analytical simulation model based on IEEE 802.3az EEE/LPI and port admin-down "
                "(12W active, 1W LPI, 0W off). Not measured or verified on physical hardware."
            ),
            "ports_active": power_info.get("ports_active", 0),
            "ports_lpi": power_info.get("ports_lpi", 0),
            "ports_off": power_info.get("ports_off", 0),
            "sla_violation": sla_violation,
            "sla_delay_ms": self.sla_delay_ms,
            "failed_links": sorted(f"{u}->{v}" for (u, v) in failed),
            "requested_action": requested_action,
            "action_overridden": bool(overridden),
            "reward_components": {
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
            },
        })
        if self.traffic_source == "real":
            info.update({
                "real_timestamp": real_info.get("timestamp", ""),
                "real_flow_count": real_info.get("flow_count", 0),
                "real_split": self.real_traffic_split,
                "real_step_index": real_info.get("step_index"),
                "real_unit": real_info.get("unit", ""),
                "real_granularity": real_info.get("granularity", ""),
                "real_sampling_interval_s": real_info.get("sampling_interval_s", 300),
            })

        return obs, reward, terminated, truncated, info

    def _build_observation(self, diurnal_factor: float, total_demand: float, inter_pod_count: int) -> np.ndarray:
        """
        Constructs a normalized 1D feature vector for RL policies.
        Encodes proactive traffic trend and switch wake-up states within [0.0, 5.0]:
          - Core switch states: 1.0 = active & warm, 0.5 = waking up (boot/sync transition), 0.0 = sleeping
          - Link utilizations: [0.0, 2.0]
          - Context [-3]: Proactive diurnal + trend lookahead factor
          - Context [-2]: Normalized current traffic demand (0..5)
          - Context [-1]: Normalized inter-pod ratio + rising growth pressure (0..2)
        """
        features: List[float] = []
        waking_set = set(getattr(self, "waking_cores", []))

        # 1. Core switch states (1.0 = active, 0.5 = waking/warming up, 0.0 = sleep)
        for c in self.core_switches:
            if not self.switch_states.get(c, False):
                features.append(0.0)
            elif c in waking_set:
                features.append(0.5)
            else:
                features.append(1.0)

        # 2. Normalized Link Utilizations
        for l in self.links:
            features.append(float(np.clip(self.link_utilizations.get(l, 0.0), 0.0, 2.0)))

        # 3. Proactive Traffic & Trend Context
        growth = float(getattr(self, "last_traffic_growth_rate", 0.0))
        proactive_diurnal = float(np.clip(diurnal_factor * (1.0 + 0.5 * max(0.0, growth)), 0.0, 5.0))
        features.append(proactive_diurnal)
        features.append(float(np.clip(total_demand / 10000.0, 0.0, 5.0)))
        features.append(float(np.clip((inter_pod_count / 16.0) + 0.35 * max(0.0, growth), 0.0, 2.0)))

        return np.array(features, dtype=np.float32)

    def _build_info_dict(
        self,
        energy_info: Dict[str, Any],
        avg_delay_ms: float,
        packet_loss_rate: float,
        congested_links: int = 0,
        max_utilization: float = 0.0,
        total_demand: float = 0.0
    ) -> Dict[str, Any]:
        """Provides full simulation state for rendering, live web UI, and evaluation."""
        return {
            "step": self.current_step,
            "action": self.current_action,
            "action_name": f"{len(self.core_actions[self.current_action])}-Core Active",
            "active_cores": self.core_actions[self.current_action],
            "total_power_w": energy_info.get("total_power_w", 0.0),
            "ospf_power_w": energy_info.get("ospf_power_w", energy_info.get("total_power_w", 0.0)),
            "max_power_w": energy_info.get("max_power_w", 0.0),
            "energy_savings_percent": energy_info.get("energy_savings_percent", 0.0),
            "net_sleep_savings_w": energy_info.get("net_sleep_savings_w", 0.0),
            "net_sleep_savings_percent": energy_info.get("net_sleep_savings_percent", 0.0),
            "active_switches": energy_info.get("active_switches", len(self.all_switches)),
            "sleeping_switches": energy_info.get("sleeping_switches", 0),
            "avg_delay_ms": round(avg_delay_ms, 2),
            "packet_loss_rate": round(packet_loss_rate, 4),
            "packet_loss_percent": round(packet_loss_rate * 100.0, 2),
            "congested_links_count": congested_links,
            "max_utilization": round(max_utilization, 3),
            "total_demand_mbps": round(total_demand, 1),
            "switch_states": dict(self.switch_states),
            "link_loads": {f"{u}->{v}": round(load, 1) for (u, v), load in self.link_loads.items()},
            "link_utilizations": {f"{u}->{v}": round(util, 3) for (u, v), util in self.link_utilizations.items()}
        }
