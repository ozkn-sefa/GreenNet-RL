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
    TemporalTraceSplit,
    build_alibaba_cluster_envelope,
    get_seed_ranges,
    resolve_empirical_cdf,
    split_temporal_trace,
    validate_seed_for_split,
    validate_split_name,
)
from src.env.routing_engine import FlowRoutingEngine, queue_delay_ms
from src.env.reward_engine import GreenRewardEngine
from src.config import get_config_section, load_config
from src.metrics import (
    SYNTHETIC_DEFAULT_STEP_DURATION_S,
    energy_savings_percent as compute_energy_savings_percent,
    validate_duration_s,
    watts_to_joules,
    weighted_percentile as metrics_weighted_percentile,
)

# Training episodes draw traffic seeds from [0, TRAIN_SEED_LIMIT); evaluation scripts must use
# seeds >= TRAIN_SEED_LIMIT so train/test traffic realizations never overlap.
TRAIN_SEED_LIMIT: int = int(get_config_section("environment")["train_seed_limit"])

DEFAULT_REWARD_CFG: Dict[str, float] = {
    str(k): float(v) for k, v in get_config_section("reward")["weights"].items()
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
        k: Optional[int] = None,
        topology_type: Optional[str] = None,
        link_capacity_mbps: Optional[float] = None,
        energy_weight: Optional[float] = None,
        delay_weight: Optional[float] = None,
        loss_weight: Optional[float] = None,
        congestion_threshold: Optional[float] = None,
        max_steps_per_episode: Optional[int] = None,
        training_mode: bool = False,
        step_duration_s: Optional[float] = None,
        sla_delay_ms: Optional[float] = None,
        sla_loss_rate: Optional[float] = None,
        reward_cfg: Optional[Dict[str, float]] = None,
        use_safety_filter: bool = False,
        safe_util_limit: Optional[float] = None,
        safety_headroom: Optional[float] = None,
        reward_scale: Optional[float] = None,
        traffic_source: str = "synthetic",
        real_traffic_loader: Optional[Any] = None,
        real_traffic_split: str = "train",
        real_traffic_loop: bool = False,
        green_mode: str = "switch_sleep",
        min_dwell_steps: Optional[int] = None,
        use_dynamic_headroom: bool = False,
        override_penalty_weight: Optional[float] = None,
        traffic_split: Optional[str] = None,
        hybrid_temporal_split: Optional[TemporalTraceSplit] = None,
        hybrid_empirical_cdf: Optional[EmpiricalFlowCDF] = None,
        hybrid_cdf_name: Optional[str] = None,
        hybrid_locality_config: Optional[LocalityConfig] = None,
        hybrid_profile: str = "hybrid_dc",
        hybrid_empirical_root: Optional[str] = None,
        carbon_aware_enabled: Optional[bool] = None,
        carbon_intensity_weight: Optional[float] = None,
        carbon_intensity_reference_g_per_kwh: Optional[float] = None,
    ):
        super().__init__()

        cfg = load_config()
        env_cfg = cfg["environment"]
        rew_cfg = cfg["reward"]
        saf_cfg = cfg["safety"]

        k = int(env_cfg["default_k"]) if k is None else int(k)
        topology_type = str(env_cfg["default_topology"]) if topology_type is None else str(topology_type)
        energy_weight = float(rew_cfg["energy_weight"]) if energy_weight is None else float(energy_weight)
        delay_weight = float(rew_cfg["delay_weight"]) if delay_weight is None else float(delay_weight)
        loss_weight = float(rew_cfg["loss_weight"]) if loss_weight is None else float(loss_weight)
        override_penalty_weight = (
            float(rew_cfg["override_penalty_weight"])
            if override_penalty_weight is None
            else float(override_penalty_weight)
        )
        reward_scale = float(rew_cfg["reward_scale"]) if reward_scale is None else float(reward_scale)
        congestion_threshold = (
            float(env_cfg["congestion_threshold"])
            if congestion_threshold is None
            else float(congestion_threshold)
        )
        if max_steps_per_episode is None:
            max_steps_per_episode = int(env_cfg["max_steps_per_episode"])
        sla_loss_rate = float(env_cfg["sla_loss_rate"]) if sla_loss_rate is None else float(sla_loss_rate)
        safe_util_limit = float(saf_cfg["safe_util_limit"]) if safe_util_limit is None else float(safe_util_limit)
        safety_headroom = float(saf_cfg["safety_headroom"]) if safety_headroom is None else float(safety_headroom)
        min_dwell_steps = int(env_cfg["min_dwell_steps"]) if min_dwell_steps is None else int(min_dwell_steps)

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
        self.carbon_aware_enabled = (
            bool(rew_cfg.get("carbon_aware_enabled", False))
            if carbon_aware_enabled is None
            else bool(carbon_aware_enabled)
        )
        self.carbon_intensity_weight = (
            float(rew_cfg.get("carbon_intensity_weight", 0.0))
            if carbon_intensity_weight is None
            else float(carbon_intensity_weight)
        )
        self.carbon_intensity_reference_g_per_kwh = (
            float(rew_cfg.get("carbon_intensity_reference_g_per_kwh", 400.0))
            if carbon_intensity_reference_g_per_kwh is None
            else float(carbon_intensity_reference_g_per_kwh)
        )
        self._prev_step_demands_total: Optional[float] = None

        # Real & hybrid datacenter traffic integration
        self.traffic_source = str(traffic_source).lower()
        if self.traffic_source not in {"synthetic", "real", "hybrid_dc"}:
            raise ValueError(
                f"Unsupported traffic_source '{traffic_source}'. Expected 'synthetic', 'real', or 'hybrid_dc'."
            )
        self.real_traffic_loader = real_traffic_loader
        effective_split = traffic_split if traffic_split is not None else real_traffic_split
        self.real_traffic_split = str(effective_split).lower()
        self.traffic_split = self.real_traffic_split
        self.real_traffic_loop = bool(real_traffic_loop)
        self.hybrid_temporal_split = hybrid_temporal_split
        self.hybrid_empirical_cdf = (
            hybrid_empirical_cdf
            if hybrid_empirical_cdf is not None
            else (
                resolve_empirical_cdf(hybrid_cdf_name, root_dir=hybrid_empirical_root, allow_fallback=True)
                if hybrid_cdf_name is not None
                else None
            )
        )
        self.hybrid_locality_config = hybrid_locality_config
        self.hybrid_profile = str(hybrid_profile)
        self.hybrid_empirical_root = hybrid_empirical_root
        self._builtin_hybrid_splits: Optional[Dict[str, TemporalTraceSplit]] = None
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
                sla_delay_ms = float(env_cfg["sla_delay_ms_fattree"])
            else:  # WAN: 1.5x mean shortest-path propagation + 2 ms queueing budget
                hs = self.topology.hosts
                lens = []
                for s in hs:
                    for d in hs:
                        if s != d:
                            lens.append(nx.shortest_path_length(self.topology.graph, s, d, weight="delay"))
                sla_delay_ms = 1.5 * float(np.mean(lens)) + 2.0
        self.sla_delay_ms = float(sla_delay_ms)

        # Modular routing and reward engines (CC-01 / CC-06)
        self.routing_engine = FlowRoutingEngine(
            links=self.links,
            edge_lookup=self._edge_lookup,
            prop_delay_ms=self._prop_delay_ms,
            link_capacity_mbps=self.link_capacity_mbps,
            congestion_threshold=self.congestion_threshold,
            paths_resolver=self._paths_for,
        )
        self.reward_engine = GreenRewardEngine(
            reward_cfg=self.reward_cfg,
            reward_scale=self.reward_scale,
            energy_weight=self.energy_weight,
            delay_weight=self.delay_weight,
            loss_weight=self.loss_weight,
            sla_delay_ms=self.sla_delay_ms,
            min_dwell_steps=self.min_dwell_steps,
            override_penalty_weight=self.override_penalty_weight,
            carbon_aware_enabled=self.carbon_aware_enabled,
            carbon_intensity_weight=self.carbon_intensity_weight,
            carbon_intensity_reference_g_per_kwh=self.carbon_intensity_reference_g_per_kwh,
        )

        # Build topology-aware graduated core action sets (or link-level sleep sets for WAN)
        num_cores = len(self.core_switches)
        self.is_link_level = (self.green_mode == "link_level")
        self.sleeping_links: List[List[Tuple[str, str]]] = [[] for _ in range(8)]

        if self.is_link_level and "nsfnet" in self.topology_type.lower():
            # Dedicated NSFNET Link/Port Energy Optimization (all 14 routers remain ON for 100% reachability)
            self.sleeping_links = [
                [self._canon(('sea', 'sfo')), self._canon(('pit', 'ith')), self._canon(('atl', 'prn'))],  # Act 0: 3 links sleep
                [self._canon(('sea', 'sfo')), self._canon(('pit', 'ith'))],                               # Act 1: 2 links sleep
                [self._canon(('pit', 'ith')), self._canon(('atl', 'prn'))],                               # Act 2: 2 links sleep
                [self._canon(('atl', 'prn'))],                                                            # Act 3: 1 link sleep
                [self._canon(('pit', 'ith'))],                                                            # Act 4: 1 link sleep
                [self._canon(('sea', 'sfo'))],                                                            # Act 5: 1 link sleep
                [],                                                                                       # Act 6: 0 links sleep (EEE/LPI)
                [],                                                                                       # Act 7: 0 links sleep (OSPF)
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
        return queue_delay_ms(util)

    def _route_demands(
        self,
        demands: List[FlowDemand],
        action: int,
        failed: FrozenSet[Tuple[str, str]],
        scale: float = 1.0,
    ) -> Dict[str, Any]:
        """Pure routing/QoS evaluation delegated to ``FlowRoutingEngine`` (CC-01)."""
        self.routing_engine.link_capacity_mbps = float(self.link_capacity_mbps)
        self.routing_engine.congestion_threshold = float(self.congestion_threshold)
        return self.routing_engine.route_demands(demands, action, failed, scale=scale)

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
        # Use only the last observed link failures (_failed_now) at decision time (strictly causal; no future failure leakage).
        failed = frozenset(getattr(self, "_failed_now", frozenset()))
        return [self._route_demands(self.active_demands, a, failed, scale=h) for a in range(len(self.core_actions))]

    def _explain_override_reason(self, requested_action: int, mask: np.ndarray, outcomes: List[Optional[Dict[str, Any]]]) -> str:
        """Return a deterministic reason why `requested_action` was overridden by the safety filter."""
        if not self.active_demands:
            return "no_telemetry_fallback"
        o = outcomes[requested_action] if 0 <= requested_action < len(outcomes) else None
        if o is None:
            return "no_telemetry_fallback"
        reasons: List[str] = []
        if o["lost_mbps"] > 1e-9:
            reasons.append("predicted_loss")
        if o["max_utilization"] > self.safe_util_limit:
            reasons.append("utilization_exceeded")
        if o["avg_delay_ms"] > self.sla_delay_ms:
            reasons.append("sla_delay_exceeded")
        return "+".join(reasons) if reasons else "safety_mask_rejected"

    def evaluate_safety_decision(self, action: int) -> Tuple[int, bool, Optional[str], List[bool]]:
        """Evaluate causal safety mask at decision time; returns (applied_action, overridden, reason, mask)."""
        action = int(action)
        outcomes = self.predict_action_outcomes()
        n = len(self.core_actions)
        mask = np.zeros(n, dtype=bool)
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

        mask_list = [bool(x) for x in mask]
        if mask[action]:
            return action, False, None, mask_list

        reason = self._explain_override_reason(action, mask, outcomes)
        if getattr(self, "is_link_level", False):
            allowed = [a for a in range(len(mask)) if mask[a]]
            higher = [a for a in allowed if a >= action]
            pool = higher if higher else allowed
            best = min(pool) if pool else self.full_action
            return int(best), True, reason, mask_list

        requested_cores = len(self.core_actions[action])
        max_cores = len(self.core_actions[self.full_action])
        if requested_cores >= max_cores:
            return self.full_action, False, None, mask_list

        allowed = [a for a in range(len(mask)) if mask[a]]
        if not allowed:
            return self.full_action, True, reason, mask_list

        bigger = [a for a in allowed if len(self.core_actions[a]) >= requested_cores]
        if bigger:
            best = min(bigger, key=lambda a: (len(self.core_actions[a]), a))
        else:
            best = max(allowed, key=lambda a: (len(self.core_actions[a]), a))
        return int(best), True, reason, mask_list

    def action_mask(self) -> np.ndarray:
        """
        Boolean mask of SLA-safe actions (True = allowed), predicted on the last telemetry
        (observed demands scaled by `safety_headroom`). Safe means: no unroutable/lost traffic,
        max link utilization <= safe_util_limit and delay within SLA.
        With no telemetry yet or no safe action, only the full-capacity action(s) are allowed.
        """
        _, _, _, mask_list = self.evaluate_safety_decision(self.full_action)
        return np.array(mask_list, dtype=bool)

    def safe_action(self, action: int) -> Tuple[int, bool]:
        """Returns (safe_action, overridden). Unsafe requests become the lowest-power allowed action
        with at least as many active cores/links as requested (else the lowest-power allowed action)."""
        applied, overridden, _, _ = self.evaluate_safety_decision(action)
        return applied, overridden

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
        """Legacy SNDlib Abilene real traffic loader has been purged (BLOCKER-4 closed)."""
        if self.real_traffic_loader is None:
            raise ValueError(
                "Legacy SNDlib Abilene 'real' traffic loader has been purged (BLOCKER-4 closed). "
                "Provide a custom real_traffic_loader or use traffic_source='synthetic'."
            )
        self.real_source = self.real_traffic_loader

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
            self.traffic_split = self.real_traffic_split

        if self.traffic_source == "real":
            # Strictly use real traffic data with validated split boundaries and continuity
            if self.real_source is None or self.real_source.split != self.real_traffic_split:
                self._init_real_traffic_source(split=self.real_traffic_split, start_step=0)
            self._sync_and_validate_step_duration()
            start_step = self._select_real_episode_start(options)
            self.real_source.reset(start_step=start_step, window_length=self.max_steps_per_episode)
        elif self.traffic_source == "hybrid_dc":
            self._sync_and_validate_step_duration()
            active_split_name = (
                self.hybrid_temporal_split.split_name
                if self.hybrid_temporal_split is not None and "split" not in options
                else validate_split_name(self.real_traffic_split)
            )
            active_temporal_split = self.hybrid_temporal_split
            if active_temporal_split is None or active_temporal_split.split_name != active_split_name:
                if self._builtin_hybrid_splits is None:
                    self._builtin_hybrid_splits = split_temporal_trace(build_alibaba_cluster_envelope())
                active_temporal_split = self._builtin_hybrid_splits[active_split_name]

            lo_seed, hi_seed = get_seed_ranges()[active_split_name]
            if seed is not None:
                traffic_seed = validate_seed_for_split(int(seed), active_split_name)
                self._eval_seed = traffic_seed
            else:
                traffic_seed = int(self.np_random.integers(lo_seed, hi_seed))

            if "step" in options:
                t_start = int(options["step"])
            elif self.training_mode:
                max_start = max(1, active_temporal_split.length - self.max_steps_per_episode + 1)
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
                temporal_split=active_temporal_split,
                locality_config=self.hybrid_locality_config,
                split=active_split_name,
                enforce_split_seed=True,
                empirical_data_root=self.hybrid_empirical_root,
                allow_cdf_fallback=True,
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
            "carbon_multiplier": 1.0,
            "net_reward": 0.0,
        }
        info["carbon_multiplier"] = 1.0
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
        # Evaluate causal safety decision at decision time (before incrementing current_step)
        requested_action = int(action)
        overridden = False
        override_reason: Optional[str] = None
        if self.use_safety_filter:
            action, overridden, override_reason, feasibility_mask = self.evaluate_safety_decision(requested_action)
        else:
            feasibility_mask = [bool(x) for x in self.action_mask()]
        self.current_step += 1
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
        elif self.traffic_source == "hybrid_dc":
            # Strict causal backward slope (RL-05): never peek at future trace bucket t+1.
            curr_diurnal = self.traffic_gen.get_diurnal_factor(self.current_step)
            prev_diurnal = (
                self.traffic_gen.get_diurnal_factor(self.current_step - 1)
                if self.current_step > 1
                else curr_diurnal
            )
            diurnal_slope = (curr_diurnal - prev_diurnal) / max(0.2, prev_diurnal)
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

        # 6. Multi-Objective Reward delegated to ``GreenRewardEngine`` (CC-01)
        action_changed = self.prev_action is not None and self.current_action != self.prev_action
        steps_before_change = self.steps_in_action
        if action_changed:
            self.steps_in_action = 0
            self.episode_action_changes += 1
        else:
            self.steps_in_action += 1

        self.reward_engine.reward_cfg = dict(self.reward_cfg)
        self.reward_engine.reward_scale = float(self.reward_scale)
        self.reward_engine.override_penalty_weight = float(self.override_penalty_weight)
        self.reward_engine.carbon_aware_enabled = bool(self.carbon_aware_enabled)
        self.reward_engine.carbon_intensity_weight = float(self.carbon_intensity_weight)
        self.reward_engine.carbon_intensity_reference_g_per_kwh = float(self.carbon_intensity_reference_g_per_kwh)
        step_carbon_intensity = float(
            carbon_metrics.get("carbon_intensity_g_kwh", self.carbon_intensity_reference_g_per_kwh)
        )
        total_backbone_links = max(1.0, float(len(self.sleeping_links[0]) if self.sleeping_links[0] else len(self.links)))
        reward, reward_components = self.reward_engine.compute(
            is_link_level=bool(getattr(self, "is_link_level", False)),
            sleeping_links_now_count=len(sleep_now),
            total_backbone_links=total_backbone_links,
            active_core_count=len(self.core_actions[self.current_action]),
            total_core_count=float(len(self.core_switches)),
            core_switches=self.core_switches,
            link_utilizations=self.link_utilizations,
            total_demand_mbps=total_demand_mbps,
            predicted_next_demand_mbps=self.predicted_next_demand_mbps,
            prev_step_demands_total=self._prev_step_demands_total,
            avg_delay_ms=avg_delay_ms,
            packet_loss_rate=packet_loss_rate,
            max_utilization=max_utilization,
            congested_links_count=congested_links_count,
            action_changed=action_changed,
            steps_in_action=steps_before_change,
            overridden=overridden,
            switch_wakeups=int(trans["switch_wakeups"]),
            port_wakeups=int(trans.get("port_wakeups", 0)),
            traffic_growth_rate=self.last_traffic_growth_rate,
            carbon_intensity_g_per_kwh=step_carbon_intensity,
        )
        self.prev_action = self.current_action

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
            "carbon_multiplier": float(reward_components["carbon_multiplier"]),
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
            "override_reason": override_reason,
            "feasibility_mask": feasibility_mask,
            "reward_components": reward_components,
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
