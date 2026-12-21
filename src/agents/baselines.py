"""
Baseline Algorithms for Energy-Aware Data Center Routing Benchmark.
1. OSPF / All-Active (Always keeps every core active - 0% core power savings).
2. Static Time-of-Day Green Heuristic (Rule-based scheduler based on diurnal cycles).
3. Dynamic Threshold-Based Heuristic (Expands cores based on instantaneous traffic load).

Action indices MUST match `GreenNetworkEnv.core_actions` (k=4 table):
    0,1 -> 1 core | 2,3 -> 2 cores | 4,5 -> 3 cores | 6,7 -> all 4 cores
When an `env` is given, the baselines resolve actions from `env.core_actions` by core fraction,
so they stay consistent on k=6 / NSFNET tables too.
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np

# Core fraction (of all cores) targeted by each logical level
_LEVEL_FRACTION = {1: 0.25, 2: 0.5, 3: 0.75, 4: 1.0}
# k=4 table (identical to GreenNetworkEnv for num_cores == 4)
_K4_ACTIONS = {1: 0, 2: 2, 3: 4, 4: 7}


def resolve_action(env: Optional[Any], level: int) -> int:
    """Maps logical level (1=lowest capacity .. 4=full capacity) to an action index valid for `env`.

    Supports both core-sleep environments (by active core count) and link-level environments
    (by active non-sleeping link count, CC-05).
    """
    if env is None or not hasattr(env, "core_actions"):
        return _K4_ACTIONS[level]
    n_actions = len(env.core_actions)
    if level >= 4:
        return int(getattr(env, "full_action", n_actions - 1))

    if getattr(env, "is_link_level", False) and hasattr(env, "sleeping_links"):
        # Rank actions from most sleeping links (lowest capacity) to fewest sleeping links (highest capacity)
        ranked = sorted(range(n_actions), key=lambda a: (-len(env.sleeping_links[a]), a))
        idx = int(round((_LEVEL_FRACTION[level] - 0.25) / 0.75 * (n_actions - 1)))
        idx = max(0, min(n_actions - 1, idx))
        return int(ranked[idx])

    num_cores = len(env.core_switches)
    target = max(1, int(round(_LEVEL_FRACTION[level] * num_cores)))
    best = min(range(n_actions), key=lambda a: (abs(len(env.core_actions[a]) - target), a))
    return int(best)


class OSPFBaselineAgent:
    """
    Standard legacy routing agent (Dijkstra / OSPF / ECMP oblivious).
    Always keeps all core switches powered on (Action 7).
    """

    def __init__(self, env: Optional[Any] = None):
        self.name = "OSPF / ECMP (All Active)"
        self.action = resolve_action(env, 4)

    def predict(self, observation: np.ndarray, deterministic: bool = True) -> int:
        return self.action


class StaticHeuristicAgent:
    """
    Heuristic rule-based agent mimicking standard cron/diurnal scheduling:
    - Off-peak (diurnal factor < 0.6): 1 Core
    - Normal (0.6 <= diurnal factor < 1.0): 2 Cores
    - Peak (diurnal factor >= 1.0): all Cores
    """

    def __init__(self, env: Optional[Any] = None):
        self.name = "Static Diurnal Heuristic"
        self.a_low = resolve_action(env, 1)
        self.a_mid = resolve_action(env, 2)
        self.a_high = resolve_action(env, 4)

    def predict(self, observation: np.ndarray, deterministic: bool = True) -> int:
        # Feature index: diurnal factor is at [-3]
        diurnal_factor = round(float(observation[-3]), 5)

        if diurnal_factor < 0.6:
            return self.a_low
        elif diurnal_factor < 1.0:
            return self.a_mid
        else:
            return self.a_high


class ThresholdLoadAgent:
    """
    Reactive threshold agent: adjusts active capacity based on observed normalized traffic demand
    using configured ``low_thresh``, midpoint, and ``high_thresh`` boundaries (CC-05).
    """

    def __init__(self, low_thresh: float = 0.15, high_thresh: float = 0.55, env: Optional[Any] = None):
        if low_thresh < 0.0 or high_thresh <= low_thresh:
            raise ValueError(
                f"ThresholdLoadAgent requires 0 <= low_thresh < high_thresh, got ({low_thresh}, {high_thresh})."
            )
        self.name = "Load-Threshold Reactive"
        self.low_thresh = round(float(low_thresh), 5)
        self.high_thresh = round(float(high_thresh), 5)
        self.mid_thresh = round(0.5 * (self.low_thresh + self.high_thresh), 5)
        self.actions = [resolve_action(env, lv) for lv in (1, 2, 3, 4)]

    def predict(self, observation: np.ndarray, deterministic: bool = True) -> int:
        # observation[-2] is normalized total demand (demand / 10000.0)
        norm_demand = round(float(observation[-2]), 5)

        if norm_demand < self.low_thresh:
            return self.actions[0]  # Lowest capacity
        elif norm_demand < self.mid_thresh:
            return self.actions[1]  # Low-mid capacity
        elif norm_demand < self.high_thresh:
            return self.actions[2]  # Mid-high capacity
        else:
            return self.actions[3]  # Full capacity


class ElasticTreeGreedyAgent:
    """
    Causal literature baseline faithful to Heller et al., NSDI 2010
    (*ElasticTree: Saving Energy in Data Center Networks*, Greedy Bin-Packing).

    Selects the minimum number of active core switches whose aggregate core-link
    capacity satisfies the recently observed (``t-1``) traffic utilization under
    a configurable target utilization ceiling and safety headroom margin, with
    asymmetric hysteresis and minimum dwell protection against rapid flapping:

    - **Strictly causal:** Uses only the observation vector passed to ``predict()``
      (prior-step core states, link utilizations, and demand telemetry). Never
      reads future demand matrices or environment internals beyond static topology
      metadata collected at initialization.
    - **Immediate scale-up:** Whenever observed load or peak link utilization
      exceeds the target ceiling, required cores are woken immediately (0 dwell).
    - **Protected scale-down:** Cores are put to sleep only after ``min_dwell_steps``
      consecutive steps and only when predicted utilization at the smaller core
      count stays below ``target_utilization - hysteresis_margin``.
    """

    def __init__(
        self,
        env: Optional[Any] = None,
        target_utilization: float = 0.75,
        headroom_factor: float = 1.15,
        min_dwell_steps: int = 2,
        hysteresis_margin: float = 0.08,
        ema_alpha: float = 0.60,
    ) -> None:
        if not (0.10 <= float(target_utilization) <= 0.99):
            raise ValueError(
                f"target_utilization must be in [0.10, 0.99], got {target_utilization}."
            )
        if float(headroom_factor) < 1.0:
            raise ValueError(
                f"headroom_factor must be >= 1.0, got {headroom_factor}."
            )
        if int(min_dwell_steps) < 0:
            raise ValueError(
                f"min_dwell_steps must be >= 0, got {min_dwell_steps}."
            )
        if not (0.0 <= float(hysteresis_margin) < float(target_utilization)):
            raise ValueError(
                f"hysteresis_margin must be in [0, target_utilization), got {hysteresis_margin}."
            )
        if not (0.0 < float(ema_alpha) <= 1.0):
            raise ValueError(f"ema_alpha must be in (0, 1], got {ema_alpha}.")

        self.name = "ElasticTree-Greedy (NSDI'10)"
        self.target_utilization = float(target_utilization)
        self.headroom_factor = float(headroom_factor)
        self.min_dwell_steps = int(min_dwell_steps)
        self.hysteresis_margin = float(hysteresis_margin)
        self.ema_alpha = float(ema_alpha)

        # Static topology layout extracted once (no dynamic future state references).
        if env is not None and hasattr(env, "core_switches") and hasattr(env, "core_actions") and hasattr(env, "links"):
            core_switches = list(env.core_switches)
            core_actions = [list(a) for a in env.core_actions]
            links = list(env.links)
            self._n_cores = len(core_switches)
            core_set = set(core_switches)
            self._core_link_idx: List[int] = [
                i for i, (u, v) in enumerate(links) if u in core_set or v in core_set
            ]
            links_of_core = {
                c: sum(1 for (u, v) in links if c in (u, v)) for c in core_switches
            }
            # Map each achievable active-core count to its canonical minimal-index action and link capacity.
            count_to_action: Dict[int, Tuple[int, int]] = {}
            for act_idx, cores in enumerate(core_actions):
                cnt = max(1, len(cores))
                cap_links = max(1, sum(links_of_core.get(c, 1) for c in cores))
                if cnt not in count_to_action:
                    count_to_action[cnt] = (int(act_idx), int(cap_links))
            self._levels: List[Tuple[int, int, int]] = [
                (cnt, act_idx, cap_links)
                for cnt, (act_idx, cap_links) in sorted(count_to_action.items())
            ]
            self._full_action = int(getattr(env, "full_action", len(core_actions) - 1))
        else:
            # Default Fat-Tree k=4 topology metadata (4 cores, 4 links per core).
            self._n_cores = 4
            self._core_link_idx = list(range(16))
            self._levels = [
                (1, _K4_ACTIONS[1], 4),
                (2, _K4_ACTIONS[2], 8),
                (3, _K4_ACTIONS[3], 12),
                (4, _K4_ACTIONS[4], 16),
            ]
            self._full_action = _K4_ACTIONS[4]

        self._current_level_idx: int = len(self._levels) - 1
        self._dwell_counter: int = 0
        self._ema_core_load: Optional[float] = None

    def reset(self) -> None:
        """Resets causal hysteresis and dwell state at the start of an episode."""
        self._current_level_idx = len(self._levels) - 1
        self._dwell_counter = 0
        self._ema_core_load = None

    def _estimate_core_load(self, observation: np.ndarray) -> Tuple[float, float]:
        """Extracts causal core-link load (in link-capacity units) and peak link utilization."""
        obs = np.asarray(observation, dtype=np.float64).ravel()
        if len(obs) <= self._n_cores + 3:
            norm_demand = float(obs[-2]) if len(obs) >= 2 else 0.0
            # Fallback estimate when link slice is unavailable: norm_demand * 10 Gbps / 1 Gbps per link.
            est_load = max(0.0, norm_demand * 10.0)
            return est_load, 0.0

        link_utils = np.maximum(0.0, obs[self._n_cores : -3])
        valid_idx = [i for i in self._core_link_idx if i < len(link_utils)]
        if valid_idx:
            core_utils = link_utils[valid_idx]
        else:
            core_utils = link_utils

        total_core_load = float(np.sum(core_utils))
        peak_link_util = float(np.max(link_utils)) if len(link_utils) > 0 else 0.0
        return total_core_load, peak_link_util

    def _predicted_util_for_level(self, level_idx: int, load_units: float) -> float:
        _, _, cap_links = self._levels[level_idx]
        return float(self.headroom_factor * load_units / max(1, cap_links))

    def predict(self, observation: np.ndarray, deterministic: bool = True) -> int:
        """Selects minimum active core set satisfying target utilization with hysteresis."""
        inst_load, peak_util = self._estimate_core_load(observation)

        # Causal exponential smoothing: immediate upward tracking, damped downward decay.
        if self._ema_core_load is None:
            self._ema_core_load = inst_load
        else:
            self._ema_core_load = (
                self.ema_alpha * inst_load + (1.0 - self.ema_alpha) * self._ema_core_load
            )

        effective_up_load = max(inst_load, self._ema_core_load)
        effective_down_load = self._ema_core_load

        # 1. Determine minimum feasible level under greedy bin-packing ceiling.
        req_idx = len(self._levels) - 1
        for idx in range(len(self._levels)):
            if self._predicted_util_for_level(idx, effective_up_load) <= self.target_utilization:
                req_idx = idx
                break

        # If any observed link exceeded target_utilization on the prior step, expand proactively.
        if peak_util > self.target_utilization and req_idx <= self._current_level_idx:
            req_idx = min(len(self._levels) - 1, self._current_level_idx + 1)

        # 2. Asymmetric hysteresis & dwell protection.
        if req_idx > self._current_level_idx:
            # Immediate scale-up to protect SLA.
            self._current_level_idx = req_idx
            self._dwell_counter = 0
        elif req_idx < self._current_level_idx:
            scale_down_ceiling = max(0.05, self.target_utilization - self.hysteresis_margin)
            can_step_down = (
                self._dwell_counter >= self.min_dwell_steps
                and self._predicted_util_for_level(req_idx, effective_down_load) <= scale_down_ceiling
            )
            if can_step_down:
                self._current_level_idx = req_idx
                self._dwell_counter = 0
            else:
                self._dwell_counter += 1
        else:
            self._dwell_counter += 1

        return int(self._levels[self._current_level_idx][1])
