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

from typing import Dict, Any, List, Optional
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
