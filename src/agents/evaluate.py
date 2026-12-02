"""
Evaluation and Benchmark Engine comparing OSPF, Heuristics, and RL Agents.
Generates comprehensive comparative performance metrics for academic reporting.
"""

from typing import Dict, List, Any, Optional, Sequence
import numpy as np
import pandas as pd
try:
    from scipy import stats as sp_stats
except ImportError:
    sp_stats = None

from src.env.green_network_env import GreenNetworkEnv
from src.agents.baselines import OSPFBaselineAgent, StaticHeuristicAgent, ThresholdLoadAgent
from src.metrics import (
    DEFAULT_CARBON_INTENSITY_KG_PER_KWH,
    EpisodeMetricsAccumulator,
    carbon_savings_kg,
    energy_savings_percent,
)


def evaluate_agent(
    agent: Any,
    env: GreenNetworkEnv,
    num_steps: int = 120,
    seed: int = 42,
    options: Optional[Dict[str, Any]] = None,
    include_timeseries: bool = True,
    baseline_energy_kwh: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Runs an evaluation run over a fixed seed and traffic schedule.
    Uses the unified metrics engine (``EpisodeMetricsAccumulator``) for consistent
    energy (steady-state + transition), traffic-weighted delay/P95/P99,
    traffic-weighted packet loss, signed energy savings, and carbon emissions.
    `options` is forwarded to env.reset (intensity, profile, burst, failures).
    """
    obs, info = env.reset(seed=seed, options=options)

    ci_kg_per_kwh = float(env.power_model.profile.base_carbon_intensity_g_per_kwh) / 1000.0
    accumulator = EpisodeMetricsAccumulator(
        step_duration_s=env.step_duration_s,
        carbon_intensity_kg_per_kwh=ci_kg_per_kwh,
    )
    records = []

    for step in range(num_steps):
        action = agent.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        accumulator.record_step(
            power_w=info["total_power_w"],
            transition_energy_j=info["transition_energy_j"],
            offered_mbps=info.get("offered_mbps", info["total_demand_mbps"]),
            delivered_mbps=info.get("delivered_mbps_raw", info["delivered_mbps"]),
            dropped_mbps=info.get("lost_mbps", 0.0),
            flow_delays_ms=env.last_flow_delays,
            flow_weights_mbps=env.last_flow_weights,
            step_avg_delay_ms=info["avg_delay_ms"],
            sla_violation=bool(info["sla_violation"]),
            congested_links=int(info["congested_links_count"]),
            reward=float(reward),
            duration_s=float(info.get("step_duration_s", env.step_duration_s)),
        )

        records.append({
            "step": step,
            "step_duration_s": float(info.get("step_duration_s", env.step_duration_s)),
            "power_w": info["total_power_w"],
            "savings_percent": info["energy_savings_percent"],
            "avg_delay_ms": info["avg_delay_ms"],
            "p95_delay_ms": info["p95_delay_ms"],
            "p99_delay_ms": info["p99_delay_ms"],
            "packet_loss_percent": info["packet_loss_percent"],
            "congested_links": info["congested_links_count"],
            "active_cores_count": len(info["active_cores"]),
            "steady_state_energy_j": info["steady_state_energy_j"],
            "transition_energy_j": info["transition_energy_j"],
            "step_energy_j": info["step_energy_j"],
            "switch_toggles": info["switch_toggles"],
            "action_changed": info["action_changed"],
            "sla_violation": info["sla_violation"],
            "reward": reward
        })

        if terminated or truncated:
            break

    df = pd.DataFrame(records)
    unified = accumulator.summarize(baseline_energy_kwh=baseline_energy_kwh)

    summary = {
        "steps": unified["steps"],
        "step_duration_s": unified["step_duration_s"],
        "total_duration_s": unified["total_duration_s"],
        "mean_power_w": unified["mean_power_w"],
        "effective_mean_power_w": unified["effective_mean_power_w"],
        "mean_savings_percent": round(float(df["savings_percent"].mean()), 2) if not df.empty else None,
        "mean_delay_ms": unified["weighted_mean_delay_ms"],
        "weighted_mean_delay_ms": unified["weighted_mean_delay_ms"],
        "max_delay_ms": unified["max_delay_ms"],
        "p95_delay_ms": unified["p95_delay_ms"],
        "p99_delay_ms": unified["p99_delay_ms"],
        "packet_loss_rate": unified["packet_loss_rate"],
        "mean_packet_loss_percent": unified["packet_loss_percent"],
        "offered_traffic_mbit": unified["offered_traffic_mbit"],
        "delivered_traffic_mbit": unified["delivered_traffic_mbit"],
        "dropped_traffic_mbit": unified["dropped_traffic_mbit"],
        "steady_state_energy_kwh": unified["steady_state_energy_kwh"],
        "transition_energy_kwh": unified["transition_energy_kwh"],
        "total_energy_kwh": unified["total_energy_kwh"],
        "carbon_intensity_kg_per_kwh": unified["carbon_intensity_kg_per_kwh"],
        "carbon_emitted_kg": unified["carbon_emitted_kg"],
        "energy_savings_percent": unified["energy_savings_percent"],
        "carbon_savings_kg": unified["carbon_savings_kg"],
        "switch_toggles": int(info["episode_switch_toggles"]),
        "action_changes": int(info["episode_action_changes"]),
        "sla_violation_rate": unified["sla_violation_rate"],
        "total_congested_events": unified["total_congested_events"],
        "cumulative_reward": unified["cumulative_reward"],
    }
    if include_timeseries:
        summary["timeseries"] = records
    return summary


def mean_std_ci(values: Sequence[float], confidence: float = 0.95) -> Dict[str, float]:
    """Mean, sample std (ddof=1) and two-sided Student-t confidence interval over independent seeds."""
    a = np.asarray(values, dtype=float)
    n = a.size
    mean = float(a.mean()) if n else float("nan")
    if n < 2:
        return {"n": n, "mean": mean, "std": 0.0, "ci_low": mean, "ci_high": mean}
    std = float(a.std(ddof=1))
    if sp_stats is not None:
        half = float(sp_stats.t.ppf(0.5 + confidence / 2.0, df=n - 1) * std / np.sqrt(n))
    else:
        # Two-sided 95% Student-t critical values for df = 1..30 (exact fallback when scipy is absent)
        t_table_95 = {
            1: 12.7062047, 2: 4.3026527, 3: 3.1824463, 4: 2.7764451, 5: 2.5705818,
            6: 2.4469119, 7: 2.3646243, 8: 2.3060041, 9: 2.2621572, 10: 2.2281389,
            11: 2.2009852, 12: 2.1788128, 13: 2.1603687, 14: 2.1447867, 15: 2.1314495,
            16: 2.1199053, 17: 2.1098156, 18: 2.1009220, 19: 2.0930241, 20: 2.0859634,
            25: 2.0595386, 30: 2.0422725,
        }
        t_crit = t_table_95.get(n - 1, 1.959964) if abs(confidence - 0.95) < 1e-3 else 1.959964
        half = float(t_crit * std / np.sqrt(n))
    return {"n": n, "mean": mean, "std": std, "ci_low": mean - half, "ci_high": mean + half}


def run_full_benchmark(rl_agent: Any, num_steps: int = 120, seed: int = 100) -> Dict[str, Any]:
    """
    Runs side-by-side benchmark comparing:
    1. OSPF / ECMP (All Active)
    2. Static Diurnal Heuristic
    3. Load-Threshold Reactive
    4. Green RL Agent (PPO)
    """
    env = GreenNetworkEnv(max_steps_per_episode=num_steps)

    agents = {
        "OSPF / ECMP (Baseline)": OSPFBaselineAgent(env=env),
        "Static Heuristic": StaticHeuristicAgent(env=env),
        "Load-Threshold Reactive": ThresholdLoadAgent(env=env),
        "Green RL Agent (Ours)": rl_agent
    }

    results: Dict[str, Any] = {}
    baseline_energy_kwh: Optional[float] = None
    for name, agent in agents.items():
        print(f"[*] Running benchmark for: {name}...")
        res = evaluate_agent(
            agent,
            env,
            num_steps=num_steps,
            seed=seed,
            baseline_energy_kwh=baseline_energy_kwh,
        )
        if baseline_energy_kwh is None:
            baseline_energy_kwh = res["total_energy_kwh"]
            res["energy_savings_percent"] = 0.0
            res["carbon_savings_kg"] = 0.0
        results[name] = res

    return results
