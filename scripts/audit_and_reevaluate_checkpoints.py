"""
Audit and Re-Evaluation of Fat-Tree k=4 100K Pilot Checkpoints.
Re-evaluates Step 20k, 50k, 90k, and 100k checkpoints alongside baselines:
  - Raw PPO (no filter)
  - PPO + SafeFilter
  - OSPF (All Active)
  - Static Heuristic
  - Threshold Load
across:
  - Controllable Regimes: Low (0.5x), Medium (1.1x)
  - Overload Regimes: High (1.85x), Burst (2.5x stress test)
Records offered load, carried load, dropped load, absolute QoS, and degradation vs OSPF.
"""

import json
import os
import sys
import numpy as np
import torch
from typing import Dict, Any, List, Optional

from stable_baselines3 import PPO

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.env.green_network_env import GreenNetworkEnv
from src.agents.baselines import OSPFBaselineAgent, StaticHeuristicAgent, ThresholdLoadAgent
from src.metrics import EpisodeMetricsAccumulator

REGIMES = [
    {"name": "Low", "intensity": 0.50, "profile": "diurnal", "burst": False, "seed": 60001, "steps": 50, "type": "Controllable"},
    {"name": "Medium", "intensity": 1.10, "profile": "diurnal", "burst": False, "seed": 60002, "steps": 50, "type": "Controllable"},
    {"name": "High", "intensity": 1.85, "profile": "datacenter_pareto", "burst": False, "seed": 60003, "steps": 50, "type": "Boundary Overload"},
    {"name": "Burst", "intensity": 2.50, "profile": "flash_crowd", "burst": True, "seed": 60004, "steps": 50, "type": "Extreme Stress Test"},
]

CHECKPOINTS = [20000, 50000, 90000, 100000]


def evaluate_agent_on_regime(
    agent: Any,
    regime: Dict[str, Any],
    use_filter: bool = True,
    is_raw_ppo: bool = False,
    vec_normalize_path: Optional[str] = None,
) -> Dict[str, Any]:
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    env = GreenNetworkEnv(
        topology_type="fattree_k4",
        k=4,
        max_steps_per_episode=regime["steps"] + 10,
        training_mode=False,
        traffic_source="synthetic",
        use_safety_filter=use_filter,
    )

    vec_norm = None
    if vec_normalize_path and os.path.exists(vec_normalize_path):
        eval_venv = DummyVecEnv([lambda: env])
        vec_norm = VecNormalize.load(vec_normalize_path, eval_venv)
        vec_norm.training = False
        vec_norm.norm_reward = False

    obs, info = env.reset(seed=regime["seed"], options={
        "intensity": regime["intensity"],
        "profile": regime["profile"],
        "burst": regime["burst"],
    })

    ci_kg_per_kwh = float(env.power_model.profile.base_carbon_intensity_g_per_kwh) / 1000.0
    accumulator = EpisodeMetricsAccumulator(
        step_duration_s=env.step_duration_s,
        carbon_intensity_kg_per_kwh=ci_kg_per_kwh,
    )
    offered_loads = []
    carried_loads = []
    dropped_loads = []
    max_utils = []
    raw_actions = []
    applied_actions = []
    overrides = 0

    for _ in range(regime["steps"]):
        policy_obs = vec_norm.normalize_obs(obs) if vec_norm is not None else obs
        if hasattr(agent, "predict"):
            act = agent.predict(policy_obs, deterministic=True)
            if isinstance(act, tuple):
                raw_act = int(act[0])
            elif isinstance(act, np.ndarray):
                raw_act = int(act.item())
            else:
                raw_act = int(act)
        else:
            raw_act = 7

        raw_actions.append(raw_act)

        # In raw mode, safe filter is off; in filtered mode, safe filter runs
        obs, reward, term, trunc, s_info = env.step(raw_act)

        applied_act = int(env.current_action)
        applied_actions.append(applied_act)
        is_overridden = bool(s_info.get("action_overridden", applied_act != raw_act))
        if is_overridden:
            overrides += 1

        dem = float(s_info.get("offered_mbps", s_info["total_demand_mbps"]))
        deliv = float(s_info.get("delivered_mbps_raw", s_info["delivered_mbps"]))
        dropped = float(s_info.get("lost_mbps", max(0.0, dem - deliv)))
        offered_loads.append(dem)
        carried_loads.append(deliv)
        dropped_loads.append(dropped)
        max_utils.append(s_info["max_utilization"])

        accumulator.record_step(
            power_w=float(s_info["total_power_w"]),
            transition_energy_j=float(s_info.get("transition_energy_j", 0.0)),
            offered_mbps=dem,
            delivered_mbps=deliv,
            dropped_mbps=dropped,
            flow_delays_ms=env.last_flow_delays,
            flow_weights_mbps=env.last_flow_weights,
            step_avg_delay_ms=float(s_info["avg_delay_ms"]),
            sla_violation=bool(s_info.get("sla_violation", False)),
            congested_links=int(s_info.get("congested_links_count", 0)),
            reward=float(reward),
            duration_s=float(s_info.get("step_duration_s", env.step_duration_s)),
        )
        if term or trunc:
            break

    unified = accumulator.summarize()
    executed_steps = unified["steps"]
    sla_pct = round(unified["sla_violation_rate"] * 100.0, 2) if unified["sla_violation_rate"] is not None else None

    return {
        "steps": executed_steps,
        "step_duration_s": unified["step_duration_s"],
        "mean_offered_mbps": round(float(np.mean(offered_loads)), 1) if offered_loads else None,
        "mean_carried_mbps": round(float(np.mean(carried_loads)), 1) if carried_loads else None,
        "mean_dropped_mbps": round(float(np.mean(dropped_loads)), 1) if dropped_loads else None,
        "mean_power_w": unified["mean_power_w"],
        "steady_state_energy_kwh": round(unified["steady_state_energy_kwh"], 6),
        "transition_energy_kwh": round(unified["transition_energy_kwh"], 6),
        "total_energy_kwh": round(unified["total_energy_kwh"], 6),
        "mean_delay_ms": unified["weighted_mean_delay_ms"],
        "p95_delay_ms": unified["p95_delay_ms"],
        "p99_delay_ms": unified["p99_delay_ms"],
        "mean_loss_percent": unified["packet_loss_percent"],
        "max_utilization_percent": round(float(np.max(max_utils) * 100.0), 2) if max_utils else None,
        "sla_violations": unified["sla_violations"],
        "sla_violation_rate_percent": sla_pct,
        "carbon_emitted_kg": round(unified["carbon_emitted_kg"], 6),
        "raw_actions": raw_actions,
        "applied_actions": applied_actions,
        "raw_actions_distribution": {int(a): raw_actions.count(a) for a in set(raw_actions)},
        "applied_actions_distribution": {int(a): applied_actions.count(a) for a in set(applied_actions)},
        "override_count": int(overrides),
        "override_rate_percent": round(float(overrides / regime["steps"] * 100.0), 2),
    }


def run_audit():
    print("=" * 100)
    print("AUDIT & RE-EVALUATION OF FAT-TREE k=4 100K PILOT CHECKPOINTS")
    print("=" * 100)

    # Baselines
    ref_env = GreenNetworkEnv(topology_type="fattree_k4", k=4)
    ospf_agent = OSPFBaselineAgent(ref_env)
    static_agent = StaticHeuristicAgent(ref_env)
    thresh_agent = ThresholdLoadAgent(env=ref_env)

    # 1. Evaluate Baselines First on all regimes
    baseline_results = {}
    print("\n--- Evaluating Baselines on All 4 Regimes ---")
    for reg in REGIMES:
        r_name = reg["name"]
        ospf_res = evaluate_agent_on_regime(ospf_agent, reg, use_filter=True)
        static_res = evaluate_agent_on_regime(static_agent, reg, use_filter=True)
        thresh_res = evaluate_agent_on_regime(thresh_agent, reg, use_filter=True)

        baseline_results[r_name] = {
            "ospf": ospf_res,
            "static": static_res,
            "threshold": thresh_res,
        }
        print(f"  [{r_name}] OSPF: {ospf_res['mean_power_w']} W, Loss: {ospf_res['mean_loss_percent']}%, Delay: {ospf_res['mean_delay_ms']} ms, Offered: {ospf_res['mean_offered_mbps']} Mbps, Carried: {ospf_res['mean_carried_mbps']} Mbps")

    # 2. Evaluate Checkpoints (Raw PPO & Guarded PPO)
    audit_results = {
        "metadata": {
            "topology": "fattree_k4",
            "k": 4,
            "bisection_capacity_mbps": 16000.0,
            "host_access_capacity_mbps": 16000.0,
            "checkpoints_evaluated": CHECKPOINTS,
        },
        "baselines": baseline_results,
        "checkpoints": {},
    }

    for ckpt_step in CHECKPOINTS:
        ckpt_file = f"models/pilot_fattree_k4_100k/checkpoint_step_{ckpt_step}.zip"
        if not os.path.exists(ckpt_file):
            print(f"[ERROR] Checkpoint file {ckpt_file} not found!")
            continue

        print(f"\n=======================================================")
        print(f"EVALUATING CHECKPOINT STEP {ckpt_step}")
        print(f"=======================================================")
        model = PPO.load(ckpt_file, device="cpu")
        vec_file = ckpt_file.replace(".zip", "_vecnormalize.pkl")
        vec_path = vec_file if os.path.exists(vec_file) else None

        ckpt_data = {"regimes": {}}
        for reg in REGIMES:
            r_name = reg["name"]
            ospf_ref = baseline_results[r_name]["ospf"]

            # A. Raw PPO (no filter)
            raw_ppo = evaluate_agent_on_regime(model, reg, use_filter=False, is_raw_ppo=True, vec_normalize_path=vec_path)
            # B. Guarded PPO (with SafeFilter)
            guarded_ppo = evaluate_agent_on_regime(model, reg, use_filter=True, is_raw_ppo=False, vec_normalize_path=vec_path)

            # Savings vs OSPF
            raw_saving = (1.0 - (raw_ppo["total_energy_kwh"] / max(1e-9, ospf_ref["total_energy_kwh"]))) * 100.0
            guarded_saving = (1.0 - (guarded_ppo["total_energy_kwh"] / max(1e-9, ospf_ref["total_energy_kwh"]))) * 100.0

            # Degradation vs OSPF
            delta_loss_guarded = guarded_ppo["mean_loss_percent"] - ospf_ref["mean_loss_percent"]
            delta_delay_guarded = guarded_ppo["mean_delay_ms"] - ospf_ref["mean_delay_ms"]
            delta_sla_guarded = guarded_ppo["sla_violation_rate_percent"] - ospf_ref["sla_violation_rate_percent"]

            reg_eval = {
                "regime_type": reg["type"],
                "raw_ppo": raw_ppo,
                "guarded_ppo": guarded_ppo,
                "raw_saving_percent": round(raw_saving, 2),
                "guarded_saving_percent": round(guarded_saving, 2),
                "delta_loss_vs_ospf": round(delta_loss_guarded, 4),
                "delta_delay_vs_ospf_ms": round(delta_delay_guarded, 3),
                "delta_sla_vs_ospf_percent": round(delta_sla_guarded, 2),
            }
            ckpt_data["regimes"][r_name] = reg_eval

            print(f"  Regime: {r_name} ({reg['type']})")
            print(f"    Raw PPO     : Act={raw_ppo['raw_actions_distribution']}, Power={raw_ppo['mean_power_w']} W, Sav={raw_saving:.2f}%, Loss={raw_ppo['mean_loss_percent']}%, Delay={raw_ppo['mean_delay_ms']} ms")
            print(f"    Guarded PPO : Act={guarded_ppo['applied_actions_distribution']}, Power={guarded_ppo['mean_power_w']} W, Sav={guarded_saving:.2f}%, Loss={guarded_ppo['mean_loss_percent']}%, Delay={guarded_ppo['mean_delay_ms']} ms, Override={guarded_ppo['override_rate_percent']}%")
            print(f"    vs OSPF     : DeltaLoss={delta_loss_guarded:+.2f}%, DeltaDelay={delta_delay_guarded:+.3f} ms, DeltaSLA={delta_sla_guarded:+.1f}%")

        audit_results["checkpoints"][str(ckpt_step)] = ckpt_data

    # Save to JSON
    os.makedirs("results", exist_ok=True)
    out_file = "results/audit_k4_checkpoints_reevaluation.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(audit_results, f, indent=2)

    print(f"\n[SUCCESS] Saved comprehensive audit re-evaluation to {out_file}")
    return audit_results


if __name__ == "__main__":
    run_audit()
