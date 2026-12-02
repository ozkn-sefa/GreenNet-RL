"""
GreenNet-RL: Multi-Traffic Regime Validation Analysis on Real SNDlib Abilene Dataset.
Evaluates Low, Medium, and Peak traffic windows exclusively within the validation split.
Test split is strictly protected and never touched.
"""

import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.env.green_network_env import GreenNetworkEnv
from src.data.abilene_loader import AbileneDataLoader
from src.agents.baselines import OSPFBaselineAgent, StaticHeuristicAgent, ThresholdLoadAgent
from src.metrics import EpisodeMetricsAccumulator, energy_savings_percent, format_metric
from stable_baselines3 import PPO


def create_validation_env(
    loader: AbileneDataLoader,
    link_capacity_mbps: float,
    episode_steps: int,
) -> GreenNetworkEnv:
    """Create a real-traffic validation environment sized for ``episode_steps``."""
    return GreenNetworkEnv(
        topology_type="abilene",
        link_capacity_mbps=link_capacity_mbps,
        max_steps_per_episode=int(episode_steps),
        training_mode=False,
        traffic_source="real",
        real_traffic_loader=loader,
        real_traffic_split="val",
        real_traffic_loop=False,
    )


def evaluate_window(env, agent, steps=200, start_step=0):
    if env.max_steps_per_episode < int(steps):
        raise ValueError(
            f"Environment max_steps_per_episode ({env.max_steps_per_episode}) is smaller "
            f"than requested evaluation window length ({steps})."
        )
    obs, info = env.reset(options={"step": start_step})
    ci_kg_per_kwh = float(env.power_model.profile.base_carbon_intensity_g_per_kwh) / 1000.0
    accumulator = EpisodeMetricsAccumulator(
        step_duration_s=env.step_duration_s,
        carbon_intensity_kg_per_kwh=ci_kg_per_kwh,
    )

    for _ in range(steps):
        if hasattr(agent, "predict"):
            action = agent.predict(obs)
            if isinstance(action, tuple):
                action = int(action[0])
            else:
                action = int(action)
        elif callable(agent):
            action = int(agent(obs))
        else:
            action = 7

        obs, r, term, trunc, s_info = env.step(action)
        accumulator.record_step(
            power_w=float(s_info.get("total_power_w", 0.0)),
            transition_energy_j=float(s_info.get("transition_energy_j", 0.0)),
            offered_mbps=float(s_info.get("offered_mbps", s_info.get("total_demand_mbps", 0.0))),
            delivered_mbps=float(s_info.get("delivered_mbps_raw", s_info.get("delivered_mbps", 0.0))),
            dropped_mbps=float(s_info.get("lost_mbps", 0.0)),
            flow_delays_ms=env.last_flow_delays,
            flow_weights_mbps=env.last_flow_weights,
            step_avg_delay_ms=float(s_info.get("avg_delay_ms", 0.0)),
            sla_violation=bool(s_info.get("sla_violation", False)),
            congested_links=int(s_info.get("congested_links_count", 0)),
            reward=float(r),
            duration_s=float(s_info.get("step_duration_s", env.step_duration_s)),
        )

        if term or trunc:
            break

    unified = accumulator.summarize()
    sla_pct = round(unified["sla_violation_rate"] * 100.0, 2) if unified["sla_violation_rate"] is not None else None
    return {
        "steps": unified["steps"],
        "step_duration_s": unified["step_duration_s"],
        "mean_power_w": round(unified["mean_power_w"], 1) if unified["mean_power_w"] is not None else None,
        "steady_state_energy_kwh": round(unified["steady_state_energy_kwh"], 6),
        "transition_energy_kwh": round(unified["transition_energy_kwh"], 6),
        "total_energy_kwh": round(unified["total_energy_kwh"], 6),
        "sla_violation_percent": sla_pct,
        "avg_delay_ms": round(unified["weighted_mean_delay_ms"], 2) if unified["weighted_mean_delay_ms"] is not None else None,
        "p95_delay_ms": round(unified["p95_delay_ms"], 2) if unified["p95_delay_ms"] is not None else None,
        "p99_delay_ms": round(unified["p99_delay_ms"], 2) if unified["p99_delay_ms"] is not None else None,
        "mean_packet_loss_rate": round(unified["packet_loss_rate"], 5) if unified["packet_loss_rate"] is not None else None,
        "carbon_emitted_kg": round(unified["carbon_emitted_kg"], 6),
        "switch_toggles": int(env.episode_switch_toggles),
    }


def main():
    loader = AbileneDataLoader()
    checkpoint_path = "models/pilot_abilene_100k/checkpoint_step_100000.zip"
    ppo_model = PPO.load(checkpoint_path, device="cpu")

    class ModelWrapper:
        def __init__(self, m):
            self.m = m
        def predict(self, o):
            act, _ = self.m.predict(o, deterministic=True)
            return int(act)

    eval_ppo = ModelWrapper(ppo_model)

    windows = [
        {"name": "Low Traffic (Off-Peak/Night)", "start_step": 0, "steps": 200},
        {"name": "Medium Traffic (Normal Day)", "start_step": 2000, "steps": 200},
        {"name": "Peak Traffic (Burst/High Load)", "start_step": 4500, "steps": 200},
    ]

    capacities = [1000.0, 2500.0]
    full_report = {}

    for cap in capacities:
        cap_key = f"{int(cap)}Mbps"
        full_report[cap_key] = {}
        print(f"\n{'='*75}\n [*] EVALUATION AT LINK CAPACITY: {cap} Mbps\n{'='*75}")

        dummy_env = GreenNetworkEnv(topology_type="abilene", link_capacity_mbps=cap)
        agents = {
            "PPO (100k)": eval_ppo,
            "OSPF (All-Active)": OSPFBaselineAgent(env=dummy_env),
            "Static Heuristic": StaticHeuristicAgent(env=dummy_env),
            "Threshold Reactive": ThresholdLoadAgent(env=dummy_env),
        }

        for win in windows:
            win_name = win["name"]
            full_report[cap_key][win_name] = {}
            print(f"\n [>] Scenario: {win_name} (Steps {win['start_step']}..{win['start_step']+win['steps']}):")

            env = create_validation_env(
                loader=loader,
                link_capacity_mbps=cap,
                episode_steps=win["steps"],
            )

            # Measure OSPF baseline first for energy reference
            ospf_res = evaluate_window(env, agents["OSPF (All-Active)"], steps=win["steps"], start_step=win["start_step"])
            ref_energy = ospf_res["total_energy_kwh"]

            for agent_name, agent_obj in agents.items():
                if agent_name == "OSPF (All-Active)":
                    res = ospf_res
                else:
                    res = evaluate_window(env, agent_obj, steps=win["steps"], start_step=win["start_step"])

                savings = energy_savings_percent(ref_energy, res["total_energy_kwh"])
                res["energy_savings_percent"] = round(savings, 2) if savings is not None else None
                full_report[cap_key][win_name][agent_name] = res

                loss_pct = (res["mean_packet_loss_rate"] * 100.0) if res["mean_packet_loss_rate"] is not None else None
                print(
                    f"     {agent_name:<20}: Power={format_metric(res['mean_power_w'], '.1f', 'W')} | "
                    f"Savings={format_metric(savings, '5.1f', '%')} | "
                    f"SLA Viol={format_metric(res['sla_violation_percent'], '5.1f', '%')} | "
                    f"Loss={format_metric(loss_pct, '6.2f', '%')} | "
                    f"p95 Delay={format_metric(res['p95_delay_ms'], '.2f', 'ms')} | "
                    f"Toggles={res['switch_toggles']}"
                )

    output_path = "results/multi_traffic_validation_results.json"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)
    print(f"\n[+] Full multi-regime report saved to: {output_path}")


if __name__ == "__main__":
    main()
