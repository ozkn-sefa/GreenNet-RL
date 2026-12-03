"""
GreenNet-RL: 100,000-Step Controlled PPO Pilot Training on Real SNDlib Abilene Traffic.
Configuration:
  - Device: CPU
  - Policy: MlpPolicy [128, 128]
  - Seed: 42
  - Hyperparameters: lr=3e-4, n_steps=1024, batch_size=256, gamma=0.99, gae_lambda=0.95, clip_range=0.2
Rules & Invariants:
  - Strict Train Split (33,667 matrices, %70) for training with chronological sequence.
  - Validation Split (7,214 matrices, %15) strictly for checkpoint evaluation.
  - Test Split (7,215 matrices, %15) NEVER touched.
  - Real traffic source verified; NO synthetic fallback allowed.
  - 10,000-step checkpointing with resumable state saving.
  - Fixed-scenario validation comparison against OSPF, Static, and Threshold baselines.
  - Safety-first best checkpoint selection (QoS/SLA compliance + energy optimization).
"""

import argparse
import datetime
import gc
import json
import os
import sys
import time
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

if sys.platform.startswith("win"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.env.green_network_env import GreenNetworkEnv
from src.data.abilene_loader import AbileneDataLoader, RealTrafficSource, AbileneMissingDataError
from src.agents.baselines import OSPFBaselineAgent, StaticHeuristicAgent, ThresholdLoadAgent
from src.agents.checkpoint_bundle import (
    build_sb3_checkpoint_metadata,
    promote_bundle,
    remove_bundle,
    save_sb3_bundle,
)
from src.metrics import EpisodeMetricsAccumulator, energy_savings_percent, format_metric


class AbilenePilotValidationCallback(BaseCallback):
    """
    Evaluates model and baselines every eval_freq steps on the strict validation split.
    Saves resumable checkpoints and records comprehensive training/validation metrics.
    """

    def __init__(
        self,
        eval_freq: int = 10000,
        val_steps: int = 300,
        checkpoint_dir: str = "models/pilot_abilene_100k",
        loader: Optional[AbileneDataLoader] = None,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.eval_freq = eval_freq
        self.val_steps = val_steps
        self.checkpoint_dir = checkpoint_dir
        self.loader = loader or AbileneDataLoader()
        self.last_eval_step = 0
        self.training_history: List[Dict[str, Any]] = []
        self.validation_records: List[Dict[str, Any]] = []
        os.makedirs(self.checkpoint_dir, exist_ok=True)

    def _on_step(self) -> bool:
        # Check if evaluation is due
        current_step = int(self.num_timesteps)
        if current_step - self.last_eval_step >= self.eval_freq:
            self.last_eval_step = current_step
            self._run_evaluation_and_checkpoint(current_step)
        return True

    def _on_rollout_end(self) -> None:
        """Capture training loss and rollout telemetry."""
        logger = self.model.logger
        if logger is not None and hasattr(logger, "name_to_value"):
            data = dict(logger.name_to_value)
            entry = {
                "num_timesteps": int(self.num_timesteps),
                "fps": float(data.get("time/fps", 0.0)),
                "loss": float(data.get("train/loss", 0.0)),
                "policy_loss": float(data.get("train/policy_gradient_loss", 0.0)),
                "value_loss": float(data.get("train/value_loss", 0.0)),
                "entropy_loss": float(data.get("train/entropy_loss", 0.0)),
                "approx_kl": float(data.get("train/approx_kl", 0.0)),
                "explained_variance": float(data.get("train/explained_variance", 0.0)),
                "clip_fraction": float(data.get("train/clip_fraction", 0.0)),
                "mean_reward": float(data.get("rollout/ep_rew_mean", 0.0)),
                "mean_ep_length": float(data.get("rollout/ep_len_mean", 0.0)),
            }
            self.training_history.append(entry)

    def _evaluate_agent_on_val(self, agent: Any, val_steps: int) -> Dict[str, float]:
        """Evaluates an agent on identical validation sequence without state contamination."""
        val_env = GreenNetworkEnv(
            topology_type="abilene",
            max_steps_per_episode=val_steps + 10,
            training_mode=False,
            reward_scale=1.0,
            traffic_source="real",
            real_traffic_loader=self.loader,
            real_traffic_split="val",
            real_traffic_loop=False,
        )

        obs, info = val_env.reset(options={"step": 0})
        ci_kg_per_kwh = float(val_env.power_model.profile.base_carbon_intensity_g_per_kwh) / 1000.0
        accumulator = EpisodeMetricsAccumulator(
            step_duration_s=val_env.step_duration_s,
            carbon_intensity_kg_per_kwh=ci_kg_per_kwh,
        )

        for _ in range(val_steps):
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

            obs, reward, terminated, truncated, step_info = val_env.step(action)
            accumulator.record_step(
                power_w=float(step_info.get("total_power_w", 0.0)),
                transition_energy_j=float(step_info.get("transition_energy_j", 0.0)),
                offered_mbps=float(step_info.get("offered_mbps", step_info.get("total_demand_mbps", 0.0))),
                delivered_mbps=float(step_info.get("delivered_mbps_raw", step_info.get("delivered_mbps", 0.0))),
                dropped_mbps=float(step_info.get("lost_mbps", 0.0)),
                flow_delays_ms=val_env.last_flow_delays,
                flow_weights_mbps=val_env.last_flow_weights,
                step_avg_delay_ms=float(step_info.get("avg_delay_ms", 0.0)),
                sla_violation=bool(step_info.get("sla_violation", False)),
                congested_links=int(step_info.get("congested_links_count", 0)),
                reward=float(reward),
                duration_s=float(step_info.get("step_duration_s", val_env.step_duration_s)),
            )

            if terminated or truncated:
                break

        val_env.close()
        unified = accumulator.summarize()
        sla_pct = round(unified["sla_violation_rate"] * 100.0, 2) if unified["sla_violation_rate"] is not None else None

        return {
            "steps": unified["steps"],
            "step_duration_s": unified["step_duration_s"],
            "steady_state_energy_kwh": round(unified["steady_state_energy_kwh"], 6),
            "transition_energy_kwh": round(unified["transition_energy_kwh"], 6),
            "total_energy_kwh": round(unified["total_energy_kwh"], 6),
            "sla_violation_percent": sla_pct,
            "avg_delay_ms": round(unified["weighted_mean_delay_ms"], 3) if unified["weighted_mean_delay_ms"] is not None else None,
            "p95_delay_ms": round(unified["p95_delay_ms"], 3) if unified["p95_delay_ms"] is not None else None,
            "p99_delay_ms": round(unified["p99_delay_ms"], 3) if unified["p99_delay_ms"] is not None else None,
            "mean_packet_loss_rate": round(unified["packet_loss_rate"], 5) if unified["packet_loss_rate"] is not None else None,
            "carbon_emitted_kg": round(unified["carbon_emitted_kg"], 6),
            "switch_toggles": int(val_env.episode_switch_toggles),
        }

    def _run_evaluation_and_checkpoint(self, timestep: int):
        checkpoint_path = os.path.join(self.checkpoint_dir, f"checkpoint_step_{timestep}.zip")
        metadata = build_sb3_checkpoint_metadata(
            self.model,
            algo="PPO",
            policy_origin="pure_ppo",
            env=self.training_env,
            topology_type="abilene",
        )
        save_sb3_bundle(self.model, checkpoint_path, metadata)
        if self.verbose > 0:
            print(f"\n[*] [Checkpoint @ {timestep:,} steps] Saved verified bundle to {checkpoint_path}")

        # Evaluate PPO checkpoint (raw unshielded policy to evaluate true learned behavior)
        class ModelWrapper:
            def __init__(self, m):
                self.m = m
            def predict(self, o):
                act, _ = self.m.predict(o, deterministic=True)
                return int(act)

        eval_model = ModelWrapper(self.model)

        # Baseline agents on identical validation sequence
        dummy_env = GreenNetworkEnv(topology_type="abilene")
        ospf_agent = OSPFBaselineAgent(env=dummy_env)
        static_agent = StaticHeuristicAgent(env=dummy_env)
        thresh_agent = ThresholdLoadAgent(env=dummy_env)

        ppo_metrics = self._evaluate_agent_on_val(eval_model, self.val_steps)
        ospf_metrics = self._evaluate_agent_on_val(ospf_agent, self.val_steps)
        static_metrics = self._evaluate_agent_on_val(static_agent, self.val_steps)
        thresh_metrics = self._evaluate_agent_on_val(thresh_agent, self.val_steps)

        # Calculate signed energy savings relative to OSPF via shared helper
        ref_energy = ospf_metrics["total_energy_kwh"]
        ppo_savings = energy_savings_percent(ref_energy, ppo_metrics["total_energy_kwh"])
        static_savings = energy_savings_percent(ref_energy, static_metrics["total_energy_kwh"])
        thresh_savings = energy_savings_percent(ref_energy, thresh_metrics["total_energy_kwh"])

        ppo_metrics["energy_savings_percent"] = round(ppo_savings, 2) if ppo_savings is not None else None
        static_metrics["energy_savings_percent"] = round(static_savings, 2) if static_savings is not None else None
        thresh_metrics["energy_savings_percent"] = round(thresh_savings, 2) if thresh_savings is not None else None
        ospf_metrics["energy_savings_percent"] = 0.0 if ref_energy > 0 else None

        # Safety Criteria (traffic-weighted loss): undefined metrics never qualify as QoS-safe
        sla_val = ppo_metrics["sla_violation_percent"]
        loss_val = ppo_metrics["mean_packet_loss_rate"]
        is_safe = bool(
            sla_val is not None
            and loss_val is not None
            and sla_val <= 5.0
            and loss_val <= 0.015
        )
        ppo_metrics["is_qos_safe"] = is_safe

        eval_entry = {
            "timestep": timestep,
            "checkpoint_path": checkpoint_path,
            "is_qos_safe": is_safe,
            "ppo": ppo_metrics,
            "ospf": ospf_metrics,
            "static": static_metrics,
            "threshold": thresh_metrics,
        }
        self.validation_records.append(eval_entry)

        if self.verbose > 0:
            print(f"    Validation Comparison ({self.val_steps} steps):")
            print(
                f"    - PPO:       Energy={ppo_metrics['total_energy_kwh']} kWh "
                f"(Savings: {format_metric(ppo_savings, '.1f', '%')}) | "
                f"SLA Viol={format_metric(sla_val, '.2f', '%')} | "
                f"Loss={format_metric(loss_val, '.4f')} | "
                f"p95 Delay={format_metric(ppo_metrics['p95_delay_ms'], '.3f', ' ms')} | Safe={is_safe}"
            )
            print(
                f"    - OSPF:      Energy={ospf_metrics['total_energy_kwh']} kWh | "
                f"SLA Viol={format_metric(ospf_metrics['sla_violation_percent'], '.2f', '%')} | "
                f"Loss={format_metric(ospf_metrics['mean_packet_loss_rate'], '.4f')} | "
                f"p95 Delay={format_metric(ospf_metrics['p95_delay_ms'], '.3f', ' ms')}"
            )
            print(
                f"    - Static:    Energy={static_metrics['total_energy_kwh']} kWh "
                f"(Savings: {format_metric(static_savings, '.1f', '%')}) | "
                f"SLA Viol={format_metric(static_metrics['sla_violation_percent'], '.2f', '%')} | "
                f"Loss={format_metric(static_metrics['mean_packet_loss_rate'], '.4f')}"
            )
            print(
                f"    - Threshold: Energy={thresh_metrics['total_energy_kwh']} kWh "
                f"(Savings: {format_metric(thresh_savings, '.1f', '%')}) | "
                f"SLA Viol={format_metric(thresh_metrics['sla_violation_percent'], '.2f', '%')} | "
                f"Loss={format_metric(thresh_metrics['mean_packet_loss_rate'], '.4f')}"
            )


def run_pilot_training(
    total_timesteps: int = 100000,
    eval_freq: int = 10000,
    val_steps: int = 300,
    seed: int = 42,
    output_dir: str = "models/pilot_abilene_100k",
    results_file: str = "results/pilot_abilene_100k_results.json",
) -> Dict[str, Any]:
    print("=" * 75)
    print(" [*] GREENNET-RL: 100,000-STEP CONTROLLED PPO PILOT TRAINING INITIATED")
    print(f" [*] Target Device: CPU | Timesteps: {total_timesteps:,} | Eval Freq: {eval_freq:,}")
    print(f" [*] Topology: Abilene (12 Nodes, 15 Backbone Links, 4 Core Hubs)")
    print(f" [*] Hyperparameters: n_steps=1024, batch_size=256, lr=3e-4, gamma=0.99, gae_lambda=0.95, clip_range=0.2")
    print("=" * 75)

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(results_file), exist_ok=True)

    # 1. Dataset Verification & Strict Isolation Checks
    loader = AbileneDataLoader()
    split_ranges = loader.get_split_ranges()
    train_count = loader.get_split_count("train")
    val_count = loader.get_split_count("val")
    test_count = loader.get_split_count("test")

    print(f" [*] Dataset Manifest Verified:")
    print(f"     Total Matrices: {loader.total_count}")
    print(f"     Train Split:    {train_count:,} matrices (70%) | Indeks: 0 .. {train_count - 1}")
    print(f"     Val Split:      {val_count:,} matrices (15%) | Indeks: {train_count} .. {train_count + val_count - 1}")
    print(f"     Test Split:     {test_count:,} matrices (15%) | Indeks: {train_count + val_count} .. {loader.total_count - 1} [PROTECTED]")

    # Check missing intervals in train split
    all_gaps = loader.check_missing_intervals(expected_delta_min=5)
    train_gaps = [g for g in all_gaps if g["prev_index"] < split_ranges["train"]["end_index"]]
    print(f" [*] Measurement Gap Audit: {len(train_gaps)} measurement gaps (>5 min) identified in train split.")
    print(f"     Documented Train Recycling: 100,000 steps on 33,667 train matrices = {100000 / train_count:.2f} epochs of train sequence.")

    # 2. Setup Environment with Strict Train Split
    train_env = GreenNetworkEnv(
        topology_type="abilene",
        max_steps_per_episode=150,
        training_mode=True,
        reward_scale=0.05,
        traffic_source="real",
        real_traffic_loader=loader,
        real_traffic_split="train",
        real_traffic_loop=True,
    )

    obs, info = train_env.reset(seed=seed)
    assert train_env.traffic_source == "real", "FATAL: traffic_source must be 'real'"
    assert train_env.real_traffic_split == "train", "FATAL: real_traffic_split must be 'train'"
    assert train_env.real_source is not None, "FATAL: real_source is None"
    assert isinstance(train_env.real_source, RealTrafficSource), "FATAL: real_source must be RealTrafficSource"
    assert train_env.real_source.split == "train", "FATAL: RealTrafficSource must be bound to 'train'"

    # 3. Initialize PPO Model with Specified Hyperparameters on CPU
    policy_kwargs = dict(net_arch=dict(pi=[128, 128], vf=[128, 128]))
    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        policy_kwargs=policy_kwargs,
        verbose=1,
        seed=seed,
        device="cpu",
    )

    # Save training configuration
    config = {
        "algo": "PPO",
        "device": "cpu",
        "policy": "MlpPolicy",
        "net_arch": [128, 128],
        "learning_rate": 3e-4,
        "n_steps": 1024,
        "batch_size": 256,
        "n_epochs": 10,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.01,
        "total_timesteps": total_timesteps,
        "eval_freq": eval_freq,
        "seed": seed,
        "train_split_count": train_count,
        "val_split_count": val_count,
        "test_split_count": test_count,
        "train_gaps_count": len(train_gaps),
    }
    with open(os.path.join(output_dir, "training_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    # 4. Execute Pilot Training with Validation Callback
    callback = AbilenePilotValidationCallback(
        eval_freq=eval_freq,
        val_steps=val_steps,
        checkpoint_dir=output_dir,
        loader=loader,
        verbose=1,
    )

    start_time = time.perf_counter()
    model.learn(total_timesteps=total_timesteps, callback=callback)
    training_time_sec = time.perf_counter() - start_time

    # 5. Save Final Model Bundle
    final_model_path = os.path.join(output_dir, "final_model.zip")
    final_meta = build_sb3_checkpoint_metadata(
        model,
        algo="PPO",
        policy_origin="pure_ppo",
        env=train_env,
        topology_type="abilene",
    )
    save_sb3_bundle(model, final_model_path, final_meta)
    print(f"\n[+] Final pilot model bundle saved to: {final_model_path}")

    # 6. Safety-First Best Checkpoint Selection (exclude undefined savings from ranking)
    val_records = callback.validation_records
    safe_checkpoints = [
        r for r in val_records
        if r.get("is_qos_safe", False) and r.get("ppo", {}).get("energy_savings_percent") is not None
    ]

    best_checkpoint = None
    best_dest_path = os.path.join(output_dir, "best_model.zip")
    if safe_checkpoints:
        # Pick checkpoint with highest energy savings among safe candidates
        best_checkpoint = max(safe_checkpoints, key=lambda r: float(r["ppo"]["energy_savings_percent"]))
        print(f"\n[+] BEST CHECKPOINT SELECTED: Step {best_checkpoint['timestep']:,}")
        print(
            f"    - Safety: SLA Violations={format_metric(best_checkpoint['ppo']['sla_violation_percent'], '.2f', '%')} | "
            f"Loss={format_metric(best_checkpoint['ppo']['mean_packet_loss_rate'], '.4f')}"
        )
        print(f"    - Efficiency: Energy Savings={format_metric(best_checkpoint['ppo']['energy_savings_percent'], '.2f', '%')} vs OSPF Baseline")
        # Promote complete verified bundle as best_model.zip
        best_source_path = best_checkpoint["checkpoint_path"]
        promote_bundle(best_source_path, best_dest_path)
        print(f"    - Promoted best bundle to: {best_dest_path}")
    else:
        print("\n[!] VERIFIED SAFETY AUDIT: Zero checkpoints met strict QoS/SLA criteria (SLA <= 5%, Loss <= 1.5%).")
        print("    Following strict safety invariants: No model will be labeled as 'best_model.zip'.")
        remove_bundle(best_dest_path)

    # 7. Compile Final Pilot Report Data
    report_data = {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "config": config,
        "training_time_sec": round(training_time_sec, 2),
        "overall_fps": round(total_timesteps / training_time_sec, 2),
        "training_history": callback.training_history,
        "validation_records": val_records,
        "best_checkpoint": best_checkpoint,
        "safe_checkpoint_count": len(safe_checkpoints),
        "total_checkpoints": len(val_records),
    }

    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)
    print(f"[+] Full pilot results exported to: {results_file}")

    train_env.close()
    return report_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="100k PPO Pilot on Real Abilene Traffic")
    parser.add_argument("--timesteps", type=int, default=100000, help="Total timesteps (default 100k)")
    parser.add_argument("--eval-freq", type=int, default=10000, help="Evaluation and checkpoint frequency")
    parser.add_argument("--val-steps", type=int, default=300, help="Steps evaluated on validation split")
    parser.add_argument("--seed", type=int, default=42, help="Seed")
    args = parser.parse_args()

    run_pilot_training(
        total_timesteps=args.timesteps,
        eval_freq=args.eval_freq,
        val_steps=args.val_steps,
        seed=args.seed,
    )
