"""REV-08 Reproducible Experiment Infrastructure for GreenNet-RL.

Provides a unified, leakage-free experimental harness comparing PPO, DQN, OSPF,
Static Heuristic, and Load-Threshold Reactive baselines under identical traffic,
topology, sampling interval, and initial state using ``src/metrics.py``.

Design Guarantees (PDF REV-08):
- Defaults to dry-run / plan display; full training requires explicit ``--execute``
  and team approval of the training budget.
- Strict train/validation/test seed isolation (``TRAIN_SEED_LIMIT = 50_000``);
  candidate selection uses validation seeds only and rejects QoS-unsafe candidates.
- Preserves exact provenance tags (``pure_rl``, ``shielded_rl``,
  ``experimental_bc_ppo_hybrid``, ``baseline``) and records SHA, config, seed,
  split, checkpoint identity, and metric engine version.
- Never overwrites historical models or JSON files; writes only to dedicated
  ``results/rev08/`` or caller-specified isolated paths.
- Checks real SNDlib Abilene dataset availability without downloading or fabricating
  missing data (keeps BLOCKER-4 explicitly OPEN when absent).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import datetime as _dt
import json
import os
from pathlib import Path
import subprocess
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import numpy as np

from src.agents.baselines import OSPFBaselineAgent, StaticHeuristicAgent, ThresholdLoadAgent
from src.agents.checkpoint_bundle import verify_bundle
from src.agents.evaluate import mean_std_ci
from src.agents.rl_agent import GreenRLAgent
from src.agents.safety import SafeAgent
from src.env.green_network_env import GreenNetworkEnv, TRAIN_SEED_LIMIT
from src.metrics import (
    DEFAULT_CARBON_INTENSITY_KG_PER_KWH,
    carbon_emissions_kg,
    carbon_savings_kg,
    energy_breakdown_kwh,
    energy_savings_percent,
    weighted_mean,
    weighted_percentile,
)

METRIC_ENGINE_VERSION: str = "rev04-unified-v1"
SIMULATED_ENERGY_DISCLAIMER: str = (
    "All power (W), energy (kWh), transition energy, and carbon (kg CO2) metrics are "
    "analytical simulation outputs based on IEEE 802.3az / standby hardware assumptions; "
    "no physical hardware wattmeter measurements were performed."
)


@dataclass(frozen=True)
class Rev08ExperimentConfig:
    """Immutable specification of the proposed REV-08 experiment & ablation matrix."""

    topology_type: str = "fattree_k4"
    green_mode: str = "switch_sleep"
    train_seeds: Tuple[int, ...] = (42, 102, 202)
    validation_seeds: Tuple[int, ...] = (60001, 60002, 60003)
    test_seeds: Tuple[int, ...] = (70001, 70002, 70003, 70004, 70005)
    episode_steps: int = 120
    proposed_ppo_timesteps: int = 50_000
    proposed_dqn_timesteps: int = 50_000
    carbon_intensity_kg_per_kwh: float = DEFAULT_CARBON_INTENSITY_KG_PER_KWH
    max_allowed_sla_violation_pct: float = 5.0
    max_allowed_loss_pct: float = 1.5
    scenarios: Tuple[Dict[str, Any], ...] = (
        {"name": "low_load", "intensity": 0.35, "profile": "diurnal", "burst": False},
        {"name": "normal_diurnal", "intensity": 0.85, "profile": "diurnal", "burst": False},
        {"name": "high_load", "intensity": 1.35, "profile": "diurnal", "burst": False},
    )
    ablation_matrix: Tuple[Dict[str, Any], ...] = (
        {"id": "A1_pure_ppo", "algo": "PPO", "use_shield": False, "use_vec_normalize": True, "reward_cfg": {}},
        {"id": "A2_shielded_ppo", "algo": "PPO", "use_shield": True, "use_vec_normalize": True, "reward_cfg": {}},
        {"id": "A3_ppo_no_norm", "algo": "PPO", "use_shield": False, "use_vec_normalize": False, "reward_cfg": {}},
        {"id": "A4_ppo_no_wakeup", "algo": "PPO", "use_shield": False, "use_vec_normalize": True, "reward_cfg": {"wakeup": 0.0}},
        {"id": "A5_pure_dqn", "algo": "DQN", "use_shield": False, "use_vec_normalize": False, "reward_cfg": {}},
    )


def verify_split_isolation(cfg: Rev08ExperimentConfig) -> None:
    """Enforce zero overlap between train, validation, and held-out test seed pools."""
    train_set = set(cfg.train_seeds)
    val_set = set(cfg.validation_seeds)
    test_set = set(cfg.test_seeds)
    if any(s < 0 or s >= TRAIN_SEED_LIMIT for s in train_set):
        raise ValueError(f"Training seeds must be inside [0, {TRAIN_SEED_LIMIT}).")
    if any(s < TRAIN_SEED_LIMIT for s in val_set | test_set):
        raise ValueError(f"Validation/test seeds must be >= {TRAIN_SEED_LIMIT}.")
    if train_set & val_set or train_set & test_set or val_set & test_set:
        raise ValueError("Seed leakage detected: train, validation, and test seed sets must be disjoint.")


def check_real_abilene_availability(data_dir: Path = Path("data")) -> Dict[str, Any]:
    """Check whether real SNDlib Abilene traffic files exist locally without downloading or fabricating data."""
    if not data_dir.exists():
        return {
            "available": False,
            "blocker_4_status": "OPEN",
            "rl_01_status": "PARTIAL_SYNTHETIC_ONLY",
            "reason": f"Dataset directory '{data_dir}' does not exist.",
        }
    xml_files = sorted(data_dir.rglob("*.xml"))
    if not xml_files:
        return {
            "available": False,
            "blocker_4_status": "OPEN",
            "rl_01_status": "PARTIAL_SYNTHETIC_ONLY",
            "reason": f"No SNDlib Abilene XML traffic matrices found under '{data_dir}'.",
        }
    return {
        "available": True,
        "blocker_4_status": "READY_FOR_VERIFICATION",
        "rl_01_status": "DATA_PRESENT",
        "xml_file_count": len(xml_files),
    }


def get_code_sha() -> str:
    """Best-effort current Git HEAD SHA (returns 'untracked-local' outside a Git repository)."""
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True)
        return out.strip()
    except Exception:
        return "untracked-local"


def classify_provenance(agent_obj: Any, default_label: str = "baseline") -> str:
    """Preserve explicit policy provenance (pure_rl, shielded_rl, experimental_bc_ppo_hybrid, baseline)."""
    if isinstance(agent_obj, SafeAgent):
        inner = agent_obj.agent
        inner_origin = getattr(inner, "policy_origin", None)
        if inner_origin == "experimental_bc_ppo_hybrid":
            return "shielded_experimental_bc_ppo_hybrid"
        return "shielded_rl" if isinstance(inner, GreenRLAgent) else "shielded_baseline"
    if isinstance(agent_obj, GreenRLAgent):
        origin = getattr(agent_obj, "policy_origin", "pure_rl")
        if origin == "experimental_bc_ppo_hybrid":
            return "experimental_bc_ppo_hybrid"
        if getattr(agent_obj, "use_shield", False):
            return "shielded_rl"
        return str(origin)
    return default_label


def evaluate_episode_unified(
    agent: Any,
    env: GreenNetworkEnv,
    *,
    seed: int,
    scenario: Mapping[str, Any],
    num_steps: int,
    carbon_intensity_kg_per_kwh: float = DEFAULT_CARBON_INTENSITY_KG_PER_KWH,
) -> Dict[str, Any]:
    """Execute one matched episode and compute all metrics exclusively via ``src/metrics.py``."""
    opts = {
        "intensity": float(scenario.get("intensity", 1.0)),
        "profile": str(scenario.get("profile", "diurnal")),
        "burst": bool(scenario.get("burst", False)),
    }
    obs, _ = env.reset(seed=int(seed), options=opts)

    steady_j = 0.0
    transition_j = 0.0
    flow_delays: List[np.ndarray] = []
    flow_weights: List[np.ndarray] = []
    offered_total = 0.0
    lost_total = 0.0
    sla_violations = 0
    steps_run = 0
    toggles = 0
    action_changes = 0

    for _ in range(int(num_steps)):
        act = int(agent.predict(obs, deterministic=True))
        obs, _r, term, trunc, info = env.step(act)
        steps_run += 1

        steady_j += float(info["steady_state_energy_j"])
        transition_j += float(info["transition_energy_j"])
        offered_total += float(info["offered_mbps"])
        lost_total += float(info["lost_mbps"])
        if info.get("sla_violation", False):
            sla_violations += 1
        toggles += int(info.get("switch_toggles", 0))
        if info.get("action_changed", False):
            action_changes += 1

        if env.last_flow_delays is not None and env.last_flow_delays.size > 0:
            flow_delays.append(env.last_flow_delays)
            flow_weights.append(env.last_flow_weights)

        if term or trunc:
            break

    eb = energy_breakdown_kwh(steady_j, transition_j)
    if flow_delays:
        d_all = np.concatenate(flow_delays)
        w_all = np.concatenate(flow_weights)
        mean_delay = weighted_mean(d_all, w_all)
        p95_delay = weighted_percentile(d_all, w_all, 95.0)
        p99_delay = weighted_percentile(d_all, w_all, 99.0)
    else:
        mean_delay, p95_delay, p99_delay = None, None, None

    raw_loss_pct = (100.0 * lost_total / offered_total) if offered_total > 0.0 else 0.0
    sla_viol_pct = 100.0 * sla_violations / max(1, steps_run)
    co2_kg = carbon_emissions_kg(eb["total_energy_kwh"], carbon_intensity_kg_per_kwh)

    return {
        "seed": int(seed),
        "scenario": str(scenario.get("name", "default")),
        "steps": int(steps_run),
        "steady_state_energy_kwh": eb["steady_state_energy_kwh"],
        "transition_energy_kwh": eb["transition_energy_kwh"],
        "total_energy_kwh": eb["total_energy_kwh"],
        "carbon_emissions_kg": co2_kg,
        "mean_delay_ms": mean_delay,
        "p95_delay_ms": p95_delay,
        "p99_delay_ms": p99_delay,
        "raw_loss_pct": float(raw_loss_pct),
        "sla_violation_pct": float(sla_viol_pct),
        "switch_toggles": int(toggles),
        "action_changes": int(action_changes),
    }


def summarize_across_seeds(runs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Report mean, std, 95% CI, min, and max (worst-case) across seeds."""
    metric_names = (
        "total_energy_kwh",
        "transition_energy_kwh",
        "saving_vs_ospf_pct",
        "carbon_savings_kg",
        "mean_delay_ms",
        "p95_delay_ms",
        "p99_delay_ms",
        "raw_loss_pct",
        "sla_violation_pct",
        "switch_toggles",
    )
    out: Dict[str, Any] = {}
    for m in metric_names:
        vals = [float(r[m]) for r in runs if r.get(m) is not None]
        if not vals:
            out[m] = None
            continue
        ci = mean_std_ci(vals)
        ci["min"] = float(min(vals))
        ci["max"] = float(max(vals))
        out[m] = ci
    return out


def select_safe_validation_candidate(
    validation_summaries: Mapping[str, Mapping[str, Any]],
    *,
    max_sla_violation_pct: float = 5.0,
    max_loss_pct: float = 1.5,
) -> Optional[str]:
    """Select the highest-saving QoS-safe candidate strictly from validation summaries.

    Returns ``None`` if no candidate satisfies both worst-case SLA and packet-loss bounds.
    """
    safe_candidates: List[Tuple[float, str]] = []
    for name, summary in validation_summaries.items():
        if summary.get("provenance") == "baseline":
            continue
        metrics = summary["metrics"]
        sla = metrics.get("sla_violation_pct")
        loss = metrics.get("raw_loss_pct")
        sav = metrics.get("saving_vs_ospf_pct")
        if sla is None or loss is None or sav is None:
            continue
        # Enforce worst-case (max across seeds) safety constraint
        if sla["max"] <= max_sla_violation_pct and loss["max"] <= max_loss_pct:
            safe_candidates.append((float(sav["mean"]), name))
    if not safe_candidates:
        return None
    safe_candidates.sort(reverse=True)
    return safe_candidates[0][1]


def run_matched_evaluation(
    agents: Sequence[Tuple[str, Any, Optional[str]]],
    *,
    topology_type: str,
    green_mode: str,
    seeds: Sequence[int],
    split_name: str,
    scenarios: Sequence[Mapping[str, Any]],
    num_steps: int,
    carbon_intensity_kg_per_kwh: float = DEFAULT_CARBON_INTENSITY_KG_PER_KWH,
) -> Dict[str, Any]:
    """Run matched comparisons across all agents under identical seeds, scenarios, and topology."""
    env = GreenNetworkEnv(
        topology_type=topology_type,
        green_mode=green_mode,
        max_steps_per_episode=num_steps + 5,
    )
    per_agent_runs: Dict[str, List[Dict[str, Any]]] = {name: [] for name, _, _ in agents}
    provenance_map: Dict[str, str] = {}
    ckpt_identity_map: Dict[str, Optional[Dict[str, Any]]] = {}

    for name, ag, ckpt_path in agents:
        provenance_map[name] = classify_provenance(ag)
        if ckpt_path and os.path.isfile(ckpt_path):
            meta = verify_bundle(ckpt_path, require_metadata=False)
            ckpt_identity_map[name] = {
                "path": Path(ckpt_path).name,
                "bundle_id": meta["bundle"]["bundle_id"] if meta and "bundle" in meta else None,
                "policy_origin": meta.get("policy_origin") if meta else "unknown_legacy",
            }
        else:
            ckpt_identity_map[name] = None

    for sc in scenarios:
        for seed in seeds:
            ospf_energy_kwh: Optional[float] = None
            step_runs: List[Tuple[str, Dict[str, Any]]] = []
            for name, ag, _ in agents:
                run = evaluate_episode_unified(
                    ag,
                    env,
                    seed=seed,
                    scenario=sc,
                    num_steps=num_steps,
                    carbon_intensity_kg_per_kwh=carbon_intensity_kg_per_kwh,
                )
                if name.startswith("OSPF"):
                    ospf_energy_kwh = run["total_energy_kwh"]
                step_runs.append((name, run))

            for name, run in step_runs:
                if ospf_energy_kwh is not None:
                    run["saving_vs_ospf_pct"] = energy_savings_percent(ospf_energy_kwh, run["total_energy_kwh"])
                    run["carbon_savings_kg"] = carbon_savings_kg(
                        ospf_energy_kwh, run["total_energy_kwh"], carbon_intensity_kg_per_kwh
                    )
                else:
                    run["saving_vs_ospf_pct"] = None
                    run["carbon_savings_kg"] = None
                per_agent_runs[name].append(run)

    agent_summaries: Dict[str, Any] = {}
    for name, _, _ in agents:
        agent_summaries[name] = {
            "provenance": provenance_map[name],
            "checkpoint_identity": ckpt_identity_map[name],
            "metrics": summarize_across_seeds(per_agent_runs[name]),
            "runs": per_agent_runs[name],
        }

    return {
        "schema_version": 1,
        "metric_engine_version": METRIC_ENGINE_VERSION,
        "code_sha": get_code_sha(),
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "topology_type": topology_type,
        "green_mode": green_mode,
        "split": split_name,
        "seeds": list(seeds),
        "episode_steps": int(num_steps),
        "carbon_intensity_kg_per_kwh": float(carbon_intensity_kg_per_kwh),
        "simulated_energy_disclaimer": SIMULATED_ENERGY_DISCLAIMER,
        "real_abilene_status": check_real_abilene_availability(),
        "agents": agent_summaries,
    }


def run_bounded_smoke(output_path: Optional[Path] = None) -> Dict[str, Any]:
    """Bounded CPU smoke test verifying matched baseline + PPO + DQN evaluation without production training."""
    cfg = Rev08ExperimentConfig(
        topology_type="fattree_k4",
        train_seeds=(42,),
        validation_seeds=(60001, 60002),
        test_seeds=(70001, 70002),
        episode_steps=12,
        scenarios=({"name": "smoke_diurnal", "intensity": 0.65, "profile": "diurnal", "burst": False},),
    )
    verify_split_isolation(cfg)

    env = GreenNetworkEnv(topology_type=cfg.topology_type, max_steps_per_episode=cfg.episode_steps + 5)
    ppo_agent = GreenRLAgent(env=env, algo="PPO", device="cpu", seed=42, use_shield=False, auto_load=False)
    ppo_agent.model.learn(total_timesteps=128)
    ppo_agent.is_trained = True
    ppo_agent.policy_origin = "pure_rl"

    dqn_agent = GreenRLAgent(env=env, algo="DQN", device="cpu", seed=42, use_shield=False, auto_load=False)
    dqn_agent.model.learn(total_timesteps=128)
    dqn_agent.is_trained = True
    dqn_agent.policy_origin = "pure_rl"

    agents = [
        ("OSPF / ECMP", OSPFBaselineAgent(env=env), None),
        ("Static Diurnal", StaticHeuristicAgent(env=env), None),
        ("Load-Threshold Reactive", ThresholdLoadAgent(env=env), None),
        ("PPO (Pure RL Smoke)", ppo_agent, None),
        ("PPO + SafeFilter (Smoke)", SafeAgent(ppo_agent, env), None),
        ("DQN (Pure RL Smoke)", dqn_agent, None),
    ]

    val_report = run_matched_evaluation(
        agents,
        topology_type=cfg.topology_type,
        green_mode=cfg.green_mode,
        seeds=cfg.validation_seeds,
        split_name="validation",
        scenarios=cfg.scenarios,
        num_steps=cfg.episode_steps,
    )
    selected = select_safe_validation_candidate(
        val_report["agents"],
        max_sla_violation_pct=cfg.max_allowed_sla_violation_pct,
        max_loss_pct=cfg.max_allowed_loss_pct,
    )
    val_report["selected_safe_candidate"] = selected

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(val_report, indent=2), encoding="utf-8")
    return val_report


def main() -> None:
    parser = argparse.ArgumentParser(description="REV-08 Reproducible Experiment Infrastructure")
    parser.add_argument("--smoke", action="store_true", help="Run bounded CPU smoke evaluation (no production training)")
    parser.add_argument("--out", type=str, default=None, help="Optional isolated JSON output path for smoke results")
    args = parser.parse_args()

    cfg = Rev08ExperimentConfig()
    verify_split_isolation(cfg)
    abilene_status = check_real_abilene_availability()

    if args.smoke:
        out_path = Path(args.out) if args.out else None
        report = run_bounded_smoke(output_path=out_path)
        print(f"[+] REV-08 bounded CPU smoke complete | Split: {report['split']} | Selected safe candidate: {report['selected_safe_candidate']}")
        print(f"[*] BLOCKER-4 (Real Abilene): {abilene_status['blocker_4_status']} ({abilene_status['reason']})")
        for name, data in report["agents"].items():
            m = data["metrics"]
            sav = m["saving_vs_ospf_pct"]["mean"] if m["saving_vs_ospf_pct"] else 0.0
            sla = m["sla_violation_pct"]["max"] if m["sla_violation_pct"] else 0.0
            print(f"    - {name:<26} | provenance={data['provenance']:<12} | saving={sav:5.2f}% | worst_sla={sla:5.2f}%")
        return

    print("=== REV-08 PROPOSED EXPERIMENT MATRIX (DRY-RUN — AWAITING TEAM APPROVAL) ===")
    print(json.dumps({"config": asdict(cfg), "real_abilene_status": abilene_status, "code_sha": get_code_sha()}, indent=2))


if __name__ == "__main__":
    main()

