"""Multi-Topology, Multi-Seed, Multi-Milestone RL Model Selection Benchmark.

Evaluates PPO, DQN, and A2C across all three project topologies:
  - ``fattree_k4`` (k=4, 20 switches, 16 hosts)
  - ``fattree_k6`` (k=6, 45 switches, 54 hosts)
  - ``nsfnet``     (14 routers, 14 hosts)

For each ``(topology, algo, train_seed)``, trains a single continuous 100,000-step
trajectory on the leakage-free ``hybrid_dc`` ``train`` split while saving
checkpoints at ``15k``, ``30k``, ``50k``, and ``100k`` steps, then evaluates every
checkpoint (both ``Raw`` and ``+ SafeFilter``) on unseen ``test`` seeds across 5
calibrated traffic regimes, measuring:
  1. Energy savings (%) vs OSPF/ECMP
  2. QoS / SLA violation rate (%) & P95 delay (ms)
  3. Stability (switch toggles / flapping)
  4. Raw policy safety (SafeFilter override %)
  5. Multi-seed consistency (std across training seeds)
  6. Real-time inference latency (ms/step) & training wall time (s)

Outputs (isolated from protected ``models/``):
  - ``artifacts/model_selection_benchmark/<topology>/...`` (resumable checkpoints & eval cache)
  - ``results/model_selection_benchmark.json``
  - ``results/MODEL_SELECTION_REPORT.md``
  - ``results/figures/model_selection_step_curves.png``
  - ``results/figures/model_selection_scorecard.png``
  - ``results/figures/model_selection_pareto_all_topos.png``
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import datetime as _dt
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

if sys.platform.startswith("win"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import A2C, DQN, PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from sb3_contrib import MaskablePPO, QRDQN
from sb3_contrib.common.wrappers import ActionMasker
import torch

from scripts.run_academic_rl_benchmark import (
    AcademicTrainingRandomizer,
    DEFAULT_TEST_SEEDS,
    SB3PolicyAdapter,
    bootstrap_ci_95,
    build_academic_regimes,
    paired_statistical_comparison,
)
from src.agents.baselines import (
    ElasticTreeGreedyAgent,
    OSPFBaselineAgent,
    StaticHeuristicAgent,
    ThresholdLoadAgent,
)
from src.agents.hybrid_dc_pipeline import (
    _extract_action,
    load_hybrid_dc_splits,
)
from src.config import get_config_section
from src.data.dc_traffic_loader import validate_seed_for_split
from src.env.green_network_env import GreenNetworkEnv
from src.metrics import EpisodeMetricsAccumulator


TOPOLOGY_SPECS: Dict[str, Dict[str, Any]] = {
    "fattree_k4": {"k": 4, "label": "Fat-Tree k=4"},
    "fattree_k6": {"k": 6, "label": "Fat-Tree k=6"},
    "nsfnet": {"k": 4, "label": "NSFNET (WAN)"},
}

DEFAULT_TOPOLOGIES: Tuple[str, ...] = ("fattree_k6", "fattree_k4", "nsfnet")
DEFAULT_ALGOS: Tuple[str, ...] = ("PPO", "DQN", "A2C", "MASKABLEPPO", "QRDQN")
ALGO_DISPLAY: Dict[str, str] = {
    "PPO": "PPO",
    "DQN": "DQN",
    "A2C": "A2C",
    "MASKABLEPPO": "MaskablePPO",
    "QRDQN": "QRDQN",
}
ALGO_COLORS: Dict[str, str] = {
    "PPO": "#1B4332",
    "DQN": "#1D4ED8",
    "A2C": "#D97706",
    "MASKABLEPPO": "#7C3AED",
    "QRDQN": "#0891B2",
}
ALGO_MARKERS: Dict[str, str] = {
    "PPO": "o",
    "DQN": "s",
    "A2C": "^",
    "MASKABLEPPO": "P",
    "QRDQN": "D",
}
DEFAULT_TRAIN_SEEDS: Tuple[int, ...] = (42, 123, 456)
DEFAULT_MILESTONES: Tuple[Tuple[str, int], ...] = (
    ("15k", 15_000),
    ("30k", 30_000),
    ("50k", 50_000),
    ("100k", 100_000),
)

SCORECARD_WEIGHTS: Dict[str, float] = {
    "energy_savings": 0.25,
    "sla_protection": 0.25,
    "stability": 0.20,
    "raw_safety": 0.15,
    "seed_consistency": 0.10,
    "inference_speed": 0.05,
}


def _configure_worker_threads() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


def _mask_fn(env: gym.Env) -> np.ndarray:
    """Causal feasibility action mask for MaskablePPO."""
    return np.asarray(env.unwrapped.action_mask(), dtype=bool)


class MaskablePolicyAdapter:
    """Inference adapter for MaskablePPO that passes the causal env action mask."""

    def __init__(self, model: Any, name: str) -> None:
        self.model = model
        self.name = name

    def predict(
        self,
        observation: np.ndarray,
        deterministic: bool = True,
        action_masks: Optional[np.ndarray] = None,
    ) -> int:
        action, _ = self.model.predict(
            observation,
            deterministic=deterministic,
            action_masks=action_masks,
        )
        if isinstance(action, np.ndarray):
            return int(action.item())
        return int(action)


def _measure_inference_ms(
    model: Any,
    obs_shape: Tuple[int, ...],
    n_iters: int = 200,
    is_maskable: bool = False,
    n_actions: int = 8,
) -> float:
    """Measures mean deterministic inference latency in milliseconds per step."""
    rng = np.random.default_rng(2026)
    samples = rng.uniform(0.0, 1.0, size=(n_iters, *obs_shape)).astype(np.float32)
    mask = np.ones(n_actions, dtype=bool) if is_maskable else None
    # Warm-up
    for i in range(min(10, n_iters)):
        if is_maskable:
            model.predict(samples[i], deterministic=True, action_masks=mask)
        else:
            model.predict(samples[i], deterministic=True)
    t0 = time.perf_counter()
    for i in range(n_iters):
        if is_maskable:
            model.predict(samples[i], deterministic=True, action_masks=mask)
        else:
            model.predict(samples[i], deterministic=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return round(elapsed_ms / max(1, n_iters), 4)


def _make_eval_env(
    topology_type: str,
    k: int,
    eval_steps: int,
    temporal_split: Any,
    empirical_cdf: Any,
    use_safety_filter: bool,
) -> GreenNetworkEnv:
    saf_cfg = get_config_section("safety")
    return GreenNetworkEnv(
        topology_type=topology_type,
        k=k,
        max_steps_per_episode=eval_steps + 5,
        training_mode=False,
        traffic_source="hybrid_dc",
        traffic_split="test",
        hybrid_temporal_split=temporal_split,
        hybrid_empirical_cdf=empirical_cdf,
        hybrid_profile="hybrid_dc",
        use_safety_filter=bool(use_safety_filter),
        safety_headroom=float(saf_cfg["safety_headroom"]),
    )


def _eval_on_reused_env(
    env: GreenNetworkEnv,
    agent: Any,
    regime: Mapping[str, Any],
    baseline_energy_kwh: Optional[float] = None,
) -> Dict[str, Any]:
    """Fast bit-identical regime evaluator reusing a pre-built GreenNetworkEnv."""
    split_name = str(regime["split"])
    seed = validate_seed_for_split(int(regime["seed"]), split_name)
    steps = int(regime["steps"])

    obs, _ = env.reset(
        seed=seed,
        options={
            "intensity": float(regime["intensity"]),
            "profile": str(regime["profile"]),
            "burst": bool(regime["burst"]),
            "step": int(regime["step"]),
        },
    )
    if hasattr(agent, "reset") and callable(agent.reset):
        try:
            agent.reset()
        except TypeError:
            pass

    ci_kg_per_kwh = float(env.power_model.profile.base_carbon_intensity_g_per_kwh) / 1000.0
    acc = EpisodeMetricsAccumulator(
        step_duration_s=env.step_duration_s,
        carbon_intensity_kg_per_kwh=ci_kg_per_kwh,
    )

    overrides = 0
    applied_actions: List[int] = []
    max_utils: List[float] = []
    step_savings: List[float] = []
    switch_toggles = 0
    prev_active: Optional[frozenset] = None

    for _ in range(steps):
        if isinstance(agent, MaskablePolicyAdapter):
            mask = np.asarray(env.action_mask(), dtype=bool)
            requested = agent.predict(obs, deterministic=True, action_masks=mask)
        else:
            requested = _extract_action(agent, obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(requested)

        applied = int(env.current_action)
        applied_actions.append(applied)
        if bool(info.get("action_overridden", applied != requested)):
            overrides += 1

        cur_active = frozenset(info.get("active_cores", []))
        if prev_active is not None:
            switch_toggles += len(prev_active.symmetric_difference(cur_active))
        prev_active = cur_active

        max_utils.append(float(info["max_utilization"]))
        step_savings.append(float(info["energy_savings_percent"]))

        acc.record_step(
            power_w=float(info["total_power_w"]),
            transition_energy_j=float(info["transition_energy_j"]),
            offered_mbps=float(info.get("offered_mbps", info["total_demand_mbps"])),
            delivered_mbps=float(info.get("delivered_mbps_raw", info["delivered_mbps"])),
            dropped_mbps=float(info.get("lost_mbps", 0.0)),
            flow_delays_ms=env.last_flow_delays,
            flow_weights_mbps=env.last_flow_weights,
            step_avg_delay_ms=float(info["avg_delay_ms"]),
            sla_violation=bool(info["sla_violation"]),
            congested_links=int(info["congested_links_count"]),
            reward=float(reward),
            duration_s=float(info.get("step_duration_s", env.step_duration_s)),
        )
        if terminated or truncated:
            break

    unified = acc.summarize(baseline_energy_kwh=baseline_energy_kwh)
    executed_steps = max(1, int(unified["steps"]))
    return {
        "regime": str(regime["name"]),
        "split": split_name,
        "seed": seed,
        "steps": int(unified["steps"]),
        "mean_power_w": round(float(unified["mean_power_w"]), 3),
        "total_energy_kwh": round(float(unified["total_energy_kwh"]), 6),
        "energy_savings_percent": (
            round(float(unified["energy_savings_percent"]), 3)
            if unified["energy_savings_percent"] is not None
            else round(float(np.mean(step_savings)), 3)
        ),
        "mean_delay_ms": round(float(unified["weighted_mean_delay_ms"] or 0.0), 4),
        "p95_delay_ms": round(float(unified["p95_delay_ms"] or 0.0), 4),
        "packet_loss_percent": round(float(unified["packet_loss_percent"] or 0.0), 4),
        "sla_violation_rate_percent": round(float(unified["sla_violation_rate"]) * 100.0, 2),
        "switch_toggles": int(info.get("episode_switch_toggles", switch_toggles)),
        "override_rate_percent": round(100.0 * overrides / executed_steps, 2),
        "cumulative_reward": round(float(unified["cumulative_reward"]), 3),
        "max_utilization_percent": round(100.0 * float(max(max_utils)) if max_utils else 0.0, 2),
    }


def _eval_baselines_for_topology(
    topology_type: str,
    k: int,
    test_seeds: Sequence[int],
    eval_steps: int,
    cache_path: Path,
) -> Dict[str, Any]:
    """Evaluates OSPF, ElasticTree-Greedy, Threshold, StaticHeuristic on unseen test split."""
    if cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    cdf, _trace, splits = load_hybrid_dc_splits(
        trace_kind="alibaba_envelope",
        cdf_profile="dctcp_web_search",
        allow_cdf_fallback=True,
    )
    test_split = splits["test"]
    test_regimes = build_academic_regimes("test", test_split, test_seeds, eval_steps=eval_steps)

    eval_env = _make_eval_env(topology_type, k, eval_steps, test_split, cdf, use_safety_filter=False)

    ospf_agent = OSPFBaselineAgent(env=eval_env)
    ospf_episodes: List[Dict[str, Any]] = []
    ospf_energy_map: Dict[str, float] = {}
    for reg in test_regimes:
        res = _eval_on_reused_env(eval_env, ospf_agent, reg, baseline_energy_kwh=None)
        res["energy_savings_percent"] = 0.0
        ospf_episodes.append(res)
        ospf_energy_map[f"{reg['name']}::{reg['seed']}"] = float(res["total_energy_kwh"])

    baseline_builders = {
        "ElasticTree-Greedy (NSDI'10)": lambda e: ElasticTreeGreedyAgent(env=e),
        "Threshold": lambda e: ThresholdLoadAgent(env=e),
        "Static Heuristic": lambda e: StaticHeuristicAgent(env=e),
    }

    baselines: Dict[str, List[Dict[str, Any]]] = {"OSPF (ECMP)": ospf_episodes}
    for name, builder in baseline_builders.items():
        eps: List[Dict[str, Any]] = []
        for reg in test_regimes:
            base_e = ospf_energy_map[f"{reg['name']}::{reg['seed']}"]
            agent = builder(eval_env)
            res = _eval_on_reused_env(eval_env, agent, reg, baseline_energy_kwh=base_e)
            eps.append(res)
        baselines[name] = eps

    payload = {
        "topology": topology_type,
        "k": k,
        "test_seeds": [int(s) for s in test_seeds],
        "eval_steps": int(eval_steps),
        "ospf_energy_map": ospf_energy_map,
        "baselines": baselines,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _run_single_trajectory_worker(job: Dict[str, Any]) -> Dict[str, Any]:
    """Worker: trains one (topology, algo, seed) across all milestones & evaluates each."""
    _configure_worker_threads()

    topology_type: str = str(job["topology"])
    k: int = int(job["k"])
    algo: str = str(job["algo"]).upper()
    train_seed: int = int(job["train_seed"])
    milestones: List[Tuple[str, int]] = [(str(lbl), int(st)) for lbl, st in job["milestones"]]
    test_seeds: List[int] = [int(s) for s in job["test_seeds"]]
    eval_steps: int = int(job["eval_steps"])
    episode_steps: int = int(job["episode_steps"])
    out_dir = Path(job["out_dir"])
    ospf_energy_map: Dict[str, float] = dict(job["ospf_energy_map"])

    run_dir = out_dir / topology_type / f"{algo.lower()}_seed{train_seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_cache = run_dir / "trajectory_eval.json"

    if summary_cache.is_file():
        cached = json.loads(summary_cache.read_text(encoding="utf-8"))
        cached_labels = set(cached.get("milestones", {}).keys())
        expected_labels = {lbl for lbl, _ in milestones}
        if expected_labels.issubset(cached_labels):
            print(f"[CACHE] {topology_type} | {algo} | seed={train_seed} already complete.", flush=True)
            return cached

    validate_seed_for_split(train_seed, "train")
    cdf, _trace, splits = load_hybrid_dc_splits(
        trace_kind="alibaba_envelope",
        cdf_profile="dctcp_web_search",
        allow_cdf_fallback=True,
    )
    train_split = splits["train"]
    test_split = splits["test"]
    train_split.assert_disjoint(splits["val"])
    train_split.assert_disjoint(test_split)

    test_regimes = build_academic_regimes("test", test_split, test_seeds, eval_steps=eval_steps)

    agents_cfg = get_config_section("agents")
    gamma_val = float(agents_cfg["gamma"])
    lr_default = float(agents_cfg["learning_rate"])

    def _make_train_env() -> gym.Env:
        base = GreenNetworkEnv(
            topology_type=topology_type,
            k=k,
            max_steps_per_episode=episode_steps,
            training_mode=True,
            traffic_source="hybrid_dc",
            traffic_split="train",
            hybrid_temporal_split=train_split,
            hybrid_empirical_cdf=cdf,
            hybrid_profile="hybrid_dc",
            use_safety_filter=False,
        )
        wrapped: gym.Env = Monitor(AcademicTrainingRandomizer(base, rng_seed=train_seed + 1000))
        if algo == "MASKABLEPPO":
            wrapped = ActionMasker(wrapped, _mask_fn)
        return wrapped

    vec_env: Any = DummyVecEnv([_make_train_env])
    obs_shape = tuple(int(d) for d in vec_env.observation_space.shape)
    if algo in {"PPO", "A2C", "MASKABLEPPO"}:
        vec_env = VecNormalize(
            vec_env,
            training=True,
            norm_obs=False,
            norm_reward=True,
            clip_reward=float("inf"),
            gamma=gamma_val,
        )

    if algo == "PPO":
        ppo_cfg = agents_cfg["ppo"]
        model: Any = PPO(
            policy="MlpPolicy",
            env=vec_env,
            learning_rate=float(ppo_cfg["learning_rate"]),
            n_steps=int(ppo_cfg["n_steps"]),
            batch_size=int(ppo_cfg["batch_size"]),
            n_epochs=int(ppo_cfg["n_epochs"]),
            gamma=gamma_val,
            gae_lambda=float(ppo_cfg["gae_lambda"]),
            clip_range=float(ppo_cfg["clip_range"]),
            ent_coef=float(ppo_cfg["ent_coef"]),
            policy_kwargs={"net_arch": ppo_cfg["net_arch"]},
            verbose=0,
            seed=train_seed,
            device="cpu",
        )
    elif algo == "MASKABLEPPO":
        ppo_cfg = agents_cfg["ppo"]
        model = MaskablePPO(
            policy="MlpPolicy",
            env=vec_env,
            learning_rate=float(ppo_cfg["learning_rate"]),
            n_steps=int(ppo_cfg["n_steps"]),
            batch_size=int(ppo_cfg["batch_size"]),
            n_epochs=int(ppo_cfg["n_epochs"]),
            gamma=gamma_val,
            gae_lambda=float(ppo_cfg["gae_lambda"]),
            clip_range=float(ppo_cfg["clip_range"]),
            ent_coef=float(ppo_cfg["ent_coef"]),
            policy_kwargs={"net_arch": ppo_cfg["net_arch"]},
            verbose=0,
            seed=train_seed,
            device="cpu",
        )
    elif algo == "DQN":
        dqn_cfg = agents_cfg["dqn"]
        model = DQN(
            policy="MlpPolicy",
            env=vec_env,
            learning_rate=float(dqn_cfg["learning_rate"]),
            buffer_size=int(dqn_cfg["buffer_size"]),
            learning_starts=int(dqn_cfg["learning_starts"]),
            batch_size=int(dqn_cfg["batch_size"]),
            tau=float(dqn_cfg["tau"]),
            gamma=gamma_val,
            train_freq=int(dqn_cfg["train_freq"]),
            gradient_steps=int(dqn_cfg["gradient_steps"]),
            target_update_interval=int(dqn_cfg["target_update_interval"]),
            exploration_fraction=float(dqn_cfg["exploration_fraction"]),
            exploration_initial_eps=float(dqn_cfg["exploration_initial_eps"]),
            exploration_final_eps=float(dqn_cfg["exploration_final_eps"]),
            policy_kwargs={"net_arch": dqn_cfg["net_arch"]},
            verbose=0,
            seed=train_seed,
            device="cpu",
        )
    elif algo == "QRDQN":
        dqn_cfg = agents_cfg["dqn"]
        model = QRDQN(
            policy="MlpPolicy",
            env=vec_env,
            learning_rate=float(dqn_cfg["learning_rate"]),
            buffer_size=int(dqn_cfg["buffer_size"]),
            learning_starts=int(dqn_cfg["learning_starts"]),
            batch_size=int(dqn_cfg["batch_size"]),
            tau=float(dqn_cfg["tau"]),
            gamma=gamma_val,
            train_freq=int(dqn_cfg["train_freq"]),
            gradient_steps=int(dqn_cfg["gradient_steps"]),
            target_update_interval=int(dqn_cfg["target_update_interval"]),
            exploration_fraction=float(dqn_cfg["exploration_fraction"]),
            exploration_initial_eps=float(dqn_cfg["exploration_initial_eps"]),
            exploration_final_eps=float(dqn_cfg["exploration_final_eps"]),
            policy_kwargs={"net_arch": dqn_cfg["net_arch"]},
            verbose=0,
            seed=train_seed,
            device="cpu",
        )
    elif algo == "A2C":
        ppo_cfg = agents_cfg["ppo"]
        model = A2C(
            policy="MlpPolicy",
            env=vec_env,
            learning_rate=lr_default,
            n_steps=32,
            gamma=gamma_val,
            gae_lambda=float(ppo_cfg["gae_lambda"]),
            ent_coef=float(ppo_cfg["ent_coef"]),
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs={"net_arch": ppo_cfg["net_arch"]},
            verbose=0,
            seed=train_seed,
            device="cpu",
        )
    else:
        raise ValueError(f"Unsupported algo: {algo}")

    print(
        f"[START] {topology_type} | {algo} | seed={train_seed} -> milestones={[m[0] for m in milestones]}",
        flush=True,
    )

    eval_env_raw = _make_eval_env(topology_type, k, eval_steps, test_split, cdf, use_safety_filter=False)
    eval_env_safe = _make_eval_env(topology_type, k, eval_steps, test_split, cdf, use_safety_filter=True)

    milestone_results: Dict[str, Any] = {}
    prev_steps = 0
    t_train_start = time.perf_counter()

    for label, target_steps in milestones:
        delta = max(1, target_steps - prev_steps)
        model.learn(
            total_timesteps=delta,
            reset_num_timesteps=(prev_steps == 0),
        )
        cum_train_sec = round(time.perf_counter() - t_train_start, 2)
        actual_steps = int(model.num_timesteps)
        prev_steps = target_steps

        ckpt_path = run_dir / f"{algo.lower()}_{label}.zip"
        model.save(str(ckpt_path))
        if isinstance(vec_env, VecNormalize):
            vec_env.save(str(run_dir / f"{algo.lower()}_{label}_vecnormalize.pkl"))

        inf_ms = _measure_inference_ms(
            model,
            obs_shape,
            n_iters=200,
            is_maskable=(algo == "MASKABLEPPO"),
            n_actions=int(vec_env.action_space.n),
        )

        adapter: Any = (
            MaskablePolicyAdapter(model, f"{algo}_{label}_s{train_seed}")
            if algo == "MASKABLEPPO"
            else SB3PolicyAdapter(model, f"{algo}_{label}_s{train_seed}")
        )
        raw_eps: List[Dict[str, Any]] = []
        safe_eps: List[Dict[str, Any]] = []
        for reg in test_regimes:
            base_e = ospf_energy_map[f"{reg['name']}::{reg['seed']}"]
            raw_eps.append(_eval_on_reused_env(eval_env_raw, adapter, reg, baseline_energy_kwh=base_e))
            safe_eps.append(_eval_on_reused_env(eval_env_safe, adapter, reg, baseline_energy_kwh=base_e))

        milestone_results[label] = {
            "target_steps": int(target_steps),
            "actual_steps": int(actual_steps),
            "train_time_sec": cum_train_sec,
            "inference_ms_per_step": inf_ms,
            "checkpoint_path": str(ckpt_path.relative_to(ROOT)),
            "raw_episodes": raw_eps,
            "safe_episodes": safe_eps,
        }
        mean_save = float(np.mean([e["energy_savings_percent"] for e in safe_eps]))
        mean_sla = float(np.mean([e["sla_violation_rate_percent"] for e in safe_eps]))
        mean_tog = float(np.mean([e["switch_toggles"] for e in safe_eps]))
        mean_ovr = float(np.mean([e["override_rate_percent"] for e in safe_eps]))
        print(
            f"[STEP ] {topology_type} | {algo:3s} | seed={train_seed} | {label:4s} "
            f"({cum_train_sec:6.1f}s) -> Save={mean_save:5.2f}%, SLA={mean_sla:5.2f}%, "
            f"Tog={mean_tog:5.2f}, Ovr={mean_ovr:5.2f}%, Inf={inf_ms:.3f}ms",
            flush=True,
        )

    vec_env.close()

    result_payload = {
        "topology": topology_type,
        "k": k,
        "algo": algo,
        "train_seed": train_seed,
        "milestones": milestone_results,
    }
    summary_cache.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
    print(f"[DONE ] {topology_type} | {algo} | seed={train_seed}", flush=True)
    return result_payload


# --------------------------------------------------------------------------- #
# Aggregation, 6-Criteria Scorecard & Statistical Evidence
# --------------------------------------------------------------------------- #


def _summarize_episodes(episodes: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    metrics = [
        "mean_power_w",
        "energy_savings_percent",
        "mean_delay_ms",
        "p95_delay_ms",
        "packet_loss_percent",
        "sla_violation_rate_percent",
        "switch_toggles",
        "override_rate_percent",
        "cumulative_reward",
    ]
    out: Dict[str, Any] = {"n_episodes": len(episodes)}
    for m in metrics:
        out[m] = bootstrap_ci_95([float(e.get(m, 0.0)) for e in episodes])
    return out


def _normalize_higher_better(values: Mapping[str, float]) -> Dict[str, float]:
    vals = list(values.values())
    lo, hi = min(vals), max(vals)
    if hi - lo <= 1e-9:
        return {k: 1.0 for k in values}
    return {k: float((v - lo) / (hi - lo)) for k, v in values.items()}


def _normalize_lower_better(values: Mapping[str, float]) -> Dict[str, float]:
    vals = list(values.values())
    lo, hi = min(vals), max(vals)
    if hi - lo <= 1e-9:
        return {k: 1.0 for k in values}
    return {k: float((hi - v) / (hi - lo)) for k, v in values.items()}


def compute_topology_analysis(
    topology: str,
    baseline_data: Mapping[str, Any],
    trajectories: Sequence[Mapping[str, Any]],
    algos: Sequence[str],
    milestone_labels: Sequence[str],
) -> Dict[str, Any]:
    """Aggregates multi-seed trajectories, builds 6-criteria scorecard & stats."""
    baseline_summaries = {
        name: _summarize_episodes(eps) for name, eps in baseline_data["baselines"].items()
    }
    ospf_sla = float(baseline_summaries["OSPF (ECMP)"]["sla_violation_rate_percent"]["mean"])

    # Organize episodes by (algo, milestone)
    cells: Dict[str, Dict[str, Any]] = {}
    for algo in algos:
        for lbl in milestone_labels:
            key = f"{algo}_{lbl}"
            matching = [t for t in trajectories if t["algo"] == algo]
            raw_eps_all: List[Dict[str, Any]] = []
            safe_eps_all: List[Dict[str, Any]] = []
            per_seed_safe_save: List[float] = []
            per_seed_safe_reward: List[float] = []
            train_times: List[float] = []
            inf_times: List[float] = []

            for traj in matching:
                m_data = traj["milestones"][lbl]
                raw_eps_all.extend(m_data["raw_episodes"])
                safe_eps_all.extend(m_data["safe_episodes"])
                per_seed_safe_save.append(
                    float(np.mean([e["energy_savings_percent"] for e in m_data["safe_episodes"]]))
                )
                per_seed_safe_reward.append(
                    float(np.mean([e["cumulative_reward"] for e in m_data["safe_episodes"]]))
                )
                train_times.append(float(m_data["train_time_sec"]))
                inf_times.append(float(m_data["inference_ms_per_step"]))

            raw_sum = _summarize_episodes(raw_eps_all)
            safe_sum = _summarize_episodes(safe_eps_all)
            seed_save_std = float(np.std(per_seed_safe_save, ddof=1)) if len(per_seed_safe_save) > 1 else 0.0
            seed_rew_std = float(np.std(per_seed_safe_reward, ddof=1)) if len(per_seed_safe_reward) > 1 else 0.0

            cells[key] = {
                "algo": algo,
                "milestone": lbl,
                "n_train_seeds": len(matching),
                "train_time_sec_mean": round(float(np.mean(train_times)), 2),
                "inference_ms_mean": round(float(np.mean(inf_times)), 4),
                "seed_savings_std": round(seed_save_std, 4),
                "seed_reward_std": round(seed_rew_std, 4),
                "raw": raw_sum,
                "safe": safe_sum,
                "safe_episodes": safe_eps_all,
                "raw_episodes": raw_eps_all,
            }

    # 6-Criteria Scorecard across all (algo, milestone) candidates
    energy_map = {k: c["safe"]["energy_savings_percent"]["mean"] for k, c in cells.items()}
    sla_excess_map = {
        k: max(0.0, c["safe"]["sla_violation_rate_percent"]["mean"] - ospf_sla)
        for k, c in cells.items()
    }
    toggle_map = {k: c["safe"]["switch_toggles"]["mean"] for k, c in cells.items()}
    override_map = {k: c["safe"]["override_rate_percent"]["mean"] for k, c in cells.items()}
    consistency_map = {k: c["seed_savings_std"] + 0.01 * c["seed_reward_std"] for k, c in cells.items()}
    speed_map = {k: c["inference_ms_mean"] for k, c in cells.items()}

    n_energy = _normalize_higher_better(energy_map)
    n_sla = _normalize_lower_better(sla_excess_map)
    n_stab = _normalize_lower_better(toggle_map)
    n_raw = _normalize_lower_better(override_map)
    n_cons = _normalize_lower_better(consistency_map)
    n_spd = _normalize_lower_better(speed_map)

    scorecard: Dict[str, Dict[str, Any]] = {}
    for k in cells:
        comp = (
            SCORECARD_WEIGHTS["energy_savings"] * n_energy[k]
            + SCORECARD_WEIGHTS["sla_protection"] * n_sla[k]
            + SCORECARD_WEIGHTS["stability"] * n_stab[k]
            + SCORECARD_WEIGHTS["raw_safety"] * n_raw[k]
            + SCORECARD_WEIGHTS["seed_consistency"] * n_cons[k]
            + SCORECARD_WEIGHTS["inference_speed"] * n_spd[k]
        )
        scorecard[k] = {
            "algo": cells[k]["algo"],
            "milestone": cells[k]["milestone"],
            "composite_score_100": round(comp * 100.0, 2),
            "subscores": {
                "energy_savings": round(n_energy[k] * 100.0, 1),
                "sla_protection": round(n_sla[k] * 100.0, 1),
                "stability": round(n_stab[k] * 100.0, 1),
                "raw_safety": round(n_raw[k] * 100.0, 1),
                "seed_consistency": round(n_cons[k] * 100.0, 1),
                "inference_speed": round(n_spd[k] * 100.0, 1),
            },
        }

    ranked_keys = sorted(scorecard.keys(), key=lambda x: scorecard[x]["composite_score_100"], reverse=True)
    winner_key = ranked_keys[0]

    # Best milestone per algo
    best_per_algo: Dict[str, str] = {}
    for algo in algos:
        algo_keys = [k for k in ranked_keys if cells[k]["algo"] == algo]
        best_per_algo[algo] = algo_keys[0]

    # Paired statistical tests: Winner vs Baselines & vs Best of other algos
    # Pair by (regime, test_seed) averaging across training seeds for RL
    def _mean_by_ep_key(eps: Sequence[Mapping[str, Any]], metric: str) -> Dict[Tuple[str, int], float]:
        buckets: Dict[Tuple[str, int], List[float]] = {}
        for e in eps:
            ek = (str(e["regime"]), int(e["seed"]))
            buckets.setdefault(ek, []).append(float(e.get(metric, 0.0)))
        return {ek: float(np.mean(vs)) for ek, vs in buckets.items()}

    stat_metrics = [
        "energy_savings_percent",
        "sla_violation_rate_percent",
        "mean_delay_ms",
        "switch_toggles",
        "override_rate_percent",
        "cumulative_reward",
    ]
    winner_eps = cells[winner_key]["safe_episodes"]
    stat_comparisons: Dict[str, Dict[str, Any]] = {}

    refs: List[Tuple[str, Sequence[Mapping[str, Any]]]] = [
        ("OSPF (ECMP)", baseline_data["baselines"]["OSPF (ECMP)"]),
        ("ElasticTree-Greedy (NSDI'10)", baseline_data["baselines"]["ElasticTree-Greedy (NSDI'10)"]),
    ]
    for other_algo in algos:
        other_best = best_per_algo[other_algo]
        if other_best != winner_key:
            refs.append((f"{other_best} (+SafeFilter)", cells[other_best]["safe_episodes"]))

    for ref_name, ref_eps in refs:
        comp_block: Dict[str, Any] = {}
        for m in stat_metrics:
            w_map = _mean_by_ep_key(winner_eps, m)
            r_map = _mean_by_ep_key(ref_eps, m)
            common_keys = sorted(set(w_map.keys()) & set(r_map.keys()))
            x = [w_map[ck] for ck in common_keys]
            y = [r_map[ck] for ck in common_keys]
            comp_block[m] = paired_statistical_comparison(x, y)
        stat_comparisons[f"{winner_key} vs {ref_name}"] = comp_block

    # Strip heavy episode lists before returning JSON-friendly summary
    compact_cells = {
        k: {ck: cv for ck, cv in c.items() if ck not in {"safe_episodes", "raw_episodes"}}
        for k, c in cells.items()
    }

    return {
        "topology": topology,
        "label": TOPOLOGY_SPECS[topology]["label"],
        "baselines": baseline_summaries,
        "cells": compact_cells,
        "scorecard": scorecard,
        "ranked_candidates": ranked_keys,
        "winner": winner_key,
        "best_per_algo": best_per_algo,
        "statistical_comparisons": stat_comparisons,
    }


# --------------------------------------------------------------------------- #
# 300-DPI Publication Charts
# --------------------------------------------------------------------------- #


def plot_step_curves(
    topo_analyses: Mapping[str, Mapping[str, Any]],
    topologies: Sequence[str],
    algos: Sequence[str],
    milestone_labels: Sequence[str],
    out_path: Path,
) -> None:
    """Plots Energy Savings, Switch Toggles, and SafeFilter Override vs Steps across all topologies."""
    colors = ALGO_COLORS
    markers = ALGO_MARKERS
    x = np.arange(len(milestone_labels))

    n_topos = len(topologies)
    fig, axes = plt.subplots(n_topos, 3, figsize=(15, 4.2 * n_topos), dpi=300, squeeze=False)

    col_specs = [
        ("energy_savings_percent", "Enerji Tasarrufu (%) [+SafeFilter]", True),
        ("switch_toggles", "Switch Toggle (Kararlılık, ↓ İyi)", False),
        ("override_rate_percent", "SafeFilter Override (%) (↓ Ham Güvenlik)", False),
    ]

    for r_idx, topo in enumerate(topologies):
        ta = topo_analyses[topo]
        et_save = ta["baselines"]["ElasticTree-Greedy (NSDI'10)"]["energy_savings_percent"]["mean"]
        et_tog = ta["baselines"]["ElasticTree-Greedy (NSDI'10)"]["switch_toggles"]["mean"]

        for c_idx, (metric, col_title, is_energy) in enumerate(col_specs):
            ax = axes[r_idx, c_idx]
            for algo in algos:
                disp = ALGO_DISPLAY.get(algo, algo)
                ys = [ta["cells"][f"{algo}_{lbl}"]["safe"][metric]["mean"] for lbl in milestone_labels]
                lo = [ta["cells"][f"{algo}_{lbl}"]["safe"][metric]["ci_low"] for lbl in milestone_labels]
                hi = [ta["cells"][f"{algo}_{lbl}"]["safe"][metric]["ci_high"] for lbl in milestone_labels]
                ax.plot(x, ys, label=f"{disp} + SafeFilter", color=colors.get(algo, "#374151"), marker=markers.get(algo, "o"), linewidth=2.2)
                ax.fill_between(x, lo, hi, color=colors.get(algo, "#374151"), alpha=0.10)

            if is_energy:
                ax.axhline(et_save, color="#6B7280", linestyle="--", linewidth=1.3, label="ElasticTree-Greedy")
            elif metric == "switch_toggles":
                ax.axhline(et_tog, color="#6B7280", linestyle="--", linewidth=1.3, label="ElasticTree-Greedy")

            ax.set_xticks(x)
            ax.set_xticklabels(milestone_labels)
            ax.grid(True, linestyle=":", alpha=0.5)
            if r_idx == 0:
                ax.set_title(col_title, fontsize=11, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(f"{ta['label']}", fontsize=11, fontweight="bold")
            if r_idx == n_topos - 1:
                ax.set_xlabel("Eğitim Adımı", fontsize=10)
            if r_idx == 0 and c_idx == 0:
                ax.legend(fontsize=8, loc="best")

    fig.suptitle(
        "GreenNet-RL — Tüm Topolojilerde Çoklu-RL Eğitim Adımı Analizi (15k–100k, Çoklu Tohum)",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_scorecard(
    topo_analyses: Mapping[str, Mapping[str, Any]],
    topologies: Sequence[str],
    algos: Sequence[str],
    out_path: Path,
) -> None:
    """Plots the 6-criteria composite score of each algorithm's best milestone per topology."""
    colors = ALGO_COLORS
    fig, axes = plt.subplots(1, len(topologies), figsize=(6.2 * len(topologies), 5.0), dpi=300, squeeze=False)

    for idx, topo in enumerate(topologies):
        ax = axes[0, idx]
        ta = topo_analyses[topo]
        best_keys = [ta["best_per_algo"][a] for a in algos]
        scores = [ta["scorecard"][k]["composite_score_100"] for k in best_keys]
        labels = [f"{ALGO_DISPLAY.get(a, a)}\n({ta['best_per_algo'][a].split('_')[1]})" for a in algos]
        bars = ax.bar(labels, scores, color=[colors.get(a, "#374151") for a in algos], width=0.55, edgecolor="#111827", linewidth=0.8)

        winner_algo = ta["winner"].split("_")[0]
        for bar, sc, a in zip(bars, scores, algos):
            tag = " ★" if a == winner_algo else ""
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                sc + 1.2,
                f"{sc:.1f}{tag}",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )

        ax.set_ylim(0, 112)
        ax.set_title(f"{ta['label']}\nKazanan: {ta['winner']}", fontsize=11, fontweight="bold")
        if idx == 0:
            ax.set_ylabel("6 Kriterli Bileşik Skor (0–100)", fontsize=10, fontweight="bold")
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)

    fig.suptitle(
        "GreenNet-RL — 6 Kriterli Kanıtlı Ana Model Seçimi (Enerji, SLA, Kararlılık, Ham Güvenlik, Tutarlılık, Hız)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_pareto_all_topos(
    topo_analyses: Mapping[str, Mapping[str, Any]],
    topologies: Sequence[str],
    algos: Sequence[str],
    out_path: Path,
) -> None:
    """Plots Energy Savings vs Switch Toggles (annotated with SLA) across all topologies."""
    colors = ALGO_COLORS
    fig, axes = plt.subplots(1, len(topologies), figsize=(5.8 * len(topologies), 4.8), dpi=300, squeeze=False)

    for idx, topo in enumerate(topologies):
        ax = axes[0, idx]
        ta = topo_analyses[topo]

        # Baselines
        for bname, marker, col in [
            ("OSPF (ECMP)", "X", "#111827"),
            ("ElasticTree-Greedy (NSDI'10)", "D", "#059669"),
            ("Threshold", "v", "#DC2626"),
        ]:
            bs = ta["baselines"][bname]
            ax.scatter(
                bs["switch_toggles"]["mean"],
                bs["energy_savings_percent"]["mean"],
                s=95,
                marker=marker,
                color=col,
                zorder=5,
                label=bname,
            )

        for algo in algos:
            bk = ta["best_per_algo"][algo]
            c = ta["cells"][bk]["safe"]
            ax.scatter(
                c["switch_toggles"]["mean"],
                c["energy_savings_percent"]["mean"],
                s=130,
                marker="o",
                color=colors[algo],
                edgecolors="#111827",
                linewidth=1.2,
                zorder=6,
                label=f"{bk} + SafeFilter",
            )
            ax.annotate(
                f"{bk}\nSLA:{c['sla_violation_rate_percent']['mean']:.1f}%",
                (c["switch_toggles"]["mean"], c["energy_savings_percent"]["mean"]),
                textcoords="offset points",
                xytext=(6, -12),
                fontsize=8,
            )

        ax.set_title(ta["label"], fontsize=11, fontweight="bold")
        ax.set_xlabel("Switch Toggle (↓ Daha Kararlı)", fontsize=9.5)
        if idx == 0:
            ax.set_ylabel("Enerji Tasarrufu (%) (↑ Daha İyi)", fontsize=9.5, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=7.5, loc="best")

    fig.suptitle(
        "GreenNet-RL — Enerji Tasarrufu vs Kararlılık (Pareto) — Tüm Topolojiler",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Markdown Evidence Report
# --------------------------------------------------------------------------- #


def write_markdown_report(
    full_report: Mapping[str, Any],
    out_path: Path,
) -> None:
    meta = full_report["metadata"]
    topos: List[str] = list(meta["topologies"])
    algos: List[str] = list(meta["algos"])
    milestones: List[str] = [m[0] for m in meta["milestones"]]
    overall = full_report["overall_selection"]

    lines: List[str] = [
        "# GreenNet-RL — Çok Topolojili Kanıtlı Ana Model Seçimi Benchmark Raporu",
        "",
        f"**Oluşturulma Zamanı (UTC):** `{meta['generated_utc']}`  ",
        f"**Topolojiler:** `{', '.join(topos)}`  ",
        f"**Aday Modeller:** `{', '.join(algos)}`  ",
        f"**Eğitim Adım Durakları:** `{', '.join(milestones)}` (tek sürekli 100k yörünge üzerinden)  ",
        f"**Eğitim Tohumları:** `{meta['train_seeds']}` ({len(meta['train_seeds'])} ayrık eğitim tohumu)  ",
        f"**Görülmemiş Test Protokolü:** `{len(meta['test_seeds'])}` ayrık test tohumu × `5` kalibre `hybrid_dc` trafik rejimi × `{meta['eval_steps']}` adım (`{len(meta['test_seeds']) * 5}` epizot / tohum)  ",
        f"**Toplam Süre:** `{meta['total_wall_time_sec']:.1f} sn` ({meta['total_wall_time_sec'] / 60.0:.1f} dk)  ",
        "",
        "---",
        "",
        "## 1. Yönetici Özeti — Hangi Modeli Neden Ana Model Seçtik?",
        "",
        f"Tüm topolojiler (`{', '.join(topos)}`) üzerinde 6 kriterli karar matrisi ortalamasına göre **Genel Kazanan Algoritma: `{overall['overall_winner_algo']}`** (ortalama bileşik skor: **`{overall['algo_mean_composite_scores'][overall['overall_winner_algo']]:.2f} / 100`**).",
        "",
        "| Topoloji | Kazanan (Algoritma + Adım) | Bileşik Skor (/100) | Enerji Tasarrufu (%) | SLA İhlali (%) (OSPF) | Switch Toggle | SafeFilter Override (%) | Çıkarım (ms/adım) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    for topo in topos:
        ta = full_report["topologies"][topo]
        wk = ta["winner"]
        wc = ta["cells"][wk]
        ws = wc["safe"]
        ospf_sla = ta["baselines"]["OSPF (ECMP)"]["sla_violation_rate_percent"]["mean"]
        lines.append(
            f"| **{ta['label']}** | **`{wk}`** | **{ta['scorecard'][wk]['composite_score_100']:.2f}** | "
            f"{ws['energy_savings_percent']['mean']:.2f}% | "
            f"{ws['sla_violation_rate_percent']['mean']:.2f}% ({ospf_sla:.2f}%) | "
            f"{ws['switch_toggles']['mean']:.2f} | "
            f"{ws['override_rate_percent']['mean']:.2f}% | "
            f"{wc['inference_ms_mean']:.3f} |"
        )

    lines += [
        "",
        "### Algoritma Bazlı Genel Ortalama Skor (Tüm Topolojilerde En İyi Durak Ortalaması)",
        "",
        "| Algoritma | Ortalama Bileşik Skor (/100) | Kazandığı Topoloji Sayısı |",
        "|---|---:|---:|",
    ]
    for algo in sorted(algos, key=lambda a: overall["algo_mean_composite_scores"][a], reverse=True):
        lines.append(
            f"| **{algo}** | {overall['algo_mean_composite_scores'][algo]:.2f} | "
            f"{overall['algo_win_counts'][algo]} / {len(topos)} |"
        )

    lines += [
        "",
        "**Karar Matrisi Ağırlıkları:** Enerji Tasarrufu `%25`, SLA Koruması `%25`, Kararlılık (Switch Toggle) `%20`, Ham Politika Güvenliği (SafeFilter Override %) `%15`, Çoklu-Tohum Tutarlılığı `%10`, Çıkarım Hızı `%5`.",
        "",
        "---",
        "",
    ]

    # Per-topology detailed tables
    for idx, topo in enumerate(topos, start=2):
        ta = full_report["topologies"][topo]
        lines += [
            f"## {idx}. {ta['label']} (`{topo}`) — Detaylı Karşılaştırma",
            "",
            "### A. Referans (Baseline) Yöntemler",
            "",
            "| Politika | Ort. Güç (W) | Enerji Tasarrufu (%) | Ort. Gecikme (ms) | P95 Gecikme (ms) | SLA İhlali (%) | Switch Toggle |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for bname, bs in ta["baselines"].items():
            lines.append(
                f"| {bname} | {bs['mean_power_w']['mean']:.1f} | "
                f"{bs['energy_savings_percent']['mean']:.2f} | "
                f"{bs['mean_delay_ms']['mean']:.3f} | "
                f"{bs['p95_delay_ms']['mean']:.3f} | "
                f"{bs['sla_violation_rate_percent']['mean']:.2f} | "
                f"{bs['switch_toggles']['mean']:.2f} |"
            )

        lines += [
            "",
            "### B. Çoklu-RL (PPO / DQN / A2C / MaskablePPO / QRDQN) — 15k / 30k / 50k / 100k Karar Matrisi (+ SafeFilter)",
            "",
            "| Aday | Bileşik Skor | Tasarruf (%) [95% GA] | SLA (%) | P95 Gecikme (ms) | Toggle | Override (%) | Tohum Std (Tasarruf) | Çıkarım (ms) | Eğitim (sn) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for rk in ta["ranked_candidates"]:
            c = ta["cells"][rk]
            s = c["safe"]
            sc = ta["scorecard"][rk]["composite_score_100"]
            mark = " ★" if rk == ta["winner"] else ""
            lines.append(
                f"| **{rk}{mark}** | {sc:.2f} | "
                f"{s['energy_savings_percent']['mean']:.2f} [{s['energy_savings_percent']['ci_low']:.2f}, {s['energy_savings_percent']['ci_high']:.2f}] | "
                f"{s['sla_violation_rate_percent']['mean']:.2f} | "
                f"{s['p95_delay_ms']['mean']:.3f} | "
                f"{s['switch_toggles']['mean']:.2f} | "
                f"{s['override_rate_percent']['mean']:.2f} | "
                f"{c['seed_savings_std']:.3f} | "
                f"{c['inference_ms_mean']:.3f} | "
                f"{c['train_time_sec_mean']:.1f} |"
            )

        lines += [
            "",
            f"### C. Eşleştirilmiş İstatistiksel Testler (Kazanan: `{ta['winner']}`)",
            "",
            "| Karşılaştırma | Metrik | Ort. Fark [95% GA] | Paired t (p) | Wilcoxon (p) | Cohen's d | Anlamlı (p<0.05) |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
        for comp_name, block in ta["statistical_comparisons"].items():
            for m_key, m_lbl in [
                ("energy_savings_percent", "Enerji Tasarrufu (%)"),
                ("sla_violation_rate_percent", "SLA İhlali (%)"),
                ("switch_toggles", "Switch Toggle"),
                ("override_rate_percent", "Override (%)"),
            ]:
                st = block[m_key]
                wp = f"{st['wilcoxon_pvalue']:.4g}" if st["wilcoxon_pvalue"] is not None else "N/A"
                sig = "Evet" if (st["significant_005_t"] or st["significant_005_wilcoxon"]) else "Hayır"
                lines.append(
                    f"| {comp_name} | {m_lbl} | "
                    f"{st['mean_diff']:+.3f} [{st['diff_ci_95'][0]:+.3f}, {st['diff_ci_95'][1]:+.3f}] | "
                    f"{st['paired_t_stat']:.2f} ({st['paired_t_pvalue']:.4g}) | {wp} | {st['cohens_d']:.3f} | {sig} |"
                )
        lines += ["", "---", ""]

    lines += [
        "## Üretilen 300 DPI Grafikler",
        "- `results/figures/model_selection_step_curves.png`",
        "- `results/figures/model_selection_scorecard.png`",
        "- `results/figures/model_selection_pareto_all_topos.png`",
        "",
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- #
# CLI Entry Point
# --------------------------------------------------------------------------- #


def _parse_milestones(raw: str) -> List[Tuple[str, int]]:
    out: List[Tuple[str, int]] = []
    for tok in raw.split(","):
        t = tok.strip().lower()
        if not t:
            continue
        if t.endswith("k"):
            val = int(float(t[:-1]) * 1000)
            out.append((t, val))
        else:
            val = int(t)
            lbl = f"{val // 1000}k" if val >= 1000 and val % 1000 == 0 else str(val)
            out.append((lbl, val))
    return sorted(out, key=lambda x: x[1])


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Topology PPO vs DQN vs A2C Model Selection Benchmark")
    parser.add_argument("--topologies", type=str, default="fattree_k6,fattree_k4,nsfnet")
    parser.add_argument("--algos", type=str, default="PPO,DQN,A2C,MaskablePPO,QRDQN")
    parser.add_argument("--milestones", type=str, default="15k,30k,50k,100k")
    parser.add_argument("--train-seeds", type=str, default="42,123,456")
    parser.add_argument("--n-test-seeds", type=int, default=5)
    parser.add_argument("--eval-steps", type=int, default=60)
    parser.add_argument("--episode-steps", type=int, default=80)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output-dir", type=str, default="artifacts/model_selection_benchmark")
    parser.add_argument("--smoke", action="store_true", help="Fast smoke run across all 3 topologies")
    args = parser.parse_args()

    if args.smoke:
        milestones = [("500", 500), ("1000", 1000)]
        train_seeds = [42]
        test_seeds = list(DEFAULT_TEST_SEEDS[:2])
        eval_steps = 15
        episode_steps = 20
        out_dir = ROOT / "artifacts" / "model_selection_smoke"
        report_json = ROOT / "results" / "_smoke_model_selection.json"
        report_md = ROOT / "results" / "_smoke_model_selection.md"
        fig_dir = ROOT / "results" / "figures"
        fig_prefix = "_smoke_"
    else:
        milestones = _parse_milestones(args.milestones)
        train_seeds = [int(s.strip()) for s in args.train_seeds.split(",") if s.strip()]
        test_seeds = list(DEFAULT_TEST_SEEDS[: args.n_test_seeds])
        eval_steps = int(args.eval_steps)
        episode_steps = int(args.episode_steps)
        out_dir = ROOT / args.output_dir
        report_json = ROOT / "results" / "model_selection_benchmark.json"
        report_md = ROOT / "results" / "MODEL_SELECTION_REPORT.md"
        fig_dir = ROOT / "results" / "figures"
        fig_prefix = ""

    topologies = [t.strip() for t in args.topologies.split(",") if t.strip()]
    algos = [a.strip().upper() for a in args.algos.split(",") if a.strip()]
    # LPT order: fattree_k6 first so slow jobs start immediately
    lpt_order = {"fattree_k6": 0, "fattree_k4": 1, "nsfnet": 2}
    topologies_lpt = sorted(topologies, key=lambda t: lpt_order.get(t, 9))
    display_topos = [t for t in ("fattree_k4", "fattree_k6", "nsfnet") if t in topologies]
    for t in topologies:
        if t not in display_topos:
            display_topos.append(t)

    t_global = time.perf_counter()
    print("=" * 78, flush=True)
    print(" [*] GreenNet-RL — Multi-Topology PPO vs DQN vs A2C Model Selection Benchmark", flush=True)
    print(f" [*] Topologies : {display_topos}", flush=True)
    print(f" [*] Algos      : {algos}", flush=True)
    print(f" [*] Milestones : {[m[0] for m in milestones]}", flush=True)
    print(f" [*] Train seeds: {train_seeds} | Test seeds: {test_seeds} | Workers: {args.workers}", flush=True)
    print("=" * 78, flush=True)

    # Phase 1: Baselines per topology
    baseline_by_topo: Dict[str, Any] = {}
    for topo in display_topos:
        k = int(TOPOLOGY_SPECS[topo]["k"])
        b_cache = out_dir / topo / "baselines_eval.json"
        print(f"[*] Evaluating baselines for {topo} (k={k})...", flush=True)
        baseline_by_topo[topo] = _eval_baselines_for_topology(topo, k, test_seeds, eval_steps, b_cache)

    # Phase 2: Build LPT job queue
    jobs: List[Dict[str, Any]] = []
    for topo in topologies_lpt:
        k = int(TOPOLOGY_SPECS[topo]["k"])
        for seed in train_seeds:
            for algo in algos:
                jobs.append(
                    {
                        "topology": topo,
                        "k": k,
                        "algo": algo,
                        "train_seed": seed,
                        "milestones": milestones,
                        "test_seeds": test_seeds,
                        "eval_steps": eval_steps,
                        "episode_steps": episode_steps,
                        "out_dir": str(out_dir),
                        "ospf_energy_map": baseline_by_topo[topo]["ospf_energy_map"],
                    }
                )

    print(f"[*] Launching {len(jobs)} trajectories across {args.workers} parallel workers (LPT order)...", flush=True)
    trajectories_by_topo: Dict[str, List[Dict[str, Any]]] = {t: [] for t in display_topos}

    max_workers = max(1, min(int(args.workers), len(jobs)))
    if max_workers == 1:
        for jb in jobs:
            res = _run_single_trajectory_worker(jb)
            trajectories_by_topo[res["topology"]].append(res)
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_run_single_trajectory_worker, jb) for jb in jobs]
            done_cnt = 0
            for fut in as_completed(futs):
                res = fut.result()
                trajectories_by_topo[res["topology"]].append(res)
                done_cnt += 1
                elapsed_m = (time.perf_counter() - t_global) / 60.0
                print(
                    f"[PROGRESS] {done_cnt}/{len(jobs)} trajectories finished ({elapsed_m:.1f} min elapsed)",
                    flush=True,
                )

    # Phase 3: Compute 6-criteria scorecard & statistical evidence per topology
    milestone_labels = [m[0] for m in milestones]
    topo_analyses: Dict[str, Any] = {}
    for topo in display_topos:
        topo_analyses[topo] = compute_topology_analysis(
            topo,
            baseline_by_topo[topo],
            trajectories_by_topo[topo],
            algos,
            milestone_labels,
        )

    # Overall cross-topology winner
    algo_mean_scores: Dict[str, float] = {}
    algo_win_counts: Dict[str, int] = {a: 0 for a in algos}
    for topo in display_topos:
        w_algo = topo_analyses[topo]["winner"].split("_")[0]
        algo_win_counts[w_algo] += 1
    for a in algos:
        scores = [
            topo_analyses[t]["scorecard"][topo_analyses[t]["best_per_algo"][a]]["composite_score_100"]
            for t in display_topos
        ]
        algo_mean_scores[a] = round(float(np.mean(scores)), 2)

    overall_winner_algo = max(algos, key=lambda a: (algo_mean_scores[a], algo_win_counts[a]))
    total_wall = round(time.perf_counter() - t_global, 2)

    full_report = {
        "metadata": {
            "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "topologies": display_topos,
            "algos": algos,
            "milestones": milestones,
            "train_seeds": train_seeds,
            "test_seeds": test_seeds,
            "eval_steps": eval_steps,
            "episode_steps": episode_steps,
            "scorecard_weights": SCORECARD_WEIGHTS,
            "total_wall_time_sec": total_wall,
        },
        "overall_selection": {
            "overall_winner_algo": overall_winner_algo,
            "algo_mean_composite_scores": algo_mean_scores,
            "algo_win_counts": algo_win_counts,
        },
        "topologies": topo_analyses,
    }

    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_json.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    write_markdown_report(full_report, report_md)

    # Phase 4: Publication-grade 300 DPI figures
    plot_step_curves(
        topo_analyses,
        display_topos,
        algos,
        milestone_labels,
        fig_dir / f"{fig_prefix}model_selection_step_curves.png",
    )
    plot_scorecard(
        topo_analyses,
        display_topos,
        algos,
        fig_dir / f"{fig_prefix}model_selection_scorecard.png",
    )
    plot_pareto_all_topos(
        topo_analyses,
        display_topos,
        algos,
        fig_dir / f"{fig_prefix}model_selection_pareto_all_topos.png",
    )

    print("=" * 78, flush=True)
    print(f" [+] Benchmark COMPLETE in {total_wall:.1f}s ({total_wall / 60.0:.1f} min)", flush=True)
    print(f" [+] Overall Winner: {overall_winner_algo} | Scores: {algo_mean_scores}", flush=True)
    for topo in display_topos:
        print(f"     - {topo:12s}: Winner = {topo_analyses[topo]['winner']}", flush=True)
    print(f" [+] Report : {report_md}", flush=True)
    print(f" [+] JSON   : {report_json}", flush=True)
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
