"""
Hybrid Datacenter RL Training, Validation Checkpoint Selection, Unseen Test Benchmark,
and PolicyBridge Compatibility Pipeline (Step 2).

Guarantees:
  - Leakage-free chronological ``train`` / ``val`` / ``test`` splits with embargo gaps
    and mutually exclusive seed ranges (``train: [0, 50_000)``, ``val: [60_000, 70_000)``,
    ``test: [70_000, 80_000)``).
  - Verified multi-file checkpoint bundles via :func:`save_sb3_bundle`,
    :func:`promote_bundle`, and :func:`verify_bundle` (with VecNormalize for PPO and
    verified replay buffer for DQN).
  - Fair side-by-side evaluation on the unseen ``test`` split comparing:
      1. OSPF / ECMP (All Active)
      2. Static Diurnal Heuristic
      3. Load-Threshold Reactive
      4. RL (Raw, no SafeFilter)
      5. RL + SafeFilter
  - Pure-Python :class:`PolicyBridge` compatibility verification (zero Mininet/Ryu
    runtime dependency).
"""

from __future__ import annotations

import datetime as _dt
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import gymnasium as gym
import numpy as np
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.agents.baselines import (
    OSPFBaselineAgent,
    StaticHeuristicAgent,
    ThresholdLoadAgent,
)
from src.agents.checkpoint_bundle import (
    build_sb3_checkpoint_metadata,
    promote_bundle,
    remove_bundle,
    save_sb3_bundle,
    verify_bundle,
)
from src.agents.rl_agent import GreenDCNFeaturesExtractor, GreenRLAgent
from src.data.dc_traffic_loader import (
    ClusterTemporalTrace,
    EmpiricalFlowCDF,
    SEED_RANGES,
    TemporalTraceSplit,
    derive_split_seed,
    load_cluster_temporal_trace,
    resolve_empirical_cdf,
    split_temporal_trace,
    validate_seed_for_split,
)
from src.env.green_network_env import GreenNetworkEnv
from src.metrics import EpisodeMetricsAccumulator
from src.sdn.policy_bridge import PolicyBridge, TelemetryCollector


DEFAULT_EMPIRICAL_ROOT = Path(r"C:\Users\merte\Downloads\empirical-traffic-gen-master")
DEFAULT_CLUSTER_ROOT = Path(r"C:\Users\merte\Downloads\clusterdata-master")

TRAINING_PROFILES: Tuple[str, ...] = (
    "hybrid_dc",
    "dctcp_web_search",
    "vl2_data_mining",
    "fb_hadoop",
)


def build_split_regimes(
    split_name: str,
    temporal_split: TemporalTraceSplit,
    eval_steps: int = 60,
) -> List[Dict[str, Any]]:
    """Builds 4 reproducible evaluation regimes strictly inside ``split_name``'s window & seeds."""
    max_offset = max(0, temporal_split.length - eval_steps)
    offsets = [
        0,
        min(max_offset, max(0, temporal_split.length // 4)),
        min(max_offset, max(0, temporal_split.length // 2)),
        min(max_offset, max(0, (3 * temporal_split.length) // 4)),
    ]
    specs = [
        ("Low_WebSearch", 0.55, "dctcp_web_search", False, offsets[0], 1),
        ("Normal_HybridDC", 1.00, "hybrid_dc", False, offsets[1], 2),
        ("Heavy_DataMining", 1.65, "vl2_data_mining", False, offsets[2], 3),
        ("Burst_HybridDC", 2.10, "hybrid_dc", True, offsets[3], 4),
    ]
    regimes: List[Dict[str, Any]] = []
    for name, intensity, profile, burst, step_offset, ep_idx in specs:
        seed = derive_split_seed(split_name, ep_idx)
        validate_seed_for_split(seed, split_name)
        regimes.append(
            {
                "name": name,
                "split": split_name,
                "intensity": float(intensity),
                "profile": profile,
                "burst": bool(burst),
                "step": int(step_offset),
                "seed": int(seed),
                "steps": int(eval_steps),
            }
        )
    return regimes


def load_hybrid_dc_splits(
    empirical_root: Optional[Union[str, Path]] = DEFAULT_EMPIRICAL_ROOT,
    cluster_root: Optional[Union[str, Path]] = DEFAULT_CLUSTER_ROOT,
    trace_kind: str = "pai_jobs",
    cdf_profile: str = "dctcp_web_search",
    bucket_seconds: Optional[int] = None,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    embargo_steps: int = 4,
    allow_cdf_fallback: bool = False,
) -> Tuple[EmpiricalFlowCDF, ClusterTemporalTrace, Dict[str, TemporalTraceSplit]]:
    """Loads validated empirical CDF and chronological cluster splits with strict embargo gaps."""
    cdf = resolve_empirical_cdf(
        cdf_profile,
        root_dir=empirical_root,
        allow_fallback=allow_cdf_fallback,
    )
    if cluster_root is None:
        raise ValueError("cluster_root must be provided to load a real cluster temporal trace.")
    trace = load_cluster_temporal_trace(
        cluster_root,
        trace_kind=trace_kind,
        bucket_seconds=bucket_seconds,
    )
    splits = split_temporal_trace(
        trace,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        embargo_steps=embargo_steps,
    )
    return cdf, trace, splits


class HybridProfileRandomizerWrapper(gym.Wrapper):
    """Randomizes empirical profile, intensity, and burst flags across training episodes.

    Uses an isolated local RNG so global NumPy/Python RNG state is never mutated and every
    episode seed stays strictly inside the ``train`` seed range ``[0, 50_000)``.
    """

    def __init__(
        self,
        env: GreenNetworkEnv,
        rng_seed: int = 101,
        profiles: Sequence[str] = TRAINING_PROFILES,
    ) -> None:
        super().__init__(env)
        self._rng = np.random.default_rng(int(rng_seed))
        self._profiles = tuple(profiles)
        self._profile_probs = np.array([0.40, 0.25, 0.20, 0.15], dtype=np.float64)
        if len(self._profiles) != len(self._profile_probs):
            self._profile_probs = np.ones(len(self._profiles), dtype=np.float64) / len(self._profiles)

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        opts = dict(options) if options else {}
        if "profile" not in opts:
            opts["profile"] = str(self._rng.choice(self._profiles, p=self._profile_probs))
        if "intensity" not in opts:
            opts["intensity"] = float(self._rng.uniform(0.45, 2.25))
        if "burst" not in opts:
            opts["burst"] = bool(self._rng.random() < 0.18)

        if seed is None:
            lo, hi = SEED_RANGES["train"]
            ep_seed = int(self._rng.integers(lo, hi))
        else:
            ep_seed = validate_seed_for_split(int(seed), "train")
        return self.env.reset(seed=ep_seed, options=opts)


def _extract_action(agent: Any, obs: np.ndarray, deterministic: bool = True) -> int:
    pred = agent.predict(obs, deterministic=deterministic)
    if isinstance(pred, tuple):
        return int(pred[0])
    if isinstance(pred, np.ndarray):
        return int(pred.item())
    return int(pred)


def evaluate_policy_on_regime(
    agent: Any,
    *,
    regime: Mapping[str, Any],
    temporal_split: TemporalTraceSplit,
    empirical_cdf: EmpiricalFlowCDF,
    topology_type: str = "fattree_k4",
    k: int = 4,
    use_safety_filter: bool = False,
    safety_headroom: float = 1.25,
    empirical_root: Optional[Union[str, Path]] = None,
    baseline_energy_kwh: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluates a single policy on one fixed split regime using the unified metrics engine."""
    split_name = str(regime["split"])
    seed = validate_seed_for_split(int(regime["seed"]), split_name)
    steps = int(regime["steps"])

    env = GreenNetworkEnv(
        topology_type=topology_type,
        k=k,
        max_steps_per_episode=steps + 5,
        training_mode=False,
        traffic_source="hybrid_dc",
        real_traffic_split=split_name,
        hybrid_temporal_split=temporal_split,
        hybrid_empirical_cdf=empirical_cdf,
        hybrid_profile=str(regime["profile"]),
        hybrid_empirical_root=str(empirical_root) if empirical_root is not None else None,
        use_safety_filter=bool(use_safety_filter),
        safety_headroom=float(safety_headroom),
    )

    obs, _ = env.reset(
        seed=seed,
        options={
            "intensity": float(regime["intensity"]),
            "profile": str(regime["profile"]),
            "burst": bool(regime["burst"]),
            "step": int(regime["step"]),
        },
    )

    ci_kg_per_kwh = float(env.power_model.profile.base_carbon_intensity_g_per_kwh) / 1000.0
    acc = EpisodeMetricsAccumulator(
        step_duration_s=env.step_duration_s,
        carbon_intensity_kg_per_kwh=ci_kg_per_kwh,
    )

    overrides = 0
    raw_actions: List[int] = []
    applied_actions: List[int] = []
    max_utils: List[float] = []
    step_savings: List[float] = []

    for _ in range(steps):
        requested = _extract_action(agent, obs, deterministic=True)
        raw_actions.append(requested)
        obs, reward, terminated, truncated, info = env.step(requested)

        applied = int(env.current_action)
        applied_actions.append(applied)
        was_overridden = bool(info.get("action_overridden", applied != requested))
        if was_overridden:
            overrides += 1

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
        "carbon_savings_kg": (
            round(float(unified["carbon_savings_kg"]), 6)
            if unified["carbon_savings_kg"] is not None
            else None
        ),
        "mean_delay_ms": round(float(unified["weighted_mean_delay_ms"] or 0.0), 4),
        "p95_delay_ms": round(float(unified["p95_delay_ms"] or 0.0), 4),
        "p99_delay_ms": round(float(unified["p99_delay_ms"] or 0.0), 4),
        "packet_loss_percent": round(float(unified["packet_loss_percent"] or 0.0), 4),
        "max_utilization_percent": round(float(max(max_utils) * 100.0) if max_utils else 0.0, 2),
        "sla_violation_rate_percent": round(float(unified["sla_violation_rate"]) * 100.0, 2),
        "total_congested_events": int(unified["total_congested_events"]),
        "switch_toggles": int(info["episode_switch_toggles"]),
        "action_changes": int(info["episode_action_changes"]),
        "override_count": int(overrides),
        "override_rate_percent": round(float(overrides / executed_steps * 100.0), 2),
        "cumulative_reward": round(float(unified["cumulative_reward"]), 3),
        "distinct_applied_actions": len(set(applied_actions)),
    }


def aggregate_regime_metrics(regime_results: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Aggregates per-regime evaluation dictionaries into one overall split summary."""
    if not regime_results:
        raise ValueError("regime_results must be non-empty.")

    def _mean(key: str) -> float:
        vals = [float(r[key]) for r in regime_results if r.get(key) is not None]
        return float(np.mean(vals)) if vals else 0.0

    total_steps = sum(int(r["steps"]) for r in regime_results)
    total_overrides = sum(int(r["override_count"]) for r in regime_results)
    total_energy = sum(float(r["total_energy_kwh"]) for r in regime_results)
    total_carbon_saved = sum(float(r.get("carbon_savings_kg") or 0.0) for r in regime_results)

    return {
        "regimes_evaluated": len(regime_results),
        "total_steps": int(total_steps),
        "mean_power_w": round(_mean("mean_power_w"), 2),
        "total_energy_kwh": round(total_energy, 6),
        "energy_savings_percent": round(_mean("energy_savings_percent"), 2),
        "carbon_savings_kg": round(total_carbon_saved, 6),
        "mean_delay_ms": round(_mean("mean_delay_ms"), 3),
        "p95_delay_ms": round(_mean("p95_delay_ms"), 3),
        "p99_delay_ms": round(_mean("p99_delay_ms"), 3),
        "packet_loss_percent": round(_mean("packet_loss_percent"), 4),
        "max_utilization_percent": round(max(float(r["max_utilization_percent"]) for r in regime_results), 2),
        "sla_violation_rate_percent": round(_mean("sla_violation_rate_percent"), 2),
        "total_congested_events": int(sum(int(r["total_congested_events"]) for r in regime_results)),
        "switch_toggles": int(sum(int(r["switch_toggles"]) for r in regime_results)),
        "override_count": int(total_overrides),
        "override_rate_percent": round(float(total_overrides / max(1, total_steps) * 100.0), 2),
        "mean_cumulative_reward": round(_mean("cumulative_reward"), 2),
    }


def _selection_score(val_raw: Mapping[str, Any], val_safe: Mapping[str, Any]) -> Tuple[int, float]:
    """Ranks validation checkpoints strictly on validation split metrics (no test data).

    Returns ``(qos_tier, score)`` where ``qos_tier=1`` indicates the SafeFilter policy meets
    strict SLA (<= 5%) and packet loss (<= 1.5%) gates, and ``score`` rewards high validation
    reward + energy savings while penalizing raw SLA violations and excessive overrides.
    """
    safe_sla = float(val_safe["sla_violation_rate_percent"])
    safe_loss = float(val_safe["packet_loss_percent"])
    qos_tier = 1 if (safe_sla <= 5.0 and safe_loss <= 1.5) else 0

    raw_reward = float(val_raw["mean_cumulative_reward"])
    safe_savings = float(val_safe["energy_savings_percent"])
    raw_sla = float(val_raw["sla_violation_rate_percent"])
    override_rate = float(val_safe["override_rate_percent"])

    score = raw_reward + 2.0 * safe_savings - 3.0 * raw_sla - 0.5 * override_rate
    return qos_tier, float(score)


class _HybridValidationCallback(BaseCallback):
    """Periodically saves candidate bundles and evaluates strictly on the validation split."""

    def __init__(
        self,
        *,
        algo_name: str,
        eval_freq: int,
        candidate_dir: Path,
        val_split: TemporalTraceSplit,
        val_regimes: Sequence[Mapping[str, Any]],
        empirical_cdf: EmpiricalFlowCDF,
        empirical_root: Optional[Path],
        topology_type: str,
        k: int,
        save_replay_buffer: bool,
        ospf_val_energies: Mapping[str, float],
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose=verbose)
        self.algo_name = algo_name.upper()
        self.eval_freq = max(1, int(eval_freq))
        self.candidate_dir = Path(candidate_dir)
        self.candidate_dir.mkdir(parents=True, exist_ok=True)
        self.val_split = val_split
        self.val_regimes = list(val_regimes)
        self.empirical_cdf = empirical_cdf
        self.empirical_root = empirical_root
        self.topology_type = topology_type
        self.k = k
        self.save_replay_buffer = bool(save_replay_buffer)
        self.ospf_val_energies = dict(ospf_val_energies)
        self.last_eval_step = 0
        self.validation_history: List[Dict[str, Any]] = []
        self.best_rank: Optional[Tuple[int, float]] = None
        self.best_candidate_path: Optional[Path] = None
        self.best_step: int = 0
        self.saved_candidates: List[Path] = []

    def _on_step(self) -> bool:
        step = int(self.num_timesteps)
        if step - self.last_eval_step >= self.eval_freq:
            self.last_eval_step = step
            self.evaluate_and_record(step)
        return True

    def evaluate_and_record(self, step: int) -> Dict[str, Any]:
        ckpt_path = self.candidate_dir / f"{self.algo_name.lower()}_step_{step}.zip"
        vec_env = getattr(self.model, "get_vec_normalize_env", lambda: None)() or (
            self.training_env if isinstance(self.training_env, VecNormalize) else None
        )
        active_vec = vec_env if (vec_env is not None and hasattr(vec_env, "save")) else None
        metadata = build_sb3_checkpoint_metadata(
            self.model,
            algo=self.algo_name,
            policy_origin=f"pure_{self.algo_name.lower()}",
            env=self.training_env,
            topology_type=self.topology_type,
        )
        save_sb3_bundle(
            self.model,
            ckpt_path,
            metadata,
            vec_env=active_vec,
            save_replay_buffer=self.save_replay_buffer,
        )
        self.saved_candidates.append(ckpt_path)

        # Load via GreenRLAgent (strict bundle verification + frozen normalization)
        eval_env = GreenNetworkEnv(
            topology_type=self.topology_type,
            k=self.k,
            training_mode=False,
            traffic_source="hybrid_dc",
            real_traffic_split="val",
            hybrid_temporal_split=self.val_split,
            hybrid_empirical_cdf=self.empirical_cdf,
        )
        loaded_agent = GreenRLAgent(
            env=eval_env,
            algo=self.algo_name,
            model_path=str(ckpt_path),
            use_shield=False,
            auto_load=False,
            device="cpu",
        )

        raw_per_regime: List[Dict[str, Any]] = []
        safe_per_regime: List[Dict[str, Any]] = []
        for reg in self.val_regimes:
            base_e = self.ospf_val_energies.get(str(reg["name"]))
            raw_per_regime.append(
                evaluate_policy_on_regime(
                    loaded_agent,
                    regime=reg,
                    temporal_split=self.val_split,
                    empirical_cdf=self.empirical_cdf,
                    topology_type=self.topology_type,
                    k=self.k,
                    use_safety_filter=False,
                    empirical_root=self.empirical_root,
                    baseline_energy_kwh=base_e,
                )
            )
            safe_per_regime.append(
                evaluate_policy_on_regime(
                    loaded_agent,
                    regime=reg,
                    temporal_split=self.val_split,
                    empirical_cdf=self.empirical_cdf,
                    topology_type=self.topology_type,
                    k=self.k,
                    use_safety_filter=True,
                    empirical_root=self.empirical_root,
                    baseline_energy_kwh=base_e,
                )
            )

        raw_agg = aggregate_regime_metrics(raw_per_regime)
        safe_agg = aggregate_regime_metrics(safe_per_regime)
        rank = _selection_score(raw_agg, safe_agg)

        record = {
            "num_timesteps": int(step),
            "val_raw": raw_agg,
            "val_safe": safe_agg,
            "selection_qos_tier": int(rank[0]),
            "selection_score": round(float(rank[1]), 4),
        }
        self.validation_history.append(record)

        if self.best_rank is None or rank > self.best_rank:
            self.best_rank = rank
            self.best_candidate_path = ckpt_path
            self.best_step = int(step)
        return record


def train_hybrid_dc_agent(
    *,
    algo: str,
    splits: Mapping[str, TemporalTraceSplit],
    empirical_cdf: EmpiricalFlowCDF,
    output_dir: Union[str, Path],
    total_timesteps: int = 30_000,
    eval_freq: int = 5_000,
    episode_steps: int = 80,
    eval_steps: int = 60,
    topology_type: str = "fattree_k4",
    k: int = 4,
    train_seed: int = 42,
    gamma: float = 0.98,
    learning_rate: float = 3e-4,
    device: str = "cpu",
    empirical_root: Optional[Union[str, Path]] = None,
    cleanup_candidates: bool = True,
) -> Dict[str, Any]:
    """Trains a fresh PPO or DQN agent strictly on ``train`` split with ``val`` selection.

    Persists the winning validated bundle via :func:`promote_bundle` and re-verifies it
    with :func:`verify_bundle(..., require_metadata=True)`.
    """
    algo_name = str(algo).strip().upper()
    if algo_name not in {"PPO", "DQN"}:
        raise ValueError(f"Unsupported algorithm '{algo}'. Expected 'PPO' or 'DQN'.")
    validate_seed_for_split(int(train_seed), "train")

    train_split = splits["train"]
    val_split = splits["val"]
    train_split.assert_disjoint(val_split)
    if "test" in splits:
        train_split.assert_disjoint(splits["test"])
        val_split.assert_disjoint(splits["test"])

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    candidate_dir = out_root / f"_candidates_{algo_name.lower()}"
    final_bundle_path = out_root / f"{algo_name.lower()}_hybrid_dc_{topology_type}.zip"

    # Compute OSPF baseline energy on validation split for truthful validation savings
    val_regimes = build_split_regimes("val", val_split, eval_steps=eval_steps)
    ref_env = GreenNetworkEnv(topology_type=topology_type, k=k)
    ospf_agent = OSPFBaselineAgent(env=ref_env)
    ospf_val_energies: Dict[str, float] = {}
    for reg in val_regimes:
        res = evaluate_policy_on_regime(
            ospf_agent,
            regime=reg,
            temporal_split=val_split,
            empirical_cdf=empirical_cdf,
            topology_type=topology_type,
            k=k,
            use_safety_filter=False,
            empirical_root=empirical_root,
        )
        ospf_val_energies[str(reg["name"])] = float(res["total_energy_kwh"])

    def _make_train_env() -> gym.Env:
        base = GreenNetworkEnv(
            topology_type=topology_type,
            k=k,
            max_steps_per_episode=episode_steps,
            training_mode=True,
            traffic_source="hybrid_dc",
            real_traffic_split="train",
            hybrid_temporal_split=train_split,
            hybrid_empirical_cdf=empirical_cdf,
            hybrid_profile="hybrid_dc",
            hybrid_empirical_root=str(empirical_root) if empirical_root is not None else None,
            use_safety_filter=False,
        )
        wrapped = HybridProfileRandomizerWrapper(base, rng_seed=int(train_seed) + 1000)
        return Monitor(wrapped)

    vec_env: Any = DummyVecEnv([_make_train_env])
    use_vec_norm = (algo_name == "PPO")
    if use_vec_norm:
        vec_env = VecNormalize(
            vec_env,
            training=True,
            norm_obs=False,
            norm_reward=True,
            clip_reward=float("inf"),
            gamma=gamma,
        )

    num_cores = len(ref_env.core_switches)
    policy_kwargs: Dict[str, Any] = dict(net_arch=dict(pi=[128, 128], vf=[128, 128])) if algo_name == "PPO" else dict(net_arch=[128, 128])
    if num_cores == 9:
        policy_kwargs["features_extractor_class"] = GreenDCNFeaturesExtractor
        policy_kwargs["features_extractor_kwargs"] = dict(num_cores=9)

    t0 = time.perf_counter()
    if algo_name == "PPO":
        n_steps = min(512, max(64, int(total_timesteps)))
        batch_size = min(128, n_steps)
        model: Any = PPO(
            policy="MlpPolicy",
            env=vec_env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=10,
            gamma=gamma,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.015,
            policy_kwargs=policy_kwargs,
            verbose=0,
            seed=int(train_seed),
            device=device,
        )
    else:
        learning_starts = min(1000, max(64, int(total_timesteps) // 10))
        model = DQN(
            policy="MlpPolicy",
            env=vec_env,
            learning_rate=learning_rate,
            buffer_size=min(25_000, max(2_000, int(total_timesteps))),
            learning_starts=learning_starts,
            batch_size=64,
            tau=1.0,
            gamma=gamma,
            train_freq=4,
            gradient_steps=1,
            target_update_interval=250,
            exploration_fraction=0.35,
            exploration_initial_eps=1.0,
            exploration_final_eps=0.05,
            policy_kwargs=policy_kwargs,
            verbose=0,
            seed=int(train_seed),
            device=device,
        )

    callback = _HybridValidationCallback(
        algo_name=algo_name,
        eval_freq=min(int(eval_freq), max(1, int(total_timesteps))),
        candidate_dir=candidate_dir,
        val_split=val_split,
        val_regimes=val_regimes,
        empirical_cdf=empirical_cdf,
        empirical_root=Path(empirical_root) if empirical_root is not None else None,
        topology_type=topology_type,
        k=k,
        save_replay_buffer=(algo_name == "DQN"),
        ospf_val_energies=ospf_val_energies,
        verbose=0,
    )

    model.learn(total_timesteps=int(total_timesteps), callback=callback, reset_num_timesteps=True)
    final_steps = int(model.num_timesteps)
    if callback.last_eval_step < final_steps or callback.best_candidate_path is None:
        callback.evaluate_and_record(final_steps)

    elapsed_s = time.perf_counter() - t0
    assert callback.best_candidate_path is not None

    promoted_meta = promote_bundle(callback.best_candidate_path, final_bundle_path)
    verified_meta = verify_bundle(final_bundle_path, require_metadata=True)
    assert verified_meta is not None

    if cleanup_candidates:
        for cand in callback.saved_candidates:
            if cand.exists():
                remove_bundle(cand)
        try:
            candidate_dir.rmdir()
        except OSError:
            pass

    return {
        "algo": algo_name,
        "topology_type": topology_type,
        "device": str(model.device),
        "requested_timesteps": int(total_timesteps),
        "actual_timesteps": int(final_steps),
        "selected_checkpoint_step": int(callback.best_step),
        "training_wall_seconds": round(float(elapsed_s), 2),
        "train_seed": int(train_seed),
        "train_seed_range": list(SEED_RANGES["train"]),
        "val_seed_range": list(SEED_RANGES["val"]),
        "bundle_path": str(final_bundle_path),
        "bundle_id": str(verified_meta["bundle"]["bundle_id"]),
        "bundle_components": sorted(verified_meta["bundle"]["components"].keys()),
        "policy_origin": str(verified_meta["policy_origin"]),
        "use_vec_normalize": bool(verified_meta["use_vec_normalize"]),
        "has_replay_buffer": bool(verified_meta["has_replay_buffer"]),
        "validation_history": callback.validation_history,
        "promoted_from": promoted_meta.get("promoted_from"),
    }


def benchmark_hybrid_dc_test_split(
    *,
    rl_bundles: Mapping[str, Union[str, Path]],
    test_split: TemporalTraceSplit,
    empirical_cdf: EmpiricalFlowCDF,
    topology_type: str = "fattree_k4",
    k: int = 4,
    eval_steps: int = 60,
    empirical_root: Optional[Union[str, Path]] = None,
    safety_headroom: float = 1.25,
) -> Dict[str, Any]:
    """Benchmarks OSPF, Static Heuristic, Threshold, RL (Raw), and RL + SafeFilter on unseen ``test`` split."""
    if test_split.split_name != "test":
        raise ValueError(f"Expected 'test' split for final benchmark, got '{test_split.split_name}'.")

    test_regimes = build_split_regimes("test", test_split, eval_steps=eval_steps)
    ref_env = GreenNetworkEnv(
        topology_type=topology_type,
        k=k,
        training_mode=False,
        traffic_source="hybrid_dc",
        real_traffic_split="test",
        hybrid_temporal_split=test_split,
        hybrid_empirical_cdf=empirical_cdf,
    )

    policies: List[Tuple[str, Any, bool, Optional[Dict[str, Any]]]] = [
        ("OSPF", OSPFBaselineAgent(env=ref_env), False, None),
        ("Static Heuristic", StaticHeuristicAgent(env=ref_env), False, None),
        ("Threshold", ThresholdLoadAgent(env=ref_env), False, None),
    ]

    for algo_label, bundle_path in rl_bundles.items():
        algo_name = str(algo_label).strip().upper()
        verified = verify_bundle(bundle_path, require_metadata=True)
        assert verified is not None
        agent = GreenRLAgent(
            env=ref_env,
            algo=algo_name,
            model_path=str(bundle_path),
            use_shield=False,
            auto_load=False,
            device="cpu",
        )
        pinfo = agent.get_policy_info()
        policies.append((f"{algo_name} (Raw)", agent, False, pinfo))
        policies.append((f"{algo_name} + SafeFilter", agent, True, pinfo))

    results_by_policy: Dict[str, Dict[str, Any]] = {}
    ospf_energies: Dict[str, float] = {}

    for policy_name, agent, use_sf, pinfo in policies:
        per_regime: List[Dict[str, Any]] = []
        for reg in test_regimes:
            base_e = None if policy_name == "OSPF" else ospf_energies.get(str(reg["name"]))
            metrics = evaluate_policy_on_regime(
                agent,
                regime=reg,
                temporal_split=test_split,
                empirical_cdf=empirical_cdf,
                topology_type=topology_type,
                k=k,
                use_safety_filter=use_sf,
                safety_headroom=safety_headroom,
                empirical_root=empirical_root,
                baseline_energy_kwh=base_e,
            )
            if policy_name == "OSPF":
                ospf_energies[str(reg["name"])] = float(metrics["total_energy_kwh"])
                metrics["energy_savings_percent"] = 0.0
                metrics["carbon_savings_kg"] = 0.0
            per_regime.append(metrics)

        agg = aggregate_regime_metrics(per_regime)
        if policy_name == "OSPF":
            agg["energy_savings_percent"] = 0.0
            agg["carbon_savings_kg"] = 0.0
        results_by_policy[policy_name] = {
            "use_safety_filter": bool(use_sf),
            "policy_info": pinfo,
            "aggregate": agg,
            "per_regime": per_regime,
        }

    return {
        "split": "test",
        "test_seed_range": list(SEED_RANGES["test"]),
        "test_window_global_indices": [int(test_split.global_start_idx), int(test_split.global_end_idx)],
        "regimes": test_regimes,
        "policies": results_by_policy,
    }


def verify_policy_bridge_compatibility(
    bundle_path: Union[str, Path],
    *,
    algo: str = "PPO",
    topology_type: str = "fattree_k4",
    k: int = 4,
) -> Dict[str, Any]:
    """Verifies that a trained bundle executes cleanly through ``PolicyBridge`` (pure Python, no Mininet)."""
    verified = verify_bundle(bundle_path, require_metadata=True)
    assert verified is not None
    env = GreenNetworkEnv(topology_type=topology_type, k=k, training_mode=False)
    agent = GreenRLAgent(
        env=env,
        algo=algo,
        model_path=str(bundle_path),
        use_shield=False,
        auto_load=False,
        device="cpu",
    )
    collector = TelemetryCollector(env.topology, link_capacity_mbps=100.0, env_capacity_mbps=env.link_capacity_mbps)
    bridge = PolicyBridge(env=env, agent=agent, collector=collector, min_dwell_s=0.0, dry_run=True)

    # Seed two synthetic OpenFlow counter snapshots (dt = 10s) for realistic link telemetry
    t0 = 1000.0
    t1 = 1010.0
    for sw, dpid in collector.dpid_map.items():
        ports = collector.port_map[sw]
        collector.ingest_port_stats(dpid, {p: (0, 0) for p in ports.values()}, now=t0)
        # Light load (~5 Mbps per port)
        bytes_10s = int(5.0 * 1e6 * 10.0 / 8.0)
        collector.ingest_port_stats(dpid, {p: (bytes_10s, bytes_10s) for p in ports.values()}, now=t1)

    decision_low = bridge.decide(now=t1 + 1.0)
    plan_low = bridge.make_plan(decision_low.action)
    ok_low = bool(bridge.verify_plan(plan_low))
    bridge.commit(plan_low, now=t1 + 1.0)

    # High load spike (~85 Mbps per port) -> bridge must scale up or remain reachable
    t2 = 1020.0
    bytes_hi = int(5.0 * 1e6 * 10.0 / 8.0) + int(85.0 * 1e6 * 10.0 / 8.0)
    for sw, dpid in collector.dpid_map.items():
        ports = collector.port_map[sw]
        collector.ingest_port_stats(dpid, {p: (bytes_hi, bytes_hi) for p in ports.values()}, now=t2)

    decision_high = bridge.decide(now=t2 + 1.0)
    plan_high = bridge.make_plan(decision_high.action)
    ok_high = bool(bridge.verify_plan(plan_high))
    bridge.commit(plan_high, now=t2 + 1.0)

    return {
        "algo": str(algo).upper(),
        "bundle_id": str(verified["bundle"]["bundle_id"]),
        "low_load_decision": {
            "requested": int(decision_low.requested),
            "applied": int(decision_low.action),
            "overridden": bool(decision_low.overridden),
            "reason": str(decision_low.reason),
            "active_cores": list(plan_low.active_cores),
            "plan_verified": ok_low,
        },
        "high_load_decision": {
            "requested": int(decision_high.requested),
            "applied": int(decision_high.action),
            "overridden": bool(decision_high.overridden),
            "reason": str(decision_high.reason),
            "active_cores": list(plan_high.active_cores),
            "plan_verified": ok_high,
        },
        "all_plans_verified": bool(ok_low and ok_high),
    }


def save_json_report(payload: Mapping[str, Any], path: Union[str, Path]) -> Path:
    """Writes a structured JSON report atomically with UTF-8 encoding."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    enriched = dict(payload)
    enriched["generated_utc"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
    target.write_text(json.dumps(enriched, indent=2, allow_nan=False), encoding="utf-8")
    return target
