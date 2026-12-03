"""
Live Training and Real-Time Evaluation Manager for Green SDN.
Streams training telemetry (reward curves, losses, action frequencies)
and synchronous Head-to-Head (OSPF vs RL) live testing over WebSockets.
"""

import logging
import math
import os
from pathlib import Path
import queue
import shutil
import threading
import time
from typing import Dict, Any, FrozenSet, List, Optional, Tuple
import numpy as np
from stable_baselines3 import PPO, DQN
from stable_baselines3.common.callbacks import BaseCallback

from src.env.green_network_env import GreenNetworkEnv
from src.agents.checkpoint_bundle import (
    COMPONENT_MODEL,
    BundlePublicationRecoveredError,
    BundlePublicationRollbackError,
    StagedOp,
    build_sb3_checkpoint_metadata,
    cleanup_paths as _cleanup_paths,
    create_sibling_temp_path,
    load_checkpoint_metadata,
    publish_staged_files,
    stage_bundle,
    stage_sb3_bundle,
)
from src.agents.rl_agent import GreenRLAgent
from src.agents.baselines import OSPFBaselineAgent
from src.network.traffic import TrafficGenerator
from src.metrics import (
    DEFAULT_CARBON_INTENSITY_KG_PER_KWH,
    carbon_savings_kg,
    energy_savings_percent as compute_energy_savings_percent,
    joules_to_kwh,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_DIR: Path = (PROJECT_ROOT / "models").resolve()

# Supported RL algorithms matching GreenRLAgent and LiveTrainingManager implementations.
SUPPORTED_ALGORITHMS: FrozenSet[str] = frozenset({"PPO", "DQN"})

# Supported topology identifiers aligned with TopologyFactory.create and the dashboard UI.
TOPOLOGY_ALIASES: Dict[str, str] = {
    "fattree_k4": "fattree_k4",
    "k4": "fattree_k4",
    "fattree-k4": "fattree_k4",
    "fattree_k6": "fattree_k6",
    "k6": "fattree_k6",
    "fattree-k6": "fattree_k6",
    "nsfnet": "nsfnet",
    "wan": "nsfnet",
    "nsfnet_wan": "nsfnet",
    "abilene": "abilene",
    "abilenetopology": "abilene",
    "abilene_wan": "abilene",
}

# Shared algorithm training hyperparameters used by both LiveTrainingManager and validators.
PPO_N_STEPS: int = 128
PPO_BATCH_SIZE: int = 32
PPO_N_EPOCHS: int = 5

DQN_BUFFER_SIZE: int = 5000
DQN_LEARNING_STARTS: int = 200
DQN_BATCH_SIZE: int = 32
DQN_TRAIN_FREQ: int = 4
DQN_GRADIENT_STEPS: int = 1

# Intentional project validation policy for minimum rollout-aligned timesteps:
# - PPO: one full n_steps=128 rollout triggers n_epochs=5 updates without overshoot.
# - DQN: SB3 triggers train() strictly when num_timesteps > learning_starts (200).
#   Although 201..203 requested steps trigger one update by overshooting to 204 actual steps
#   under train_freq=4, project policy requires the rollout-aligned 204-step minimum
#   (learning_starts + train_freq) rather than the absolute SB3 overshoot threshold.
MIN_TIMESTEPS_BY_ALGORITHM: Dict[str, int] = {
    "PPO": PPO_N_STEPS,
    "DQN": DQN_LEARNING_STARTS + DQN_TRAIN_FREQ,
}

# Global lower bound preserves backward compatibility when algorithm is unspecified;
# upper bound covers full 100k project training runs with 2x headroom while bounding
# interactive web server CPU/memory usage.
MIN_TRAINING_TIMESTEPS: int = min(MIN_TIMESTEPS_BY_ALGORITHM.values())
MAX_TRAINING_TIMESTEPS: int = 200_000
MAX_LEARNING_RATE: float = 1.0

STATE_IDLE: str = "IDLE"
STATE_RUNNING: str = "RUNNING"
STATE_STOPPING: str = "STOPPING"
STATE_PUBLISHING: str = "PUBLISHING"


_PublicationRollbackError = BundlePublicationRollbackError
_PublicationRecoveredError = BundlePublicationRecoveredError


def validate_algorithm(algo: str) -> str:
    """Validate and normalize an RL algorithm identifier against SUPPORTED_ALGORITHMS."""
    if not isinstance(algo, str):
        raise ValueError("Algorithm must be a string.")
    normalized = algo.strip().upper()
    if normalized not in SUPPORTED_ALGORITHMS:
        allowed = ", ".join(sorted(SUPPORTED_ALGORITHMS))
        raise ValueError(f"Unsupported algorithm '{algo}'. Allowed: {allowed}.")
    return normalized


def validate_topology(topology_type: str) -> str:
    """Validate and canonicalize a topology identifier against TOPOLOGY_ALIASES."""
    if not isinstance(topology_type, str):
        raise ValueError("Topology must be a string.")
    normalized = topology_type.strip().lower()
    canonical = TOPOLOGY_ALIASES.get(normalized)
    if canonical is None:
        allowed = ", ".join(sorted(set(TOPOLOGY_ALIASES.values())))
        raise ValueError(f"Unsupported topology '{topology_type}'. Allowed: {allowed}.")
    return canonical


def min_timesteps_for_algorithm(algo: Optional[str] = None) -> int:
    """Return the policy-enforced minimum rollout-aligned timesteps for ``algo``.

    For DQN, 204 (learning_starts + train_freq) is the intentional rollout-aligned
    project policy; 201..203 can still trigger one SB3 update via rollout overshoot.
    """
    if algo is None:
        return MIN_TRAINING_TIMESTEPS
    valid_algo = validate_algorithm(algo)
    return MIN_TIMESTEPS_BY_ALGORITHM[valid_algo]


def validate_timesteps(timesteps: int, algo: Optional[str] = None) -> int:
    """Validate timestep count as a strict integer within policy-enforced algorithm bounds."""
    if isinstance(timesteps, bool) or not isinstance(timesteps, int):
        raise ValueError("Timesteps must be an integer.")
    min_steps = min_timesteps_for_algorithm(algo)
    if timesteps < min_steps or timesteps > MAX_TRAINING_TIMESTEPS:
        algo_label = f" for {validate_algorithm(algo)}" if algo is not None else ""
        raise ValueError(
            f"Timesteps{algo_label} must be between {min_steps} and {MAX_TRAINING_TIMESTEPS}."
        )
    return timesteps


def validate_learning_rate(lr: float) -> float:
    """Validate learning rate as a finite positive number within (0, 1]."""
    if isinstance(lr, bool) or not isinstance(lr, (int, float)):
        raise ValueError("Learning rate must be a number.")
    value = float(lr)
    if not math.isfinite(value) or value <= 0.0 or value > MAX_LEARNING_RATE:
        raise ValueError(f"Learning rate must be finite and in (0, {MAX_LEARNING_RATE}].")
    return value


def resolve_model_save_path(
    algo: str,
    topology_type: str,
    models_dir: Optional[Path] = None,
) -> Path:
    """Build and verify a model output path strictly contained inside ``models_dir``."""
    valid_algo = validate_algorithm(algo)
    valid_topology = validate_topology(topology_type)
    trusted_root = (models_dir if models_dir is not None else DEFAULT_MODELS_DIR).resolve()
    filename = f"{valid_algo.lower()}_green_agent_{valid_topology}.zip"
    candidate = (trusted_root / filename).resolve(strict=False)
    if not candidate.is_relative_to(trusted_root) or candidate.parent != trusted_root:
        raise ValueError("Resolved model path escapes trusted models directory.")
    return candidate


def _infer_checkpoint_algo(path: Path, explicit_algo: Optional[str] = None) -> str:
    """Determine authoritative algorithm from bundle metadata or validated hint/filename."""
    meta = load_checkpoint_metadata(str(path), required=False)
    if meta is not None:
        meta_algo = validate_algorithm(str(meta["algo"]))
        if explicit_algo is not None and validate_algorithm(explicit_algo) != meta_algo:
            raise ValueError(
                f"Checkpoint algorithm mismatch for '{path.name}': "
                f"requested '{validate_algorithm(explicit_algo)}', bundle metadata has '{meta_algo}'."
            )
        return meta_algo
    if explicit_algo is not None:
        return validate_algorithm(explicit_algo)
    if path.name.lower().startswith("dqn_"):
        return "DQN"
    return "PPO"


def resolve_existing_checkpoint(
    topology_type: str,
    *,
    algo: Optional[str] = None,
    explicit_path: Optional[str | os.PathLike] = None,
    models_dir: Optional[Path] = None,
    confine_to_models_dir: bool = True,
) -> Tuple[Path, str]:
    """Resolve an existing checkpoint path and its actual PPO/DQN algorithm identity.

    Enforces SEC-01 containment inside ``models_dir`` when ``confine_to_models_dir`` is True,
    rejecting null bytes, directory traversal, non-``.zip`` targets, and symlinks/junctions
    escaping the trusted models directory. Never falls back to checkpoints of other topologies
    or unsafe ``final_model.zip`` candidates.
    """
    canonical_topo = validate_topology(topology_type)
    trusted_root = (models_dir if models_dir is not None else DEFAULT_MODELS_DIR).resolve()

    if explicit_path is not None:
        raw_str = str(explicit_path)
        if not raw_str or "\x00" in raw_str:
            raise ValueError("Invalid checkpoint path.")
        candidate = Path(raw_str)
        if not candidate.is_absolute() and models_dir is not None and not candidate.exists():
            candidate = trusted_root / candidate
        resolved = candidate.resolve(strict=False)
        if confine_to_models_dir:
            if not resolved.is_relative_to(trusted_root) or resolved == trusted_root:
                raise ValueError("Checkpoint path escapes trusted models directory.")
        if resolved.suffix.lower() != ".zip":
            raise ValueError("Checkpoint path must reference a '.zip' archive.")
        if not resolved.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {resolved}")
        return resolved, _infer_checkpoint_algo(resolved, algo)

    candidates: List[Tuple[Path, str]] = []
    if algo is not None:
        v_algo = validate_algorithm(algo)
        candidates.append((resolve_model_save_path(v_algo, canonical_topo, models_dir=trusted_root), v_algo))
        if v_algo == "PPO" and canonical_topo == "abilene":
            candidates.append(((trusted_root / "abilene_full_training" / "best_model.zip").resolve(strict=False), "PPO"))
        if v_algo == "PPO" and canonical_topo == "fattree_k4":
            candidates.append(((trusted_root / "ppo_green_agent.zip").resolve(strict=False), "PPO"))
    else:
        topo_specific: List[Tuple[int, Path, str]] = []
        for cand_algo in ("PPO", "DQN"):
            p = resolve_model_save_path(cand_algo, canonical_topo, models_dir=trusted_root)
            if p.is_file():
                topo_specific.append((p.stat().st_mtime_ns, p, cand_algo))
        topo_specific.sort(key=lambda item: item[0], reverse=True)
        for _, p, cand_algo in topo_specific:
            candidates.append((p, cand_algo))
        if canonical_topo == "abilene":
            candidates.append(((trusted_root / "abilene_full_training" / "best_model.zip").resolve(strict=False), "PPO"))
        if canonical_topo == "fattree_k4":
            candidates.append(((trusted_root / "ppo_green_agent.zip").resolve(strict=False), "PPO"))

    for cand_path, default_algo in candidates:
        if not cand_path.is_relative_to(trusted_root) or cand_path == trusted_root:
            continue
        if cand_path.is_file():
            return cand_path, _infer_checkpoint_algo(cand_path, algo or default_algo)

    raise FileNotFoundError(
        f"No trained RL checkpoint found for topology '{canonical_topo}' in '{trusted_root}'."
    )


def _is_thread_alive(thread: Optional[threading.Thread]) -> bool:
    """Check thread liveness safely, supporting lightweight test doubles without is_alive()."""
    return bool(thread is not None and hasattr(thread, "is_alive") and thread.is_alive())


def _create_sibling_temp_path(target_path: Path, suffix: str = ".tmp.zip") -> Path:
    """Allocate a unique temporary file path in the same directory as ``target_path``."""
    kind = "bak" if "bak" in suffix else "tmp"
    return create_sibling_temp_path(target_path, kind=kind)


def _stage_model_artifacts(
    model: Any,
    destinations: List[Path],
    *,
    algo: Optional[str] = None,
    env: Any = None,
    topology_type: Optional[str] = None,
) -> List[StagedOp]:
    """Serialize ``model`` into sibling temporary files before modifying any final destination.

    Runs outside the manager lock so expensive serialization never blocks HTTP callers.
    For real SB3 models, stages complete verified checkpoint bundles (model archive,
    optional VecNormalize state, SHA-256 digest metadata, and obsolete-sidecar removals).
    Returns ``[(staged_tmp_path_or_none, final_destination), ...]``.
    """
    if not destinations:
        return []

    is_real_sb3_model = (
        algo is not None
        and hasattr(model, "observation_space")
        and hasattr(model, "action_space")
        and hasattr(model, "gamma")
    )
    if is_real_sb3_model:
        metadata = build_sb3_checkpoint_metadata(
            model,
            algo=algo,
            policy_origin=f"pure_{algo.lower()}",
            env=env,
            topology_type=topology_type,
        )
        # Fill explicit defaults only for minimal non-GreenNetworkEnv test harnesses.
        if metadata.get("green_mode") is None:
            metadata["green_mode"] = "switch_sleep"
        if metadata.get("reward_scale") is None:
            metadata["reward_scale"] = 1.0
        if metadata.get("reward_cfg") is None:
            metadata["reward_cfg"] = {}

        vec_env = getattr(model, "get_vec_normalize_env", lambda: None)()
        active_vec = vec_env if (vec_env is not None and hasattr(vec_env, "save")) else None
        staged: List[StagedOp] = []
        try:
            primary_ops = stage_sb3_bundle(model, destinations[0], metadata, vec_env=active_vec)
            staged.extend(primary_ops)
            primary_model_tmp = primary_ops[0][0]
            assert primary_model_tmp is not None
            for extra_dst in destinations[1:]:
                extra_ops = stage_bundle(
                    extra_dst,
                    {COMPONENT_MODEL: lambda p, src=primary_model_tmp: shutil.copyfile(str(src), str(p))},
                    metadata,
                )
                staged.extend(extra_ops)
            return staged
        except Exception:
            _cleanup_paths([tmp for tmp, _ in staged])
            raise

    staged_raw: List[StagedOp] = []
    primary_tmp = create_sibling_temp_path(destinations[0], kind="tmp")
    staged_raw.append((primary_tmp, destinations[0]))
    try:
        model.save(str(primary_tmp))
        for extra_dst in destinations[1:]:
            extra_tmp = create_sibling_temp_path(extra_dst, kind="tmp")
            staged_raw.append((extra_tmp, extra_dst))
            shutil.copyfile(str(primary_tmp), str(extra_tmp))
        return staged_raw
    except Exception:
        _cleanup_paths([tmp for tmp, _ in staged_raw])
        raise


def _publish_staged_artifacts(staged: List[StagedOp]) -> None:
    """Publish staged temporary artifacts via the shared transactional publisher."""
    publish_staged_files(staged)


class LiveTrainingCallback(BaseCallback):
    """SB3 callback that streams training progress and enforces cooperative cancellation."""

    def __init__(
        self,
        update_queue: queue.Queue,
        total_timesteps: int,
        stop_event: Optional[threading.Event] = None,
        run_id: Optional[int] = None,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.update_queue = update_queue
        self.total_timesteps = total_timesteps
        self.stop_event = stop_event
        self.run_id = run_id
        self.stopped_by_request = False
        self.last_emit_time = time.time()
        self.current_episode = 0
        self.episode_rewards = []
        self.current_ep_reward = 0.0

    def _on_step(self) -> bool:
        if self.stop_event is not None and self.stop_event.is_set():
            self.stopped_by_request = True
            return False

        # Accumulate reward
        reward = self.locals.get("rewards", [0.0])[0]
        self.current_ep_reward += reward

        done = self.locals.get("dones", [False])[0]
        if done:
            self.current_episode += 1
            self.episode_rewards.append(self.current_ep_reward)
            recent_mean = float(np.mean(self.episode_rewards[-20:])) if self.episode_rewards else self.current_ep_reward

            info = self.locals.get("infos", [{}])[0]
            savings = info.get("energy_savings_percent", 0.0)
            delay = info.get("avg_delay_ms", 1.0)
            active_cores = info.get("active_cores", [])

            progress_pct = round((self.num_timesteps / max(1, self.total_timesteps)) * 100, 1)

            payload: Dict[str, Any] = {
                "type": "train_progress",
                "timestep": self.num_timesteps,
                "total_timesteps": self.total_timesteps,
                "progress_pct": progress_pct,
                "episode": self.current_episode,
                "episode_reward": round(float(self.current_ep_reward), 2),
                "mean_reward": round(recent_mean, 2),
                "savings_pct": savings,
                "delay_ms": delay,
                "active_cores_count": len(active_cores),
                "status": "TRAINING",
            }
            if self.run_id is not None:
                payload["run_id"] = self.run_id
            self.update_queue.put(payload)
            self.current_ep_reward = 0.0

        return True


class LiveTrainingManager:
    """Thread-safe lifecycle manager for interactive background RL training sessions.

    Lifecycle states:
      - IDLE: no active run and no live worker thread.
      - RUNNING: training or temporary artifact staging is in progress (cancellable).
      - STOPPING: cancellation accepted or worker winding down until thread exit.
      - PUBLISHING: past the cancellation linearization point; replacing final checkpoints
        (non-cancellable).
    """

    def __init__(self, models_dir: Optional[Path] = None):
        self._lock = threading.Lock()
        self._state: str = STATE_IDLE
        self._run_counter: int = 0
        self._active_run_id: Optional[int] = None
        self._worker_thread: Optional[threading.Thread] = None
        self.stop_flag: threading.Event = threading.Event()
        self.telemetry_queue: queue.Queue = queue.Queue()
        self.model: Optional[Any] = None
        self.last_published_algo: Optional[str] = None
        self.last_published_topology: Optional[str] = None
        self.last_published_path: Optional[Path] = None
        self.models_dir: Path = (models_dir if models_dir is not None else DEFAULT_MODELS_DIR).resolve()

    def _effective_state_locked(self) -> str:
        """Compute observable state under ``self._lock`` without reporting IDLE while worker is alive."""
        if self._state != STATE_IDLE:
            return self._state
        if _is_thread_alive(self._worker_thread):
            return STATE_STOPPING
        self._worker_thread = None
        return STATE_IDLE

    @property
    def active_thread(self) -> Optional[threading.Thread]:
        """Return the active or still-exiting worker thread, or None once physically terminated."""
        with self._lock:
            if self._worker_thread is None:
                return None
            if self._state == STATE_IDLE and not _is_thread_alive(self._worker_thread):
                self._worker_thread = None
                return None
            return self._worker_thread

    @property
    def state(self) -> str:
        """Return current observable lifecycle state: IDLE, RUNNING, STOPPING, or PUBLISHING."""
        with self._lock:
            return self._effective_state_locked()

    @property
    def is_training(self) -> bool:
        """Return True while a training worker is active, publishing, or physically exiting."""
        with self._lock:
            return self._effective_state_locked() != STATE_IDLE

    @property
    def is_stopping(self) -> bool:
        """Return True when cancellation has been requested or worker is winding down."""
        with self._lock:
            return self._effective_state_locked() == STATE_STOPPING

    def _drain_telemetry_queue(self) -> None:
        """Discard unconsumed telemetry events left over from prior completed/stopped runs."""
        while True:
            try:
                self.telemetry_queue.get_nowait()
            except queue.Empty:
                return

    def _build_env(self, topology_type: str) -> GreenNetworkEnv:
        """Create a fresh training environment for the validated topology."""
        return GreenNetworkEnv(topology_type=topology_type, max_steps_per_episode=120, training_mode=True)

    def _build_model(self, algo: str, env: Any, lr: float) -> Any:
        """Instantiate an SB3 PPO or DQN model using shared configuration constants."""
        if algo == "PPO":
            policy_kwargs = dict(net_arch=dict(pi=[128, 128], vf=[128, 128]))
            return PPO(
                "MlpPolicy",
                env,
                learning_rate=lr,
                n_steps=PPO_N_STEPS,
                batch_size=PPO_BATCH_SIZE,
                n_epochs=PPO_N_EPOCHS,
                policy_kwargs=policy_kwargs,
                verbose=0,
            )
        return DQN(
            "MlpPolicy",
            env,
            learning_rate=lr,
            buffer_size=DQN_BUFFER_SIZE,
            learning_starts=DQN_LEARNING_STARTS,
            batch_size=DQN_BATCH_SIZE,
            train_freq=DQN_TRAIN_FREQ,
            gradient_steps=DQN_GRADIENT_STEPS,
            verbose=0,
        )

    def _release_run_state(self, run_id: int, clear_thread: bool = False) -> None:
        """Release run ownership only if ``run_id`` still owns the active slot.

        By default retains ``_worker_thread`` so ``_effective_state_locked`` observes
        physical thread termination before reporting IDLE or permitting a restart.
        Pass ``clear_thread=True`` only when ``Thread.start()`` failed before launch.
        """
        with self._lock:
            if self._active_run_id == run_id:
                self._state = STATE_IDLE
                self._active_run_id = None
                if clear_thread:
                    self._worker_thread = None

    def _resolve_destinations(self, algo: str, topology_type: str) -> List[Path]:
        """Resolve all validated checkpoint output paths for ``(algo, topology_type)``.

        Only PPO on fattree_k4 updates the legacy ``ppo_green_agent.zip`` default alias;
        DQN never writes to or overwrites a PPO artifact.
        """
        primary_path = resolve_model_save_path(algo, topology_type, models_dir=self.models_dir)
        destinations = [primary_path]
        if algo == "PPO" and topology_type == "fattree_k4":
            default_k4_path = (self.models_dir / "ppo_green_agent.zip").resolve(strict=False)
            if not default_k4_path.is_relative_to(self.models_dir) or default_k4_path.parent != self.models_dir:
                raise ValueError("Default model path escapes trusted models directory.")
            destinations.append(default_k4_path)
        return destinations

    def _enter_publishing_if_not_cancelled(self, run_id: int, run_stop_event: threading.Event) -> bool:
        """Linearization point between cancellation and final checkpoint publication.

        Atomically transitions ``RUNNING -> PUBLISHING`` under ``self._lock`` iff this run
        still owns the active slot and no cancellation was accepted. Once in ``PUBLISHING``,
        subsequent ``stop_training()`` calls are rejected as non-cancellable.
        """
        with self._lock:
            if self._active_run_id != run_id or self._state != STATE_RUNNING or run_stop_event.is_set():
                return False
            self._state = STATE_PUBLISHING
            return True

    def _run_training_worker(
        self,
        run_id: int,
        run_stop_event: threading.Event,
        algo: str,
        timesteps: int,
        lr: float,
        topology_type: str,
        destinations: List[Path],
    ) -> None:
        """Execute one isolated training run with linearized cancellation and safe rollback."""
        env: Optional[Any] = None
        staged_artifacts: List[Tuple[Path, Path]] = []
        try:
            if run_stop_event.is_set():
                self.telemetry_queue.put({
                    "type": "train_stopped",
                    "run_id": run_id,
                    "status": "CANCELLED",
                    "message": "Eğitim başlamadan önce iptal edildi; mevcut model dosyaları korundu.",
                })
                return

            env = self._build_env(topology_type)
            callback = LiveTrainingCallback(
                self.telemetry_queue,
                total_timesteps=timesteps,
                stop_event=run_stop_event,
                run_id=run_id,
            )
            # Keep candidate model local to worker until all checkpoint publications succeed.
            candidate_model = self._build_model(algo, env, lr)

            self.telemetry_queue.put({
                "type": "train_start",
                "run_id": run_id,
                "algo": algo,
                "topology": topology_type,
                "total_timesteps": timesteps,
                "message": f"{algo} ({topology_type}) Ajan Eğitimi Başlatıldı...",
            })

            candidate_model.learn(total_timesteps=timesteps, callback=callback)

            if run_stop_event.is_set() or callback.stopped_by_request:
                self.telemetry_queue.put({
                    "type": "train_stopped",
                    "run_id": run_id,
                    "status": "CANCELLED",
                    "message": "Eğitim kullanıcı isteğiyle durduruldu; mevcut model dosyaları korundu.",
                })
                return

            # Stage all temporary artifacts outside self._lock while run remains cancellable.
            staged_artifacts = _stage_model_artifacts(
                candidate_model,
                destinations,
                algo=algo,
                env=env,
                topology_type=topology_type,
            )

            # Linearization point: commit to PUBLISHING or honor accepted cancellation.
            if not self._enter_publishing_if_not_cancelled(run_id, run_stop_event):
                _cleanup_paths([tmp for tmp, _ in staged_artifacts])
                staged_artifacts = []
                self.telemetry_queue.put({
                    "type": "train_stopped",
                    "run_id": run_id,
                    "status": "CANCELLED",
                    "message": "Eğitim yayın öncesinde iptal edildi; mevcut model dosyaları korundu.",
                })
                return

            _publish_staged_artifacts(staged_artifacts)
            staged_artifacts = []

            # Publish in-memory model reference only after every checkpoint destination succeeded.
            with self._lock:
                if self._active_run_id == run_id:
                    self.model = candidate_model
                    self.last_published_algo = algo
                    self.last_published_topology = topology_type
                    self.last_published_path = destinations[0]

            self.telemetry_queue.put({
                "type": "train_complete",
                "run_id": run_id,
                "status": "COMPLETED",
                "message": f"Model başarıyla eğitildi ve models/{destinations[0].name} dosyasına kaydedildi!",
            })
        except _PublicationRollbackError as rb_err:
            logger.error(
                "Training publication and rollback failed (run_id=%d, cause=%s, backups=%d)",
                run_id,
                rb_err.cause_name,
                len(rb_err.preserved_backups),
            )
            self.telemetry_queue.put({
                "type": "train_error",
                "run_id": run_id,
                "status": "ERROR",
                "rollback_succeeded": False,
                "backups_preserved": len(rb_err.preserved_backups),
                "error": (
                    f"Checkpoint publication failed ({rb_err.cause_name}) and rollback failed; "
                    "backup artifacts preserved."
                ),
            })
        except _PublicationRecoveredError as rec_err:
            logger.error(
                "Training publication failed; previous checkpoints restored (run_id=%d, cause=%s)",
                run_id,
                rec_err.cause_name,
            )
            self.telemetry_queue.put({
                "type": "train_error",
                "run_id": run_id,
                "status": "ERROR",
                "rollback_succeeded": True,
                "error": (
                    f"Checkpoint publication failed ({rec_err.cause_name}); "
                    "previous checkpoints restored."
                ),
            })
        except Exception as exc:
            logger.exception("Live training worker failed (run_id=%d)", run_id)
            self.telemetry_queue.put({
                "type": "train_error",
                "run_id": run_id,
                "status": "ERROR",
                "error": f"Training failed ({type(exc).__name__}).",
            })
        finally:
            if staged_artifacts:
                _cleanup_paths([tmp for tmp, _ in staged_artifacts])
            if env is not None:
                try:
                    env.close()
                except Exception:
                    logger.warning("Failed to close training environment cleanly (run_id=%d)", run_id)
            self._release_run_state(run_id)

    def start_training(
        self,
        algo: str = "PPO",
        timesteps: int = 5000,
        lr: float = 3e-4,
        topology_type: str = "fattree_k4",
    ) -> Dict[str, Any]:
        """Validate inputs and atomically reserve and launch a single background worker."""
        # Validate all inputs and output path containment before acquiring lock or mutating state.
        valid_algo = validate_algorithm(algo)
        valid_timesteps = validate_timesteps(timesteps, algo=valid_algo)
        valid_lr = validate_learning_rate(lr)
        valid_topology = validate_topology(topology_type)
        destinations = self._resolve_destinations(valid_algo, valid_topology)

        with self._lock:
            current_state = self._effective_state_locked()
            if current_state == STATE_STOPPING:
                return {
                    "status": "error",
                    "state": current_state,
                    "message": "Önceki eğitim durduruluyor, lütfen tamamlanmasını bekleyin.",
                }
            if current_state == STATE_PUBLISHING:
                return {
                    "status": "error",
                    "state": current_state,
                    "message": "Önceki eğitim modeli yayınlanıyor, lütfen tamamlanmasını bekleyin.",
                }
            if current_state != STATE_IDLE:
                return {
                    "status": "error",
                    "state": current_state,
                    "message": "Eğitim zaten devam ediyor.",
                }

            self._run_counter += 1
            run_id = self._run_counter
            run_stop_event = threading.Event()
            # Clear unconsumed stale events from prior runs before publishing events for run_id.
            self._drain_telemetry_queue()

            def _train_worker() -> None:
                self._run_training_worker(
                    run_id=run_id,
                    run_stop_event=run_stop_event,
                    algo=valid_algo,
                    timesteps=valid_timesteps,
                    lr=valid_lr,
                    topology_type=valid_topology,
                    destinations=destinations,
                )

            worker = threading.Thread(target=_train_worker, daemon=True)
            self._state = STATE_RUNNING
            self._active_run_id = run_id
            self.stop_flag = run_stop_event
            self._worker_thread = worker

        try:
            worker.start()
        except Exception:
            self._release_run_state(run_id, clear_thread=True)
            raise

        return {
            "status": "ok",
            "state": STATE_RUNNING,
            "run_id": run_id,
            "message": f"{valid_algo} eğitimi başlatıldı.",
        }

    def stop_training(self) -> Dict[str, Any]:
        """Request cooperative cancellation without blocking or prematurely reporting termination."""
        with self._lock:
            current_state = self._effective_state_locked()
            if current_state == STATE_IDLE:
                return {
                    "status": "error",
                    "state": STATE_IDLE,
                    "terminated": True,
                    "cancellable": False,
                    "message": "Aktif bir eğitim bulunmuyor.",
                }
            if current_state == STATE_PUBLISHING:
                return {
                    "status": "error",
                    "state": STATE_PUBLISHING,
                    "terminated": False,
                    "cancellable": False,
                    "run_id": self._active_run_id,
                    "message": "Eğitim tamamlandı ve model yayınlanıyor; bu aşamada iptal edilemez.",
                }
            if current_state == STATE_STOPPING:
                self.stop_flag.set()
                return {
                    "status": "ok",
                    "state": STATE_STOPPING,
                    "terminated": False,
                    "cancellable": True,
                    "run_id": self._active_run_id,
                    "message": "Eğitim durdurma isteği zaten işleniyor.",
                }
            self._state = STATE_STOPPING
            self.stop_flag.set()
            return {
                "status": "ok",
                "state": STATE_STOPPING,
                "terminated": False,
                "cancellable": True,
                "run_id": self._active_run_id,
                "message": "Eğitim durdurma isteği iletildi; çalışan iş parçacığının sonlanması bekleniyor.",
            }


class LiveHeadToHeadArena:
    """
    Executes a side-by-side battle between OSPF (Classic) and RL Agent (Ours)
    using isolated environment states, identical immutable per-step demand snapshots,
    and unified energy/carbon accounting over the configured ``step_duration_s``.

    When no validated RL policy is loaded, ``step()`` exposes ``rl_policy_loaded=False``
    and ``active_policy_type="UNLOADED"`` while returning ``None`` for all RL and
    comparison savings metrics (never substituting a hardcoded action or heuristic).
    """

    def __init__(
        self,
        topology_type: str = "fattree_k4",
        step_duration_s: Optional[float] = None,
        models_dir: Optional[Path] = None,
    ):
        self.topology_type = validate_topology(topology_type)
        self._step_duration_s = step_duration_s
        self.models_dir: Path = (models_dir if models_dir is not None else DEFAULT_MODELS_DIR).resolve()
        self.env_ospf = GreenNetworkEnv(
            topology_type=self.topology_type,
            max_steps_per_episode=500,
            step_duration_s=step_duration_s,
        )
        self.env_rl = GreenNetworkEnv(
            topology_type=self.topology_type,
            max_steps_per_episode=500,
            step_duration_s=step_duration_s,
        )
        self.ospf_agent = OSPFBaselineAgent(env=self.env_ospf)
        self.rl_agent: Optional[GreenRLAgent] = None
        self.step_idx = 0
        self.episodes_completed = 0
        self.total_joules_ospf = 0.0
        self.total_joules_rl = 0.0
        self.total_offered_mbit = 0.0
        self._arena_traffic_gen: Optional[TrafficGenerator] = None
        self._episode_rng: Optional[np.random.Generator] = None
        self._episode_done: bool = False
        self._seed: int = 101
        self.reset(seed=101)

    def set_topology(self, topology_type: str) -> None:
        """Switch arena topology and clear any previously loaded incompatible RL policy."""
        canonical = validate_topology(topology_type)
        self.topology_type = canonical
        self.env_ospf = GreenNetworkEnv(
            topology_type=canonical,
            max_steps_per_episode=500,
            step_duration_s=self._step_duration_s,
        )
        self.env_rl = GreenNetworkEnv(
            topology_type=canonical,
            max_steps_per_episode=500,
            step_duration_s=self._step_duration_s,
        )
        self.ospf_agent = OSPFBaselineAgent(env=self.env_ospf)
        self.rl_agent = None
        self.reset(seed=self._seed)

    def unload_rl_agent(self) -> None:
        """Clear the active RL policy so the arena reports UNLOADED truthfully."""
        self.rl_agent = None

    def load_rl_agent(
        self,
        model_path: Optional[str] = None,
        *,
        algo: Optional[str] = None,
    ) -> GreenRLAgent:
        """Resolve, validate, and load an explicit RL checkpoint without heuristic fallback."""
        resolved_path, resolved_algo = resolve_existing_checkpoint(
            self.topology_type,
            algo=algo,
            explicit_path=model_path,
            models_dir=self.models_dir,
            confine_to_models_dir=True,
        )
        agent = GreenRLAgent(
            env=self.env_rl,
            algo=resolved_algo,
            model_path=str(resolved_path),
            allow_heuristic_fallback=False,
        )
        self.rl_agent = agent
        self.reset(seed=self._seed)
        return agent

    def _has_loaded_rl_policy(self) -> bool:
        return bool(
            self.rl_agent is not None
            and getattr(self.rl_agent, "is_trained", False)
            and not getattr(self.rl_agent, "fallback_active", False)
        )

    def reset(self, seed: int = 101):
        self._seed = int(seed)
        self.step_idx = 0
        self.episodes_completed = 0
        self.total_joules_ospf = 0.0
        self.total_joules_rl = 0.0
        self.total_offered_mbit = 0.0
        self._episode_done = False
        self._episode_rng = np.random.default_rng(self._seed)
        self.obs_ospf, self.info_ospf = self.env_ospf.reset(seed=self._seed)
        self.obs_rl, self.info_rl = self.env_rl.reset(seed=self._seed)
        # Keep each environment's internal TrafficGenerator strictly isolated and drive both
        # from a dedicated arena generator that produces immutable per-step demand snapshots.
        self._arena_traffic_gen = TrafficGenerator(hosts=self.env_ospf.topology.hosts, seed=self._seed)

    def _reset_environments_for_next_episode(self) -> None:
        """Synchronously reset both environments to identical initial conditions without reseeding arena RNG."""
        assert self._episode_rng is not None
        next_env_seed = int(self._episode_rng.integers(0, 2**31 - 1))
        self.obs_ospf, self.info_ospf = self.env_ospf.reset(seed=next_env_seed)
        self.obs_rl, self.info_rl = self.env_rl.reset(seed=next_env_seed)
        self._episode_done = False

    def step(self) -> Dict[str, Any]:
        # Never step either environment past termination/truncation; synchronize both on episode boundary.
        if self._episode_done:
            self._reset_environments_for_next_episode()

        self.step_idx += 1
        assert self._arena_traffic_gen is not None
        demand_snapshot = tuple(self._arena_traffic_gen.generate_step_demands(active_flow_count=16))

        # 1. OSPF Step (receives an isolated copy of demand_snapshot)
        act_ospf = self.ospf_agent.predict(self.obs_ospf)
        self.obs_ospf, r_ospf, term_ospf, trunc_ospf, self.info_ospf = self.env_ospf.step(
            act_ospf, external_demands=demand_snapshot
        )
        ospf_w = float(self.info_ospf["total_power_w"])
        self.total_joules_ospf += float(self.info_ospf["step_energy_j"])
        step_dur_s = float(self.env_ospf.step_duration_s)
        self.total_offered_mbit += float(self.info_ospf.get("offered_mbps", 0.0)) * step_dur_s
        ospf_kwh = joules_to_kwh(self.total_joules_ospf)

        ospf_payload = {
            "power_w": ospf_w,
            "delay_ms": self.info_ospf["avg_delay_ms"],
            "active_cores": self.info_ospf["active_cores"],
            "congested": self.info_ospf["congested_links_count"],
            "packet_loss": self.info_ospf["packet_loss_percent"],
            "total_joules": round(self.total_joules_ospf, 1),
            "total_energy_kwh": round(ospf_kwh, 6),
        }

        # 2. Unloaded RL state: never execute fake actions or report fabricated savings.
        if not self._has_loaded_rl_policy():
            episode_ended = bool(term_ospf or trunc_ospf)
            if episode_ended:
                self._episode_done = True
                self.episodes_completed += 1
            return {
                "type": "battle_step",
                "step": self.step_idx,
                "step_duration_s": step_dur_s,
                "episode_ended": episode_ended,
                "episodes_completed": self.episodes_completed,
                "total_offered_mbit": self.total_offered_mbit,
                "rl_policy_loaded": False,
                "active_policy_type": "UNLOADED",
                "policy_origin": None,
                "ospf": ospf_payload,
                "rl": {
                    "power_w": None,
                    "delay_ms": None,
                    "active_cores": None,
                    "congested": None,
                    "packet_loss": None,
                    "total_joules": None,
                    "total_energy_kwh": None,
                },
                "comparison": {
                    "watts_saved": None,
                    "percent_saved": None,
                    "energy_savings_percent": None,
                    "cumulative_joules_saved": None,
                    "carbon_saved_kg": None,
                    "carbon_saved_grams": None,
                },
            }

        # 3. Loaded RL Step (receives an identical isolated copy of demand_snapshot)
        assert self.rl_agent is not None
        act_rl = self.rl_agent.predict(self.obs_rl, deterministic=True)
        self.obs_rl, r_rl, term_rl, trunc_rl, self.info_rl = self.env_rl.step(
            act_rl, external_demands=demand_snapshot
        )

        rl_w = float(self.info_rl["total_power_w"])
        self.total_joules_rl += float(self.info_rl["step_energy_j"])

        episode_ended = bool(term_ospf or trunc_ospf or term_rl or trunc_rl)
        if episode_ended:
            self._episode_done = True
            self.episodes_completed += 1

        rl_kwh = joules_to_kwh(self.total_joules_rl)
        joules_saved = self.total_joules_ospf - self.total_joules_rl
        energy_saved_pct = compute_energy_savings_percent(self.total_joules_ospf, self.total_joules_rl)
        power_saved_pct = compute_energy_savings_percent(ospf_w, rl_w)
        ci_kg_per_kwh = float(self.env_rl.power_model.profile.base_carbon_intensity_g_per_kwh) / 1000.0
        saved_carbon_kg = carbon_savings_kg(ospf_kwh, rl_kwh, ci_kg_per_kwh)

        return {
            "type": "battle_step",
            "step": self.step_idx,
            "step_duration_s": float(self.env_rl.step_duration_s),
            "episode_ended": episode_ended,
            "episodes_completed": self.episodes_completed,
            "total_offered_mbit": self.total_offered_mbit,
            "rl_policy_loaded": True,
            "active_policy_type": self.rl_agent.active_policy_type,
            "policy_origin": self.rl_agent.policy_origin,
            "ospf": ospf_payload,
            "rl": {
                "power_w": rl_w,
                "delay_ms": self.info_rl["avg_delay_ms"],
                "active_cores": self.info_rl["active_cores"],
                "congested": self.info_rl["congested_links_count"],
                "packet_loss": self.info_rl["packet_loss_percent"],
                "total_joules": round(self.total_joules_rl, 1),
                "total_energy_kwh": round(rl_kwh, 6),
            },
            "comparison": {
                "watts_saved": round(ospf_w - rl_w, 1),
                "percent_saved": round(power_saved_pct, 2) if power_saved_pct is not None else None,
                "energy_savings_percent": round(energy_saved_pct, 2) if energy_saved_pct is not None else None,
                "cumulative_joules_saved": round(joules_saved, 1),
                "carbon_saved_kg": round(saved_carbon_kg, 6),
                "carbon_saved_grams": round(saved_carbon_kg * 1000.0, 2),
            },
        }
