"""Verified multi-file checkpoint bundles for Stable-Baselines3 models.

A checkpoint bundle for ``<stem>.zip`` consists of:

* ``<stem>.zip``                 SB3 model archive (required)
* ``<stem>_vecnormalize.pkl``    VecNormalize statistics (optional)
* ``<stem>_replay_buffer.pkl``   DQN replay buffer (optional)
* ``<stem>_metadata.json``       metadata + bundle manifest (required for verified bundles)

The manifest binds every payload component to one ``bundle_id`` with a SHA-256 digest
and byte size. Consumers call :func:`verify_bundle` before deserializing anything, so
stale, missing, corrupted or mixed-generation components are rejected (fail closed).

Publication guarantees (stated precisely, not overstated):

* Every component is serialized to a sibling temporary file and digested before any
  destination is modified.
* Destinations are replaced one at a time with ``os.replace`` after sibling backups were
  copied; obsolete sidecars are removed within the same transaction. The metadata
  manifest is published last, so any partially published bundle fails verification.
* On a publication error, previously existing files are restored from their backups and
  newly created files are removed. If the rollback itself fails, the affected backups are
  preserved on disk and :class:`BundlePublicationRollbackError` is raised.
* This is **not** a multi-file atomic commit and gives no crash/power-loss consistency
  guarantee; it guarantees that inconsistent bundles are detected and rejected.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple
import uuid

from stable_baselines3.common.vec_env import DummyVecEnv, VecEnvWrapper

logger = logging.getLogger(__name__)

METADATA_SCHEMA_VERSION: int = 2
BUNDLE_SCHEMA_VERSION: int = 1

COMPONENT_MODEL: str = "model"
COMPONENT_VECNORMALIZE: str = "vecnormalize"
COMPONENT_REPLAY_BUFFER: str = "replay_buffer"
COMPONENT_METADATA: str = "metadata"

# Publication order: payload first, metadata manifest strictly last.
PAYLOAD_COMPONENTS: Tuple[str, ...] = (COMPONENT_MODEL, COMPONENT_VECNORMALIZE, COMPONENT_REPLAY_BUFFER)
COMPONENT_LABELS: Dict[str, str] = {
    COMPONENT_MODEL: "SB3 model archive",
    COMPONENT_VECNORMALIZE: "VecNormalize state",
    COMPONENT_REPLAY_BUFFER: "DQN replay buffer",
}
SUPPORTED_ALGORITHMS: Tuple[str, ...] = ("PPO", "DQN")

# (tmp_path or None for deletion, final destination)
StagedOp = Tuple[Optional[Path], Path]


class CheckpointBundleError(ValueError):
    """Raised when a checkpoint bundle is malformed, incomplete, stale or inconsistent."""


class BundlePublicationRecoveredError(RuntimeError):
    """Raised when publication failed but every modified destination was restored."""

    def __init__(self, cause_name: str) -> None:
        super().__init__(f"Publication failed ({cause_name}); previous checkpoints restored.")
        self.cause_name = cause_name


class BundlePublicationRollbackError(RuntimeError):
    """Raised when publication failed and rollback could not restore every destination."""

    def __init__(self, cause_name: str, preserved_backups: List[Path]) -> None:
        super().__init__(f"Publication failed ({cause_name}) and rollback failed.")
        self.cause_name = cause_name
        self.preserved_backups = preserved_backups


# ---------------------------------------------------------------------------
# Paths and file helpers
# ---------------------------------------------------------------------------
def unwrap_base_env(env: Any) -> Any:
    """Safely unwrap VecEnvWrapper, DummyVecEnv and Gymnasium wrappers to the base env."""
    curr = env
    visited: set[int] = set()
    while curr is not None and id(curr) not in visited:
        visited.add(id(curr))
        if isinstance(curr, VecEnvWrapper):
            curr = curr.venv
        elif isinstance(curr, DummyVecEnv) and getattr(curr, "envs", None):
            curr = curr.envs[0]
        elif hasattr(curr, "env"):
            curr = curr.env
        else:
            break
    return curr


def bundle_component_paths(model_path: str | os.PathLike) -> Dict[str, Path]:
    """Return the canonical paths of every bundle component for ``model_path``."""
    p = Path(model_path)
    return {
        COMPONENT_MODEL: p,
        COMPONENT_VECNORMALIZE: p.with_name(f"{p.stem}_vecnormalize.pkl"),
        COMPONENT_REPLAY_BUFFER: p.with_name(f"{p.stem}_replay_buffer.pkl"),
        COMPONENT_METADATA: p.with_name(f"{p.stem}_metadata.json"),
    }


def checkpoint_metadata_path(model_path: str) -> str:
    """Return sidecar metadata JSON path corresponding to a ``.zip`` checkpoint."""
    return str(bundle_component_paths(model_path)[COMPONENT_METADATA])


def vecnormalize_path(model_path: str) -> str:
    """Return sidecar VecNormalize pickle path corresponding to a ``.zip`` checkpoint."""
    return str(bundle_component_paths(model_path)[COMPONENT_VECNORMALIZE])


def replay_buffer_path(model_path: str) -> str:
    """Return sidecar DQN replay buffer path corresponding to a ``.zip`` checkpoint."""
    return str(bundle_component_paths(model_path)[COMPONENT_REPLAY_BUFFER])


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of ``path``."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_sibling_temp_path(target: Path, kind: str = "tmp") -> Path:
    """Allocate a unique ``.<stem>.<rand>.<kind><suffix>`` file next to ``target``."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=str(target.parent), prefix=f".{target.stem}.", suffix=f".{kind}{target.suffix}")
    os.close(fd)
    return Path(name)


def cleanup_paths(paths: Iterable[Optional[Path]]) -> None:
    """Best-effort removal of temporary or backup files."""
    for path in paths:
        if path is None:
            continue
        try:
            path.unlink(missing_ok=True)
        except OSError:
            logger.warning("Failed to remove temporary artifact: %s", path.name)


# ---------------------------------------------------------------------------
# Metadata construction and validation
# ---------------------------------------------------------------------------
def build_checkpoint_metadata(
    *,
    algo: str,
    env: Any,
    gamma: Optional[float],
    policy_origin: str,
    num_timesteps: int,
    topology_type: Optional[str] = None,
    observation_space: Any = None,
    action_space: Any = None,
    learning_rate: Any = None,
) -> Dict[str, Any]:
    """Describe a checkpoint from the actual model/environment configuration.

    Unknown values are stored as ``None`` (never fabricated); :func:`verify_bundle`
    rejects such metadata. Normalization and replay flags are derived from the staged
    artifacts by :func:`stage_bundle`.
    """
    base_env = unwrap_base_env(env)
    obs_space = observation_space if observation_space is not None else getattr(base_env, "observation_space", None)
    act_space = action_space if action_space is not None else getattr(base_env, "action_space", None)
    obs_shape = getattr(obs_space, "shape", None)
    reward_cfg = getattr(base_env, "reward_cfg", None)
    reward_scale = getattr(base_env, "reward_scale", None)
    topo = topology_type if topology_type is not None else getattr(base_env, "topology_type", None)
    green_mode = getattr(base_env, "green_mode", None)
    return {
        "schema_version": METADATA_SCHEMA_VERSION,
        "algo": str(algo).upper(),
        "topology_type": str(topo) if topo is not None else None,
        "green_mode": str(green_mode) if green_mode is not None else None,
        "policy_origin": str(policy_origin),
        "observation_space_shape": [int(d) for d in obs_shape] if obs_shape is not None else None,
        "action_space_n": int(act_space.n) if hasattr(act_space, "n") else None,
        "gamma": float(gamma) if isinstance(gamma, (int, float)) else None,
        "reward_scale": float(reward_scale) if isinstance(reward_scale, (int, float)) else None,
        "reward_cfg": {str(k): float(v) for k, v in reward_cfg.items()} if isinstance(reward_cfg, Mapping) else None,
        "num_timesteps": int(num_timesteps),
        "learning_rate": float(learning_rate) if isinstance(learning_rate, (int, float)) else None,
    }


def build_sb3_checkpoint_metadata(
    model: Any,
    *,
    algo: str,
    policy_origin: str,
    env: Any = None,
    topology_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Build metadata for a raw SB3 model using its own spaces, gamma and timesteps."""
    target_env = env if env is not None else model.get_env()
    return build_checkpoint_metadata(
        algo=algo,
        env=target_env,
        gamma=getattr(model, "gamma", None),
        policy_origin=policy_origin,
        num_timesteps=int(getattr(model, "num_timesteps", 0)),
        topology_type=topology_type,
        observation_space=getattr(model, "observation_space", None),
        action_space=getattr(model, "action_space", None),
        learning_rate=getattr(model, "learning_rate", None),
    )


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def validate_metadata_schema(metadata: Any) -> None:
    """Strictly validate checkpoint metadata and its bundle manifest."""

    def fail(reason: str) -> None:
        raise CheckpointBundleError(f"Malformed checkpoint metadata: {reason}.")

    if not isinstance(metadata, dict):
        fail("top-level JSON value is not an object")
    if metadata.get("schema_version") != METADATA_SCHEMA_VERSION:
        fail(f"unsupported schema_version {metadata.get('schema_version')!r}")
    if metadata.get("algo") not in SUPPORTED_ALGORITHMS:
        fail(f"unsupported algo {metadata.get('algo')!r}")
    for key in ("topology_type", "green_mode", "policy_origin"):
        if not isinstance(metadata.get(key), str) or not metadata[key]:
            fail(f"'{key}' must be a non-empty string")
    shape = metadata.get("observation_space_shape")
    if not isinstance(shape, list) or not shape or not all(_is_int(d) and d > 0 for d in shape):
        fail("'observation_space_shape' must be a non-empty list of positive integers")
    if not _is_int(metadata.get("action_space_n")) or metadata["action_space_n"] < 1:
        fail("'action_space_n' must be a positive integer")
    gamma = metadata.get("gamma")
    if not _is_number(gamma) or not (0.0 < float(gamma) <= 1.0):
        fail("'gamma' must be a finite number in (0, 1]")
    if not _is_number(metadata.get("reward_scale")) or float(metadata["reward_scale"]) <= 0.0:
        fail("'reward_scale' must be a finite positive number")
    reward_cfg = metadata.get("reward_cfg")
    if not isinstance(reward_cfg, dict) or not all(isinstance(k, str) and _is_number(v) for k, v in reward_cfg.items()):
        fail("'reward_cfg' must map strings to finite numbers")
    if not _is_int(metadata.get("num_timesteps")) or metadata["num_timesteps"] < 0:
        fail("'num_timesteps' must be a non-negative integer")
    for key in ("use_vec_normalize", "norm_obs", "norm_reward", "has_replay_buffer"):
        if not isinstance(metadata.get(key), bool):
            fail(f"'{key}' must be a boolean")

    bundle = metadata.get("bundle")
    if not isinstance(bundle, dict) or bundle.get("schema_version") != BUNDLE_SCHEMA_VERSION:
        fail("missing or unsupported bundle manifest")
    bundle_id = bundle.get("bundle_id")
    if not isinstance(bundle_id, str) or len(bundle_id) != 32 or any(c not in "0123456789abcdef" for c in bundle_id):
        fail("'bundle.bundle_id' must be a 32-character lowercase hex string")
    components = bundle.get("components")
    if not isinstance(components, dict) or COMPONENT_MODEL not in components:
        fail("bundle manifest must list the model component")
    unknown = set(components) - set(PAYLOAD_COMPONENTS)
    if unknown:
        fail(f"unknown bundle components {sorted(unknown)}")
    for name, entry in components.items():
        digest = entry.get("sha256") if isinstance(entry, dict) else None
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            fail(f"component '{name}' has an invalid sha256 digest")
        if not _is_int(entry.get("bytes")) or entry["bytes"] < 1:
            fail(f"component '{name}' has an invalid byte size")

    if metadata["use_vec_normalize"] != (COMPONENT_VECNORMALIZE in components):
        fail("'use_vec_normalize' disagrees with the bundle components")
    if metadata["has_replay_buffer"] != (COMPONENT_REPLAY_BUFFER in components):
        fail("'has_replay_buffer' disagrees with the bundle components")
    if metadata["has_replay_buffer"] and metadata["algo"] != "DQN":
        fail("only DQN bundles may contain a replay buffer")
    if metadata["use_vec_normalize"]:
        cfg = metadata.get("vecnormalize_config")
        if not isinstance(cfg, dict):
            fail("'vecnormalize_config' is required when use_vec_normalize is true")
        if not _is_number(cfg.get("gamma")) or not isinstance(cfg.get("norm_obs"), bool) or not isinstance(cfg.get("norm_reward"), bool):
            fail("'vecnormalize_config' must contain numeric gamma and boolean norm_obs/norm_reward")
        if cfg["norm_obs"] != metadata["norm_obs"] or cfg["norm_reward"] != metadata["norm_reward"]:
            fail("'vecnormalize_config' disagrees with norm_obs/norm_reward")
        if abs(float(cfg["gamma"]) - float(gamma)) > 1e-9:
            fail("VecNormalize gamma differs from the model gamma")
    elif metadata["norm_obs"] or metadata["norm_reward"]:
        fail("norm_obs/norm_reward set without a VecNormalize component")


def _read_metadata(meta_path: Path) -> Dict[str, Any]:
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckpointBundleError(f"Malformed checkpoint metadata in {meta_path.name}: {type(exc).__name__}.") from exc
    validate_metadata_schema(data)
    return data


def load_checkpoint_metadata(model_path: str, required: bool = False) -> Optional[Dict[str, Any]]:
    """Read and schema-validate checkpoint metadata without fabricating missing fields.

    Digest verification of the payload is performed by :func:`verify_bundle`.
    """
    meta_path = bundle_component_paths(model_path)[COMPONENT_METADATA]
    if not meta_path.is_file():
        if required:
            raise FileNotFoundError(
                f"Required checkpoint metadata not found: {meta_path}. "
                "Cannot fabricate missing metadata for a verified bundle."
            )
        return None
    return _read_metadata(meta_path)


def validate_checkpoint_compatibility(
    metadata: Dict[str, Any],
    *,
    env: Any,
    expected_algo: Optional[str] = None,
    expected_gamma: Optional[float] = None,
    check_reward_cfg: bool = False,
) -> None:
    """Validate checkpoint metadata against the target environment and training configuration."""
    base_env = unwrap_base_env(env)
    ckpt_algo = str(metadata.get("algo", "")).upper()
    if expected_algo is not None and ckpt_algo != str(expected_algo).upper():
        raise ValueError(f"Checkpoint algorithm mismatch: expected '{str(expected_algo).upper()}', got '{ckpt_algo}'.")

    ckpt_topo = metadata.get("topology_type")
    env_topo = getattr(base_env, "topology_type", None)
    if ckpt_topo is not None and env_topo is not None and str(ckpt_topo) != str(env_topo):
        raise ValueError(f"Checkpoint topology mismatch: expected '{env_topo}', got '{ckpt_topo}'.")

    ckpt_gmode = metadata.get("green_mode")
    env_gmode = getattr(base_env, "green_mode", None)
    if ckpt_gmode is not None and env_gmode is not None and str(ckpt_gmode).lower() != str(env_gmode).lower():
        raise ValueError(f"Checkpoint green_mode mismatch: expected '{env_gmode}', got '{ckpt_gmode}'.")

    ckpt_obs = metadata.get("observation_space_shape")
    env_obs = list(getattr(base_env.observation_space, "shape", ()))
    if ckpt_obs is not None and list(ckpt_obs) != env_obs:
        raise ValueError(f"Checkpoint observation space mismatch: expected {env_obs}, got {ckpt_obs}.")

    ckpt_act = metadata.get("action_space_n")
    env_act = int(getattr(base_env.action_space, "n", 0))
    if ckpt_act is not None and int(ckpt_act) != env_act:
        raise ValueError(f"Checkpoint action space mismatch: expected Discrete({env_act}), got Discrete({ckpt_act}).")

    if expected_gamma is not None and metadata.get("gamma") is not None:
        if abs(float(metadata["gamma"]) - float(expected_gamma)) > 1e-9:
            raise ValueError(
                f"Checkpoint discount factor gamma mismatch: expected {expected_gamma}, got {metadata['gamma']}."
            )

    if check_reward_cfg:
        ckpt_rcfg = metadata.get("reward_cfg")
        env_rcfg = getattr(base_env, "reward_cfg", None)
        if ckpt_rcfg is not None and env_rcfg is not None and dict(ckpt_rcfg) != dict(env_rcfg):
            raise ValueError(f"Checkpoint reward_cfg mismatch: expected {env_rcfg}, got {ckpt_rcfg}.")
        ckpt_scale = metadata.get("reward_scale")
        env_scale = getattr(base_env, "reward_scale", None)
        if ckpt_scale is not None and env_scale is not None and abs(float(ckpt_scale) - float(env_scale)) > 1e-9:
            raise ValueError(f"Checkpoint reward_scale mismatch: expected {env_scale}, got {ckpt_scale}.")


def validate_vecnormalize_state(vec_env: Any, metadata: Dict[str, Any], observation_space: Any) -> None:
    """Check a deserialized VecNormalize against verified metadata and the target observation space."""
    cfg = metadata["vecnormalize_config"]
    if bool(vec_env.norm_obs) != metadata["norm_obs"] or bool(vec_env.norm_reward) != metadata["norm_reward"]:
        raise CheckpointBundleError("Loaded VecNormalize norm_obs/norm_reward disagree with checkpoint metadata.")
    if abs(float(vec_env.gamma) - float(cfg["gamma"])) > 1e-9 or abs(float(vec_env.gamma) - float(metadata["gamma"])) > 1e-9:
        raise CheckpointBundleError(
            f"Loaded VecNormalize gamma ({vec_env.gamma}) disagrees with checkpoint model gamma ({metadata['gamma']})."
        )
    if vec_env.observation_space != observation_space:
        raise CheckpointBundleError("Loaded VecNormalize observation space does not match the environment.")
    if vec_env.norm_obs and tuple(vec_env.obs_rms.mean.shape) != tuple(observation_space.shape):
        raise CheckpointBundleError("Loaded VecNormalize observation statistics have an incompatible shape.")


# ---------------------------------------------------------------------------
# Staging, publication, verification and promotion
# ---------------------------------------------------------------------------
def stage_bundle(
    model_path: str | os.PathLike,
    writers: Mapping[str, Callable[[Path], None]],
    metadata: Mapping[str, Any],
) -> List[StagedOp]:
    """Serialize every component to sibling temp files and stage the digest manifest.

    Components absent from ``writers`` are staged as deletions so obsolete sidecars of a
    previous generation are removed during publication. No destination is modified.
    """
    unknown = set(writers) - set(PAYLOAD_COMPONENTS)
    if unknown or COMPONENT_MODEL not in writers:
        raise ValueError(f"Invalid bundle writers {sorted(writers)}; a model writer is required.")
    paths = bundle_component_paths(model_path)
    staged: List[StagedOp] = []
    try:
        digests: Dict[str, Dict[str, Any]] = {}
        for name in PAYLOAD_COMPONENTS:
            if name not in writers:
                staged.append((None, paths[name]))
                continue
            tmp = create_sibling_temp_path(paths[name])
            staged.append((tmp, paths[name]))
            writers[name](tmp)
            size = tmp.stat().st_size if tmp.is_file() else 0
            if size < 1:
                raise CheckpointBundleError(f"Staging produced an empty {COMPONENT_LABELS[name]}.")
            digests[name] = {"sha256": sha256_file(tmp), "bytes": int(size)}

        payload = dict(metadata)
        payload["schema_version"] = METADATA_SCHEMA_VERSION
        payload["use_vec_normalize"] = COMPONENT_VECNORMALIZE in writers
        payload["has_replay_buffer"] = COMPONENT_REPLAY_BUFFER in writers
        payload.setdefault("norm_obs", False)
        payload.setdefault("norm_reward", False)
        payload["bundle"] = {
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "bundle_id": uuid.uuid4().hex,
            "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "components": digests,
        }
        meta_tmp = create_sibling_temp_path(paths[COMPONENT_METADATA])
        staged.append((meta_tmp, paths[COMPONENT_METADATA]))
        meta_tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
        return staged
    except Exception:
        cleanup_paths(tmp for tmp, _ in staged)
        raise


def stage_sb3_bundle(
    model: Any,
    model_path: str | os.PathLike,
    metadata: Mapping[str, Any],
    *,
    vec_env: Any = None,
    save_replay_buffer: bool = False,
) -> List[StagedOp]:
    """Stage an SB3 model with optional VecNormalize state and replay buffer."""
    writers: Dict[str, Callable[[Path], None]] = {COMPONENT_MODEL: lambda p: model.save(str(p))}
    payload = dict(metadata)
    if vec_env is not None:
        writers[COMPONENT_VECNORMALIZE] = lambda p: vec_env.save(str(p))
        payload["norm_obs"] = bool(vec_env.norm_obs)
        payload["norm_reward"] = bool(vec_env.norm_reward)
        clip_obs_val = float(vec_env.clip_obs)
        clip_rew_val = float(vec_env.clip_reward)
        payload["vecnormalize_config"] = {
            "gamma": float(vec_env.gamma),
            "norm_obs": bool(vec_env.norm_obs),
            "norm_reward": bool(vec_env.norm_reward),
            "clip_obs": None if math.isinf(clip_obs_val) else clip_obs_val,
            "clip_reward": None if math.isinf(clip_rew_val) else clip_rew_val,
            "epsilon": float(vec_env.epsilon),
        }
    else:
        payload["norm_obs"] = False
        payload["norm_reward"] = False
        payload["vecnormalize_config"] = None
    if save_replay_buffer:
        writers[COMPONENT_REPLAY_BUFFER] = lambda p: model.save_replay_buffer(str(p))
    return stage_bundle(model_path, writers, payload)


def publish_staged_files(staged: List[StagedOp]) -> None:
    """Publish staged operations with sibling backups and best-effort rollback.

    Raises :class:`BundlePublicationRecoveredError` when all modified destinations were
    restored, or :class:`BundlePublicationRollbackError` (with preserved backups) when
    rollback failed. Does not provide multi-file crash atomicity.
    """
    destinations = [dst for _, dst in staged]
    remaining: List[Path] = [tmp for tmp, _ in staged if tmp is not None]
    if len(set(destinations)) != len(destinations):
        cleanup_paths(remaining)
        raise ValueError("Duplicate destinations in staged checkpoint publication.")

    backups: Dict[Path, Optional[Path]] = {}
    applied: List[Path] = []
    try:
        for dst in destinations:
            if dst.exists():
                bak = create_sibling_temp_path(dst, kind="bak")
                backups[dst] = bak
                shutil.copyfile(str(dst), str(bak))
            else:
                backups[dst] = None
        for tmp, dst in staged:
            if tmp is None:
                if dst.exists():
                    dst.unlink()
                    applied.append(dst)
                continue
            os.replace(str(tmp), str(dst))
            remaining.remove(tmp)
            applied.append(dst)
    except Exception as pub_exc:
        cleanup_paths(remaining)
        rollback_errors: List[Exception] = []
        preserved: List[Path] = []
        for dst in reversed(applied):
            bak = backups.get(dst)
            try:
                if bak is not None:
                    os.replace(str(bak), str(dst))
                else:
                    dst.unlink(missing_ok=True)
            except Exception as rb_exc:
                rollback_errors.append(rb_exc)
                logger.exception("Checkpoint rollback failed for %s", dst.name)
                if bak is not None and bak.exists():
                    preserved.append(bak)
        applied_set = set(applied)
        cleanup_paths(bak for dst, bak in backups.items() if dst not in applied_set)
        if rollback_errors:
            raise BundlePublicationRollbackError(type(pub_exc).__name__, preserved) from pub_exc
        raise BundlePublicationRecoveredError(type(pub_exc).__name__) from pub_exc

    cleanup_paths(backups.values())


def verify_bundle(model_path: str | os.PathLike, *, require_metadata: bool = True) -> Optional[Dict[str, Any]]:
    """Verify a checkpoint bundle before any component is deserialized.

    Returns verified metadata, or ``None`` for a legacy archive without metadata when
    ``require_metadata`` is False. Raises :class:`CheckpointBundleError` for malformed
    metadata, missing components, digest mismatches (corruption or mixed generations)
    and stale sidecars that are not part of the bundle.
    """
    paths = bundle_component_paths(model_path)
    if not paths[COMPONENT_MODEL].is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {paths[COMPONENT_MODEL]}")
    metadata = load_checkpoint_metadata(str(model_path), required=require_metadata)
    if metadata is None:
        return None

    bundle_id = metadata["bundle"]["bundle_id"]
    components = metadata["bundle"]["components"]
    for name in PAYLOAD_COMPONENTS:
        path = paths[name]
        label = COMPONENT_LABELS[name]
        if name in components:
            if not path.is_file():
                raise CheckpointBundleError(f"Checkpoint bundle {bundle_id} is missing its {label} component ({path.name}).")
            expected = components[name]
            if path.stat().st_size != expected["bytes"] or sha256_file(path) != expected["sha256"]:
                raise CheckpointBundleError(
                    f"Checkpoint bundle {bundle_id} {label} digest mismatch ({path.name}); "
                    "the bundle is corrupted or mixes checkpoint generations."
                )
        elif path.exists():
            raise CheckpointBundleError(
                f"Stale {label} sidecar {path.name} is not part of checkpoint bundle {bundle_id}; refusing to load."
            )
    return metadata


def reject_untrusted_legacy_sidecars(model_path: str | os.PathLike) -> None:
    """Reject sidecars next to a legacy archive: without metadata they cannot be trusted."""
    paths = bundle_component_paths(model_path)
    for name in (COMPONENT_VECNORMALIZE, COMPONENT_REPLAY_BUFFER):
        if paths[name].exists():
            raise CheckpointBundleError(
                f"Legacy checkpoint {paths[COMPONENT_MODEL].name} has no metadata, so its "
                f"{COMPONENT_LABELS[name]} sidecar ({paths[name].name}) cannot be verified; "
                "re-export it as a verified bundle."
            )


def save_sb3_bundle(
    model: Any,
    model_path: str | os.PathLike,
    metadata: Mapping[str, Any],
    *,
    vec_env: Any = None,
    save_replay_buffer: bool = False,
) -> Dict[str, Any]:
    """Stage, publish and re-verify an SB3 checkpoint bundle; returns verified metadata."""
    staged = stage_sb3_bundle(model, model_path, metadata, vec_env=vec_env, save_replay_buffer=save_replay_buffer)
    publish_staged_files(staged)
    verified = verify_bundle(model_path, require_metadata=True)
    assert verified is not None
    return verified


def promote_bundle(src_model_path: str | os.PathLike, dst_model_path: str | os.PathLike) -> Dict[str, Any]:
    """Copy a verified bundle to a new location as a complete, re-verified bundle.

    The source is verified first; the copies are digested again during staging and must
    match the source manifest, so a source modified mid-copy is rejected.
    """
    src_meta = verify_bundle(src_model_path, require_metadata=True)
    assert src_meta is not None
    src_paths = bundle_component_paths(src_model_path)
    src_components = src_meta["bundle"]["components"]
    writers: Dict[str, Callable[[Path], None]] = {
        name: (lambda p, s=src_paths[name]: shutil.copyfile(str(s), str(p))) for name in src_components
    }
    payload = {k: v for k, v in src_meta.items() if k != "bundle"}
    payload["promoted_from"] = {"bundle_id": src_meta["bundle"]["bundle_id"], "source": src_paths[COMPONENT_MODEL].name}
    staged = stage_bundle(dst_model_path, writers, payload)
    try:
        staged_meta = json.loads(staged[-1][0].read_text(encoding="utf-8"))  # type: ignore[union-attr]
        for name, entry in src_components.items():
            if staged_meta["bundle"]["components"][name]["sha256"] != entry["sha256"]:
                raise CheckpointBundleError(f"Source {COMPONENT_LABELS[name]} changed during promotion.")
    except Exception:
        cleanup_paths(tmp for tmp, _ in staged)
        raise
    publish_staged_files(staged)
    verified = verify_bundle(dst_model_path, require_metadata=True)
    assert verified is not None
    return verified


def remove_bundle(model_path: str | os.PathLike) -> None:
    """Transactionally delete every component of a bundle (model first, metadata last)."""
    paths = bundle_component_paths(model_path)
    ops: List[StagedOp] = [(None, paths[name]) for name in (*PAYLOAD_COMPONENTS, COMPONENT_METADATA)]
    publish_staged_files(ops)


def select_and_promote_safe_checkpoint(
    val_records: List[Dict[str, Any]],
    output_dir: str,
    primary_save_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Select and promote the highest-saving QoS-safe checkpoint bundle.

    Never promotes an unsafe ``final_model.zip`` when no QoS-safe candidate exists,
    and preserves any pre-existing valid deployment bundle untouched.
    """
    safe_checkpoints = [
        r for r in val_records
        if r.get("is_qos_safe", False) and r.get("ppo", {}).get("energy_savings_percent") is not None
    ]
    best_dest_path = os.path.join(output_dir, "best_model.zip")

    if safe_checkpoints:
        best_checkpoint = max(safe_checkpoints, key=lambda r: float(r["ppo"]["energy_savings_percent"]))
        promote_bundle(best_checkpoint["checkpoint_path"], best_dest_path)

        deployed_path: Optional[str] = None
        if primary_save_path:
            os.makedirs(os.path.dirname(primary_save_path) or ".", exist_ok=True)
            promote_bundle(best_dest_path, primary_save_path)
            deployed_path = primary_save_path

        return {
            "best_checkpoint": best_checkpoint,
            "safe_checkpoint_count": len(safe_checkpoints),
            "best_model_path": best_dest_path,
            "primary_model_path": deployed_path,
            "deployment_updated": bool(deployed_path),
            "selection_status": "SAFE_CANDIDATE_PROMOTED",
        }

    return {
        "best_checkpoint": None,
        "safe_checkpoint_count": 0,
        "best_model_path": None,
        "primary_model_path": None,
        "deployment_updated": False,
        "selection_status": "NO_QOS_SAFE_CHECKPOINT",
    }
