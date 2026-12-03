"""Targeted tests for REV-05 C2/C3/C4: verified checkpoint bundles and normalization integrity.

Clearly separates:
- Real bounded CPU-only SB3 PPO/DQN execution (normalization, single-pass inference,
  continuation restoration, periodic/live producers, bundle promotion).
- Controlled fault-injection tests (mocked save/os.replace failures for staging,
  publication rollback, and rollback-failure backup preservation).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.agents.checkpoint_bundle import (
    BundlePublicationRecoveredError,
    BundlePublicationRollbackError,
    CheckpointBundleError,
    build_sb3_checkpoint_metadata,
    bundle_component_paths,
    checkpoint_metadata_path,
    promote_bundle,
    remove_bundle,
    save_sb3_bundle,
    sha256_file,
    vecnormalize_path,
    verify_bundle,
)
from src.agents.live_trainer import LiveTrainingManager, PPO_N_STEPS
from src.agents.rl_agent import GreenRLAgent
from src.env.green_network_env import GreenNetworkEnv
from scripts.train_pilot_fattree_k4 import FatTreePilotCallback


def _train_small_ppo(
    tmp_path: Path,
    name: str,
    *,
    use_vec_normalize: bool = True,
    norm_obs: bool = True,
    norm_reward: bool = True,
    gamma: float = 0.97,
    seed: int = 42,
) -> tuple[GreenRLAgent, Path]:
    env = GreenNetworkEnv(topology_type="fattree_k4", k=4, max_steps_per_episode=32, training_mode=True)
    agent = GreenRLAgent(
        env=env,
        algo="PPO",
        device="cpu",
        seed=seed,
        use_vec_normalize=use_vec_normalize,
        norm_obs=norm_obs,
        norm_reward=norm_reward,
        gamma=gamma,
        use_shield=False,
    )
    ckpt = tmp_path / name
    agent.train(total_timesteps=256, save_path=str(ckpt))
    return agent, ckpt


# ---------------------------------------------------------------------------
# 1. Mixed generations, digest mismatch, malformed metadata, missing & stale sidecars
# ---------------------------------------------------------------------------
def test_bundle_rejects_digest_mismatch_mixed_generation_malformed_and_missing(tmp_path: Path):
    """Real SB3 bundles fail closed on corruption, mixed generations, malformed JSON, and missing files."""
    _, ckpt_a = _train_small_ppo(tmp_path, "gen_a.zip", seed=11)
    _, ckpt_b = _train_small_ppo(tmp_path, "gen_b.zip", seed=22)

    meta_a = verify_bundle(ckpt_a, require_metadata=True)
    assert meta_a is not None
    assert meta_a["use_vec_normalize"] is True
    assert "bundle_id" in meta_a["bundle"]

    # 1. Mixed generation: swap VecNormalize from gen_b into gen_a.
    vec_a = Path(vecnormalize_path(str(ckpt_a)))
    vec_b = Path(vecnormalize_path(str(ckpt_b)))
    orig_vec_a_bytes = vec_a.read_bytes()
    vec_a.write_bytes(vec_b.read_bytes())
    with pytest.raises(CheckpointBundleError, match="digest mismatch"):
        verify_bundle(ckpt_a, require_metadata=True)
    with pytest.raises(ValueError, match="digest mismatch"):
        GreenRLAgent(env=GreenNetworkEnv(topology_type="fattree_k4"), algo="PPO", model_path=str(ckpt_a), device="cpu")
    vec_a.write_bytes(orig_vec_a_bytes)
    assert verify_bundle(ckpt_a, require_metadata=True) is not None

    # 2. Corrupted model archive byte -> rejected before SB3 deserialization.
    orig_zip_bytes = ckpt_a.read_bytes()
    ckpt_a.write_bytes(orig_zip_bytes[:-1] + bytes([orig_zip_bytes[-1] ^ 0xFF]))
    with pytest.raises(CheckpointBundleError, match="digest mismatch"):
        verify_bundle(ckpt_a, require_metadata=True)
    ckpt_a.write_bytes(orig_zip_bytes)

    # 3. Missing required VecNormalize component -> rejected.
    vec_a.unlink()
    with pytest.raises(CheckpointBundleError, match="missing its VecNormalize"):
        verify_bundle(ckpt_a, require_metadata=True)
    vec_a.write_bytes(orig_vec_a_bytes)

    # 4. Malformed metadata (broken JSON + invalid schema_version).
    meta_path = Path(checkpoint_metadata_path(str(ckpt_a)))
    orig_meta_text = meta_path.read_text(encoding="utf-8")
    meta_path.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(CheckpointBundleError, match="Malformed checkpoint metadata"):
        verify_bundle(ckpt_a, require_metadata=True)

    bad_schema = json.loads(orig_meta_text)
    bad_schema["schema_version"] = 999
    meta_path.write_text(json.dumps(bad_schema), encoding="utf-8")
    with pytest.raises(CheckpointBundleError, match="unsupported schema_version"):
        verify_bundle(ckpt_a, require_metadata=True)
    meta_path.write_text(orig_meta_text, encoding="utf-8")


def test_obsolete_sidecar_removed_on_overwrite_and_stale_or_legacy_sidecar_rejected(tmp_path: Path):
    """Overwriting a normalized bundle with an unnormalized one deletes obsolete sidecars; stale/legacy sidecars fail closed."""
    _, ckpt = _train_small_ppo(tmp_path, "shared.zip", use_vec_normalize=True, norm_obs=True, seed=10)
    vec_file = Path(vecnormalize_path(str(ckpt)))
    assert vec_file.is_file()

    # Overwrite with an unnormalized model -> obsolete _vecnormalize.pkl must be removed transactionally.
    _, ckpt2 = _train_small_ppo(tmp_path, "shared.zip", use_vec_normalize=False, norm_obs=False, norm_reward=False, seed=20)
    assert ckpt2 == ckpt
    assert not vec_file.exists()
    meta2 = verify_bundle(ckpt, require_metadata=True)
    assert meta2 is not None and meta2["use_vec_normalize"] is False

    reloaded = GreenRLAgent(env=GreenNetworkEnv(topology_type="fattree_k4"), algo="PPO", model_path=str(ckpt), device="cpu")
    assert reloaded.use_vec_normalize is False

    # Manually plant a stale _vecnormalize.pkl next to the non-normalized bundle -> must fail closed.
    vec_file.write_bytes(b"STALE_SIDECAR")
    with pytest.raises(CheckpointBundleError, match="Stale VecNormalize"):
        verify_bundle(ckpt, require_metadata=True)
    with pytest.raises(ValueError, match="Stale VecNormalize"):
        GreenRLAgent(env=GreenNetworkEnv(topology_type="fattree_k4"), algo="PPO", model_path=str(ckpt), device="cpu")

    # Legacy archive without metadata + unverified sidecar -> must also fail closed.
    Path(checkpoint_metadata_path(str(ckpt))).unlink()
    with pytest.raises(ValueError, match="cannot be verified"):
        GreenRLAgent(env=GreenNetworkEnv(topology_type="fattree_k4"), algo="PPO", model_path=str(ckpt), device="cpu")


# ---------------------------------------------------------------------------
# 2. Controlled fault injection: staging, publication recovery, rollback failure
# ---------------------------------------------------------------------------
def test_staging_and_publication_fault_injection_rollback_and_backup_preservation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Fault injection (mocked save/os.replace) verifies rollback recovery and backup preservation on rollback failure."""
    agent, ckpt = _train_small_ppo(tmp_path, "tx.zip", use_vec_normalize=True, norm_obs=True, seed=5)
    paths = bundle_component_paths(ckpt)
    gen1_zip = paths["model"].read_bytes()
    gen1_vec = paths["vecnormalize"].read_bytes()
    gen1_meta = paths["metadata"].read_bytes()

    # A. Staging failure in vec_env.save leaves Gen 1 completely untouched and cleans temp files.
    orig_vec_save = agent._vec_normalize_env.save
    monkeypatch.setattr(agent._vec_normalize_env, "save", lambda _p: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        agent.save_checkpoint(str(ckpt))
    monkeypatch.setattr(agent._vec_normalize_env, "save", orig_vec_save)

    assert paths["model"].read_bytes() == gen1_zip
    assert paths["vecnormalize"].read_bytes() == gen1_vec
    assert paths["metadata"].read_bytes() == gen1_meta
    assert list(tmp_path.glob("*.tmp*")) == []

    # B. Publication failure on metadata replace rolls back model + vecnormalize to Gen 1.
    real_replace = os.replace

    def fail_metadata_publish(src: str, dst: str) -> None:
        if Path(dst) == paths["metadata"] and ".tmp" in Path(src).name:
            raise OSError("simulated metadata lock")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_metadata_publish)
    with pytest.raises(BundlePublicationRecoveredError):
        agent.save_checkpoint(str(ckpt))
    monkeypatch.setattr(os, "replace", real_replace)

    assert paths["model"].read_bytes() == gen1_zip
    assert paths["vecnormalize"].read_bytes() == gen1_vec
    assert paths["metadata"].read_bytes() == gen1_meta
    assert list(tmp_path.glob("*.tmp*")) == []
    assert list(tmp_path.glob("*.bak*")) == []
    assert verify_bundle(ckpt, require_metadata=True) is not None

    # C. Rollback failure preserves recovery backups and leaves an inconsistent bundle that fails closed.
    agent.model.learn(total_timesteps=256, reset_num_timesteps=False)

    def fail_metadata_and_rollback(src: str, dst: str) -> None:
        if Path(dst) == paths["metadata"] and ".tmp" in Path(src).name:
            raise OSError("simulated metadata lock")
        if ".bak" in Path(src).name:
            raise OSError("simulated rollback failure")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_metadata_and_rollback)
    with pytest.raises(BundlePublicationRollbackError) as exc_info:
        agent.save_checkpoint(str(ckpt))
    monkeypatch.setattr(os, "replace", real_replace)

    assert len(exc_info.value.preserved_backups) >= 1
    assert all(p.is_file() for p in exc_info.value.preserved_backups)
    # The partially updated bundle must fail closed on verification.
    with pytest.raises(CheckpointBundleError, match="digest mismatch"):
        verify_bundle(ckpt, require_metadata=True)


# ---------------------------------------------------------------------------
# 3. Real CPU SB3 normalization, single-pass inference & continuation restore
# ---------------------------------------------------------------------------
def test_real_sb3_single_normalization_eval_freeze_and_continuation_restore(tmp_path: Path):
    """Real SB3 PPO: single obs normalization, pre/post-load equivalence, frozen eval, and training config restore."""
    agent, ckpt = _train_small_ppo(tmp_path, "norm_ppo.zip", use_vec_normalize=True, norm_obs=True, norm_reward=True, gamma=0.97)

    # Spy on policy.obs_to_tensor to confirm single normalization (no double normalization).
    seen: list[np.ndarray] = []
    orig_obs_to_tensor = agent.model.policy.obs_to_tensor

    def spy_obs_to_tensor(obs: Any) -> Any:
        seen.append(np.array(obs, copy=True))
        return orig_obs_to_tensor(obs)

    agent.model.policy.obs_to_tensor = spy_obs_to_tensor  # type: ignore[method-assign]
    eval_env = GreenNetworkEnv(topology_type="fattree_k4", k=4, max_steps_per_episode=32, training_mode=False)
    raw_obs, _ = eval_env.reset(seed=60005, options={"intensity": 1.4})
    expected_norm = agent._vec_normalize_env.normalize_obs(np.asarray(raw_obs, dtype=np.float32))
    agent.predict(raw_obs, deterministic=True)
    agent.model.policy.obs_to_tensor = orig_obs_to_tensor  # type: ignore[method-assign]
    assert np.allclose(seen[-1], expected_norm, atol=1e-6)

    # Pre-save vs post-load equivalence over 15 deterministic steps with frozen eval stats.
    reloaded = GreenRLAgent(
        env=GreenNetworkEnv(topology_type="fattree_k4", k=4, max_steps_per_episode=32),
        algo="PPO",
        model_path=str(ckpt),
        device="cpu",
        use_shield=False,
    )
    assert isinstance(reloaded.env, VecNormalize)
    assert reloaded.env.training is False and reloaded.env.norm_reward is False
    count_before = float(reloaded.env.obs_rms.count)

    obs_seq, _ = eval_env.reset(seed=60005, options={"intensity": 1.4})
    for _ in range(15):
        a_pre = agent.predict(obs_seq, deterministic=True)
        a_post = reloaded.predict(obs_seq, deterministic=True)
        assert a_pre == a_post
        obs_seq, _, _, _, _ = eval_env.step(a_pre)
    assert float(reloaded.env.obs_rms.count) == count_before

    # Continuation restores training=True, norm_obs=True, norm_reward=True and advances running stats.
    obs_cnt_s1 = float(agent._vec_normalize_env.obs_rms.count)
    ret_cnt_s1 = float(agent._vec_normalize_env.ret_rms.count)
    resumed = GreenRLAgent(
        env=GreenNetworkEnv(topology_type="fattree_k4", k=4, max_steps_per_episode=32, training_mode=True),
        algo="PPO",
        device="cpu",
        seed=42,
        gamma=0.97,
        use_shield=False,
    )
    ckpt2 = tmp_path / "norm_ppo_s2.zip"
    resumed.resume_training(str(ckpt), additional_timesteps=256, save_path=str(ckpt2), mode="continue")
    assert resumed._vec_normalize_env is not None
    assert resumed._vec_normalize_env.training is True
    assert resumed._vec_normalize_env.norm_obs is True
    assert resumed._vec_normalize_env.norm_reward is True
    assert float(resumed._vec_normalize_env.obs_rms.count) > obs_cnt_s1
    assert float(resumed._vec_normalize_env.ret_rms.count) > ret_cnt_s1
    assert verify_bundle(ckpt2, require_metadata=True) is not None


# ---------------------------------------------------------------------------
# 4. Producers (FatTreePilotCallback, LiveTrainingManager, promote_bundle, Abilene resume)
# ---------------------------------------------------------------------------
def test_periodic_pilot_callback_and_bundle_promotion_with_vecnormalize(tmp_path: Path):
    """FatTreePilotCallback writes verified bundles and promote_bundle copies complete bundles cleanly."""
    raw_env = GreenNetworkEnv(topology_type="fattree_k4", k=4, max_steps_per_episode=32, training_mode=True)
    vec_env = VecNormalize(DummyVecEnv([lambda: Monitor(raw_env)]), training=True, norm_obs=False, norm_reward=True, clip_reward=float("inf"), gamma=0.99)
    model = PPO("MlpPolicy", vec_env, n_steps=32, batch_size=16, n_epochs=1, gamma=0.99, device="cpu", seed=42, verbose=0)

    ckpt_dir = tmp_path / "pilot_ckpts"
    cb = FatTreePilotCallback(eval_freq=32, checkpoint_dir=str(ckpt_dir), verbose=0)
    model.learn(total_timesteps=32, callback=cb)

    periodic_ckpt = ckpt_dir / "checkpoint_step_32.zip"
    meta = verify_bundle(periodic_ckpt, require_metadata=True)
    assert meta is not None
    assert meta["use_vec_normalize"] is True
    assert Path(vecnormalize_path(str(periodic_ckpt))).is_file()

    # Promote complete bundle to best_model.zip -> carries VecNormalize + metadata with promoted_from.
    best_path = ckpt_dir / "best_model.zip"
    promoted_meta = promote_bundle(periodic_ckpt, best_path)
    assert promoted_meta["use_vec_normalize"] is True
    assert promoted_meta["promoted_from"]["bundle_id"] == meta["bundle"]["bundle_id"]
    assert Path(vecnormalize_path(str(best_path))).is_file()
    assert sha256_file(best_path) == sha256_file(periodic_ckpt)

    # Removing bundle removes every component cleanly.
    remove_bundle(best_path)
    for p in bundle_component_paths(best_path).values():
        assert not p.exists()


def test_live_training_manager_publishes_verified_bundles(tmp_path: Path):
    """Real CPU SB3 PPO via LiveTrainingManager publishes verified bundles loadable with strict_metadata=True."""
    manager = LiveTrainingManager(models_dir=tmp_path)
    res = manager.start_training(algo="PPO", timesteps=PPO_N_STEPS, lr=3e-4, topology_type="fattree_k4")
    assert res["status"] == "ok"
    worker = manager.active_thread
    assert worker is not None
    worker.join(timeout=30.0)
    assert not worker.is_alive()

    for fname in ("ppo_green_agent_fattree_k4.zip", "ppo_green_agent.zip"):
        dst = tmp_path / fname
        meta = verify_bundle(dst, require_metadata=True)
        assert meta is not None
        assert meta["algo"] == "PPO"
        assert meta["topology_type"] == "fattree_k4"
        loaded = GreenRLAgent(env=GreenNetworkEnv(topology_type="fattree_k4"), algo="PPO", device="cpu")
        loaded.load(str(dst), strict_metadata=True)
        assert loaded.is_trained is True


def test_full_abilene_resume_requires_verified_bundle_metadata(tmp_path: Path):
    """Legacy metadata-less checkpoint_step_100.zip fails verify_bundle(require_metadata=True) used by Abilene resume."""
    env = GreenNetworkEnv(topology_type="abilene", green_mode="link_level", traffic_source="synthetic", max_steps_per_episode=16)
    model = PPO("MlpPolicy", env, n_steps=16, batch_size=8, n_epochs=1, gamma=0.99, device="cpu", seed=1, verbose=0)
    legacy_ckpt = tmp_path / "checkpoint_step_100.zip"
    model.save(str(legacy_ckpt))
    with pytest.raises(FileNotFoundError, match="Required checkpoint metadata not found"):
        verify_bundle(legacy_ckpt, require_metadata=True)

    # Saving via save_sb3_bundle produces a verified bundle accepted by strict resume verification.
    meta = build_sb3_checkpoint_metadata(model, algo="PPO", policy_origin="pure_ppo", env=env, topology_type="abilene")
    verified_ckpt = tmp_path / "checkpoint_step_200.zip"
    save_sb3_bundle(model, verified_ckpt, meta)
    loaded_meta = verify_bundle(verified_ckpt, require_metadata=True)
    assert loaded_meta is not None
    assert loaded_meta["topology_type"] == "abilene"
    assert loaded_meta["green_mode"] == "link_level"
