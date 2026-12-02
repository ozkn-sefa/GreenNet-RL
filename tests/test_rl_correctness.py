"""Real lightweight SB3 and counterfactual regression tests for REV-05 RL Agent Correctness.

Covers RL-02, RL-03, RL-04, RL-06, RL-07, and RL-08 using real CPU-only Stable-Baselines3
PPO models, Gymnasium GreenNetworkEnv instances, and isolated pytest ``tmp_path`` directories.
"""

from pathlib import Path
import numpy as np
import pytest
import torch
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.agents.rl_agent import (
    GreenRLAgent,
    checkpoint_metadata_path,
    load_checkpoint_metadata,
    unwrap_base_env,
    vecnormalize_path,
)
from src.env.green_network_env import GreenNetworkEnv
from src.network.traffic import FlowDemand


def _snapshot_policy_params(model) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.policy.state_dict().items()}


# ---------------------------------------------------------------------------
# RL-02: Pure PPO Policy Integrity (no silent post-training BC overwrite)
# ---------------------------------------------------------------------------
def test_k6_ppo_train_preserves_rl_weights_without_post_training_bc(tmp_path: Path):
    """RL-02. Pure PPO training on Fat-Tree k=6 performs parameter updates and saves exact RL weights."""
    env = GreenNetworkEnv(topology_type="fattree_k6", k=6, max_steps_per_episode=32, training_mode=True)
    agent = GreenRLAgent(
        env=env,
        algo="PPO",
        device="cpu",
        seed=42,
        use_shield=False,
        auto_load=False,
    )
    before_params = _snapshot_policy_params(agent.model)

    # Capture weights immediately after PPO.learn() before saving.
    orig_learn = agent.model.learn
    post_learn_params: dict[str, torch.Tensor] = {}

    def spy_learn(*args, **kwargs):
        res = orig_learn(*args, **kwargs)
        post_learn_params.update(_snapshot_policy_params(agent.model))
        return res

    agent.model.learn = spy_learn  # type: ignore[method-assign]

    ckpt_path = str(tmp_path / "pure_ppo_k6.zip")
    meta = agent.train(total_timesteps=256, save_path=ckpt_path)

    # 1. Actual gradient updates occurred during PPO.learn().
    assert any(
        not torch.allclose(before_params[k], post_learn_params[k])
        for k in before_params
        if before_params[k].is_floating_point()
    ), "Expected PPO.learn() to update policy parameters"

    # 2. Final saved policy weights match post-learn weights bit-for-bit (no hidden BC overwrite).
    final_params = _snapshot_policy_params(agent.model)
    for k in post_learn_params:
        assert torch.equal(post_learn_params[k], final_params[k]), f"Weight '{k}' was overwritten after PPO.learn()"

    assert meta["policy_origin"] == "pure_ppo"
    assert agent.policy_origin == "pure_ppo"

    # 3. Reloaded checkpoint matches the evaluated policy exactly.
    eval_env = GreenNetworkEnv(topology_type="fattree_k6", k=6, max_steps_per_episode=16, training_mode=False)
    reloaded = GreenRLAgent(env=eval_env, algo="PPO", model_path=ckpt_path, device="cpu", use_shield=False)
    obs, _ = eval_env.reset(seed=60001)
    assert reloaded.predict(obs, deterministic=True) == agent.predict(obs, deterministic=True)


# ---------------------------------------------------------------------------
# RL-03: VecNormalize save/load, frozen evaluation stats & gamma consistency
# ---------------------------------------------------------------------------
def test_vecnormalize_gamma_consistency_save_load_and_frozen_eval_stats(tmp_path: Path):
    """RL-03. VecNormalize shares model gamma, survives save/load, and never mutates stats during eval."""
    raw_env = GreenNetworkEnv(topology_type="fattree_k4", k=4, max_steps_per_episode=32, training_mode=True)
    agent = GreenRLAgent(
        env=raw_env,
        algo="PPO",
        device="cpu",
        seed=42,
        use_vec_normalize=True,
        norm_obs=True,
        norm_reward=True,
        gamma=0.97,
        use_shield=False,
        auto_load=False,
    )
    assert isinstance(agent.env, VecNormalize)
    assert unwrap_base_env(agent.env) is raw_env
    assert agent.env.gamma == pytest.approx(0.97)
    assert agent.model.gamma == pytest.approx(0.97)

    ckpt_path = str(tmp_path / "ppo_norm_k4.zip")
    meta = agent.train(total_timesteps=256, save_path=ckpt_path)
    assert meta["use_vec_normalize"] is True
    assert meta["norm_obs"] is True
    assert meta["gamma"] == pytest.approx(0.97)
    assert Path(vecnormalize_path(ckpt_path)).is_file()

    # Reload into fresh eval environment: VecNormalize must be frozen (training=False, norm_reward=False).
    eval_raw = GreenNetworkEnv(topology_type="fattree_k4", k=4, max_steps_per_episode=16, training_mode=False)
    eval_agent = GreenRLAgent(
        env=eval_raw,
        algo="PPO",
        model_path=ckpt_path,
        device="cpu",
        use_shield=False,
    )
    assert isinstance(eval_agent.env, VecNormalize)
    assert eval_agent.env.training is False
    assert eval_agent.env.norm_reward is False

    count_before = float(eval_agent.env.obs_rms.count)
    mean_before = eval_agent.env.obs_rms.mean.copy()
    obs, _ = eval_raw.reset(seed=60001)
    for _ in range(5):
        act = eval_agent.predict(obs, deterministic=True)
        obs, _, _, _, _ = eval_raw.step(act)
    assert float(eval_agent.env.obs_rms.count) == count_before
    assert np.array_equal(eval_agent.env.obs_rms.mean, mean_before)

    # Pre-wrapped VecNormalize with mismatched gamma must be rejected explicitly.
    mismatched_vec = VecNormalize(
        DummyVecEnv([lambda: GreenNetworkEnv(topology_type="fattree_k4", k=4)]),
        gamma=0.95,
    )
    with pytest.raises(ValueError, match="gamma"):
        GreenRLAgent(env=mismatched_vec, algo="PPO", gamma=0.98, auto_load=False)

    # Missing required VecNormalize file must fail explicitly instead of silently skipping normalization.
    Path(vecnormalize_path(ckpt_path)).unlink()
    with pytest.raises(ValueError, match="VecNormalize"):
        GreenRLAgent(
            env=GreenNetworkEnv(topology_type="fattree_k4", k=4),
            algo="PPO",
            model_path=ckpt_path,
            device="cpu",
        )


# ---------------------------------------------------------------------------
# RL-04: Explicit Model Loading & No Silent Heuristic Fallback
# ---------------------------------------------------------------------------
def test_model_loading_rejects_missing_corrupt_incompatible_and_prevents_silent_fallback(tmp_path: Path):
    """RL-04. Missing/corrupt/incompatible checkpoints fail explicitly; fallback requires explicit opt-in."""
    env_k4 = GreenNetworkEnv(topology_type="fattree_k4", k=4, max_steps_per_episode=16)

    # 1. Missing explicit checkpoint raises FileNotFoundError.
    with pytest.raises(FileNotFoundError):
        GreenRLAgent(env=env_k4, algo="PPO", model_path=str(tmp_path / "missing.zip"), device="cpu")

    # 2. Corrupted checkpoint raises ValueError.
    corrupt_zip = tmp_path / "corrupt.zip"
    corrupt_zip.write_bytes(b"NOT_A_VALID_ZIP_FILE")
    with pytest.raises(ValueError, match="Failed to load PPO checkpoint"):
        GreenRLAgent(env=env_k4, algo="PPO", model_path=str(corrupt_zip), device="cpu")

    # 3. Untrained agent refuses silent heuristic fallback by default.
    untrained = GreenRLAgent(env=env_k4, algo="PPO", device="cpu", auto_load=False)
    obs, _ = env_k4.reset(seed=1)
    with pytest.raises(RuntimeError, match="Silent heuristic fallback is disabled"):
        untrained.predict(obs)

    # 4. Incompatible topology checkpoint (k4 trained, loaded on k6) raises ValueError.
    ckpt_k4 = str(tmp_path / "ppo_k4_for_mismatch.zip")
    untrained.train(total_timesteps=256, save_path=ckpt_k4)
    env_k6 = GreenNetworkEnv(topology_type="fattree_k6", k=6, max_steps_per_episode=16)
    with pytest.raises(ValueError, match="topology mismatch"):
        GreenRLAgent(env=env_k6, algo="PPO", model_path=ckpt_k4, device="cpu")

    # 5. Explicit opt-in fallback activates HEURISTIC_FALLBACK and reports reason honestly (never labeled PPO).
    fb_agent = GreenRLAgent(
        env=env_k6,
        algo="PPO",
        model_path=ckpt_k4,
        device="cpu",
        allow_heuristic_fallback=True,
    )
    info = fb_agent.get_policy_info()
    assert info["active_policy_type"] == "HEURISTIC_FALLBACK"
    assert info["fallback_active"] is True
    assert info["fallback_reason"] is not None
    obs_k6, _ = env_k6.reset(seed=1)
    act = fb_agent.predict(obs_k6)
    assert 0 <= act < env_k6.action_space.n


# ---------------------------------------------------------------------------
# RL-06: Reproducible Seed & RNG Isolation
# ---------------------------------------------------------------------------
def test_seed_reproducibility_rng_isolation_and_validation_non_mutation():
    """RL-06. Same seed reproduces weights/trajectories without env/validation mutating global np.random."""
    env_a = GreenNetworkEnv(topology_type="fattree_k4", k=4, max_steps_per_episode=16, training_mode=True)
    env_b = GreenNetworkEnv(topology_type="fattree_k4", k=4, max_steps_per_episode=16, training_mode=True)
    agent_a = GreenRLAgent(env=env_a, algo="PPO", device="cpu", seed=123, auto_load=False)
    agent_b = GreenRLAgent(env=env_b, algo="PPO", device="cpu", seed=123, auto_load=False)

    # Identical seeds produce identical initial policy parameters.
    pa = _snapshot_policy_params(agent_a.model)
    pb = _snapshot_policy_params(agent_b.model)
    for k in pa:
        assert torch.equal(pa[k], pb[k])

    # Snapshot global np.random state after SB3's own PPO(..., seed=123) init
    # to verify environment resets, steps, and validation rollouts do not mutate global RNG.
    global_before = np.random.get_state()[1].copy()

    # Running an independent validation environment must not affect env_a's next reset trajectory.
    obs_a1, _ = env_a.reset(seed=77)
    obs_b1, _ = env_b.reset(seed=77)
    assert np.array_equal(obs_a1, obs_b1)

    val_env = GreenNetworkEnv(topology_type="fattree_k4", k=4, max_steps_per_episode=8, training_mode=False)
    val_env.reset(seed=60001)
    for _ in range(4):
        val_env.step(7)

    _, _, _, _, info_a = env_a.step(7)
    _, _, _, _, info_b = env_b.step(7)
    assert info_a["total_demand_mbps"] == info_b["total_demand_mbps"]

    global_after = np.random.get_state()[1]
    assert np.array_equal(global_before, global_after)


# ---------------------------------------------------------------------------
# RL-07: Checkpoint Resume Integrity & Timestep Continuation
# ---------------------------------------------------------------------------
def test_checkpoint_resume_validation_and_timestep_continuation(tmp_path: Path):
    """RL-07. Incompatible resumes are rejected; compatible continuation preserves num_timesteps progression."""
    env1 = GreenNetworkEnv(topology_type="fattree_k4", k=4, max_steps_per_episode=32, training_mode=True)
    agent1 = GreenRLAgent(env=env1, algo="PPO", device="cpu", seed=42, gamma=0.98, auto_load=False)
    ckpt1 = str(tmp_path / "ppo_stage1.zip")
    meta1 = agent1.train(total_timesteps=256, save_path=ckpt1)
    assert meta1["num_timesteps"] >= 256

    # Incompatible gamma resume must be rejected before training starts.
    env_bad_gamma = GreenNetworkEnv(topology_type="fattree_k4", k=4, max_steps_per_episode=32, training_mode=True)
    agent_bad_gamma = GreenRLAgent(env=env_bad_gamma, algo="PPO", device="cpu", seed=42, gamma=0.95, auto_load=False)
    with pytest.raises(ValueError, match="gamma mismatch"):
        agent_bad_gamma.resume_training(ckpt1, additional_timesteps=256, save_path=str(tmp_path / "fail1.zip"), mode="continue")

    # Incompatible reward_cfg resume must be rejected.
    env_bad_rcfg = GreenNetworkEnv(
        topology_type="fattree_k4", k=4, max_steps_per_episode=32, training_mode=True, reward_cfg={"energy": 0.5}
    )
    agent_bad_rcfg = GreenRLAgent(env=env_bad_rcfg, algo="PPO", device="cpu", seed=42, gamma=0.98, auto_load=False)
    with pytest.raises(ValueError, match="reward_cfg mismatch"):
        agent_bad_rcfg.resume_training(ckpt1, additional_timesteps=256, save_path=str(tmp_path / "fail2.zip"), mode="continue")

    # Compatible continuation preserves timestep counter (reset_num_timesteps=False).
    env2 = GreenNetworkEnv(topology_type="fattree_k4", k=4, max_steps_per_episode=32, training_mode=True)
    agent2 = GreenRLAgent(env=env2, algo="PPO", device="cpu", seed=42, gamma=0.98, auto_load=False)
    ckpt2 = str(tmp_path / "ppo_stage2.zip")
    meta2 = agent2.resume_training(ckpt1, additional_timesteps=256, save_path=ckpt2, mode="continue")
    assert meta2["num_timesteps"] >= meta1["num_timesteps"] + 256
    assert load_checkpoint_metadata(ckpt2)["num_timesteps"] == meta2["num_timesteps"]

    # Missing metadata on strict continue must fail explicitly (never fabricate metadata).
    Path(checkpoint_metadata_path(ckpt2)).unlink()
    with pytest.raises(FileNotFoundError, match="Required checkpoint metadata not found"):
        agent2.resume_training(ckpt2, additional_timesteps=256, save_path=str(tmp_path / "fail3.zip"), mode="continue")


# ---------------------------------------------------------------------------
# RL-08: Reward Function Counterfactuals, Zero Traffic & Invalid Config
# ---------------------------------------------------------------------------
def test_reward_function_counterfactuals_zero_traffic_and_invalid_config():
    """RL-08. Reward responds coherently to energy, loss, delay, wake-up, zero traffic, and rejects bad config."""
    # 1. Invalid reward configuration rejected explicitly.
    for bad_kwargs in (
        {"reward_scale": 0.0},
        {"reward_scale": -1.0},
        {"reward_scale": float("nan")},
        {"energy_weight": -0.5},
        {"loss_weight": float("inf")},
        {"reward_cfg": {"unknown_term": 1.0}},
        {"reward_cfg": {"delay": -1.0}},
    ):
        with pytest.raises(ValueError):
            GreenNetworkEnv(topology_type="fattree_k4", **bad_kwargs)  # type: ignore[arg-type]

    # 2. Comparable QoS with lower energy -> higher reward (Action 0 vs Action 7 on light load).
    light_flows = [FlowDemand("light_1", "h_0_0_0", "h_1_0_0", 40.0, 1)]
    env_green = GreenNetworkEnv(topology_type="fattree_k4", max_steps_per_episode=5)
    env_full = GreenNetworkEnv(topology_type="fattree_k4", max_steps_per_episode=5)
    env_green.reset(seed=1)
    env_full.reset(seed=1)
    _, r_green, _, _, info_g = env_green.step(0, external_demands=light_flows)
    _, r_full, _, _, info_f = env_full.step(7, external_demands=light_flows)
    assert info_g["packet_loss_rate"] == 0.0 and info_f["packet_loss_rate"] == 0.0
    assert info_g["total_power_w"] < info_f["total_power_w"]
    assert r_green > r_full

    # 3. Increased packet loss with unchanged energy (Action 7: normal load vs overloaded flow) -> lower reward.
    env_ok = GreenNetworkEnv(topology_type="fattree_k4", max_steps_per_episode=5)
    env_loss = GreenNetworkEnv(topology_type="fattree_k4", max_steps_per_episode=5)
    env_ok.reset(seed=1)
    env_loss.reset(seed=1)
    _, r_ok, _, _, info_ok = env_ok.step(7, external_demands=[FlowDemand("ok", "h_0_0_0", "h_3_1_1", 200.0, 1)])
    _, r_loss, _, _, info_loss = env_loss.step(7, external_demands=[FlowDemand("ov", "h_0_0_0", "h_3_1_1", 1500.0, 1)])
    assert info_loss["packet_loss_rate"] > info_ok["packet_loss_rate"]
    assert info_loss["reward_components"]["loss_penalty"] > info_ok["reward_components"]["loss_penalty"]
    assert r_loss < r_ok

    # 4. Wake-up transition vs steady operation incurs wakeup_penalty > 0 and lowers reward.
    env_w = GreenNetworkEnv(topology_type="fattree_k4", max_steps_per_episode=5)
    env_s = GreenNetworkEnv(topology_type="fattree_k4", max_steps_per_episode=5)
    env_w.reset(seed=1)
    env_s.reset(seed=1)
    env_w.step(0, external_demands=light_flows)
    env_s.step(7, external_demands=light_flows)
    _, r_w, _, _, info_w = env_w.step(7, external_demands=light_flows)
    _, r_s, _, _, info_s = env_s.step(7, external_demands=light_flows)
    assert info_w["reward_components"]["wakeup_penalty"] > 0.0
    assert info_s["reward_components"]["wakeup_penalty"] == 0.0
    assert r_w < r_s

    # 5. Zero traffic produces finite reward and finite components.
    env_z = GreenNetworkEnv(topology_type="fattree_k4", max_steps_per_episode=5)
    env_z.reset(seed=1)
    _, r_z, _, _, info_z = env_z.step(7, external_demands=[])
    assert np.isfinite(r_z)
    assert all(np.isfinite(v) for v in info_z["reward_components"].values())
