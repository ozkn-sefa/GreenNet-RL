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


# ---------------------------------------------------------------------------
# REV-05 024-B: green_mode mismatch, provenance, unloaded arena, API/CLI & safe selection
# ---------------------------------------------------------------------------
def test_equal_shape_green_mode_mismatch_rejected(tmp_path: Path):
    """024-B (C5). Abilene switch_sleep and link_level share (34,)/Discrete(8) spaces yet reject cross-loading."""
    env_sw = GreenNetworkEnv(
        topology_type="abilene",
        green_mode="switch_sleep",
        traffic_source="synthetic",
        max_steps_per_episode=16,
        training_mode=True,
    )
    env_ll = GreenNetworkEnv(
        topology_type="abilene",
        green_mode="link_level",
        traffic_source="synthetic",
        max_steps_per_episode=16,
        training_mode=False,
    )
    assert env_sw.observation_space == env_ll.observation_space
    assert env_sw.action_space == env_ll.action_space

    ckpt_sw = str(tmp_path / "abilene_switch_sleep.zip")
    GreenRLAgent(env=env_sw, algo="PPO", device="cpu", seed=42).train(total_timesteps=256, save_path=ckpt_sw)

    with pytest.raises(ValueError, match="green_mode mismatch"):
        GreenRLAgent(env=env_ll, algo="PPO", model_path=ckpt_sw, device="cpu")


def test_hybrid_bc_and_legacy_provenance_preserved_across_save_load_and_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """024-B (C6). Experimental BC/PPO and unknown legacy policies never silently become pure_ppo/PPO."""
    env_k6 = GreenNetworkEnv(topology_type="fattree_k6", k=6, max_steps_per_episode=16, training_mode=True)
    hybrid = GreenRLAgent(env=env_k6, algo="PPO", device="cpu", seed=42)
    # Stub heavy 250-epoch BC loop with a single deterministic weight perturbation to test provenance lifecycle fast.
    monkeypatch.setattr(hybrid, "_consolidate_k6_policy", lambda: None)

    hyb_ckpt = str(tmp_path / "k6_hybrid.zip")
    hybrid.consolidate_k6_policy_experimental(save_path=hyb_ckpt)
    assert hybrid.policy_origin == "experimental_bc_ppo_hybrid"
    assert hybrid.active_policy_type == "EXPERIMENTAL_BC_PPO"

    reloaded_hyb = GreenRLAgent(
        env=GreenNetworkEnv(topology_type="fattree_k6", k=6, max_steps_per_episode=16, training_mode=True),
        algo="PPO",
        model_path=hyb_ckpt,
        device="cpu",
    )
    assert reloaded_hyb.policy_origin == "experimental_bc_ppo_hybrid"
    assert reloaded_hyb.active_policy_type == "EXPERIMENTAL_BC_PPO"
    assert reloaded_hyb.get_policy_info()["rl_policy_loaded"] is True

    # Further RL training on a hybrid policy must preserve its hybrid provenance.
    hyb_ckpt2 = str(tmp_path / "k6_hybrid_continued.zip")
    meta_cont = reloaded_hyb.train(total_timesteps=256, save_path=hyb_ckpt2, reset_num_timesteps=False)
    assert meta_cont["policy_origin"] == "experimental_bc_ppo_hybrid"
    assert reloaded_hyb.policy_origin == "experimental_bc_ppo_hybrid"
    assert reloaded_hyb.active_policy_type == "EXPERIMENTAL_BC_PPO"

    # Legacy metadata-less archive must keep unknown_legacy provenance across load and further training.
    legacy_zip = str(tmp_path / "legacy_untagged.zip")
    env_k4 = GreenNetworkEnv(topology_type="fattree_k4", k=4, max_steps_per_episode=16, training_mode=True)
    raw_agent = GreenRLAgent(env=env_k4, algo="PPO", device="cpu", seed=7)
    raw_agent.model.save(legacy_zip)

    loaded_legacy = GreenRLAgent(
        env=GreenNetworkEnv(topology_type="fattree_k4", k=4, max_steps_per_episode=16, training_mode=True),
        algo="PPO",
        model_path=legacy_zip,
        device="cpu",
    )
    assert loaded_legacy.policy_origin == "unknown_legacy"
    assert loaded_legacy.active_policy_type == "LEGACY_PPO"

    leg_ckpt2 = str(tmp_path / "legacy_retrained.zip")
    meta_leg = loaded_legacy.train(total_timesteps=256, save_path=leg_ckpt2)
    assert meta_leg["policy_origin"] == "unknown_legacy"
    assert loaded_legacy.active_policy_type == "LEGACY_PPO"


def test_unloaded_arena_suppresses_fake_rl_and_apply_propagates_dqn_and_topology(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """024-B (C1/C7). Unloaded arena/server report UNLOADED with null savings; apply propagates real DQN."""
    from src.agents.live_trainer import DQN_LEARNING_STARTS, DQN_TRAIN_FREQ, LiveHeadToHeadArena, LiveTrainingManager
    from src.web import server

    # 1. Unloaded arena: no implicit act_rl=4 step, all RL and comparison metrics are None.
    arena = LiveHeadToHeadArena(topology_type="fattree_k4", models_dir=tmp_path)
    step0 = arena.step()
    assert step0["rl_policy_loaded"] is False
    assert step0["active_policy_type"] == "UNLOADED"
    assert arena.env_rl.current_step == 0
    assert step0["ospf"]["power_w"] > 0.0
    assert all(v is None for v in step0["rl"].values())
    assert all(v is None for v in step0["comparison"].values())

    # 2. Unloaded SimulationEngine (default allow_heuristic_fallback=False) vs explicit opt-in fallback.
    sim = server.SimulationEngine(models_dir=tmp_path, allow_heuristic_fallback=False)
    sim.set_topology("fattree_k4")
    tel_unloaded = sim.trigger_step()
    assert tel_unloaded["rl_policy_loaded"] is False
    assert tel_unloaded["active_policy_type"] == "UNLOADED"
    assert tel_unloaded["net_sleep_savings_percent"] is None
    assert tel_unloaded["reward"] is None
    with pytest.raises(FileNotFoundError):
        sim.reload_agent()

    sim_opt_in = server.SimulationEngine(models_dir=tmp_path, allow_heuristic_fallback=True)
    tel_fb = sim_opt_in.trigger_step()
    assert tel_fb["rl_policy_loaded"] is False
    assert tel_fb["active_policy_type"] == "HEURISTIC_FALLBACK"
    assert tel_fb["fallback_active"] is True

    # 3. Train real CPU SB3 DQN via LiveTrainingManager and invoke /api/train/apply.
    mgr = LiveTrainingManager(models_dir=tmp_path)
    min_dqn = DQN_LEARNING_STARTS + DQN_TRAIN_FREQ
    assert mgr.start_training(algo="DQN", timesteps=min_dqn, lr=3e-4, topology_type="fattree_k4")["status"] == "ok"
    worker = mgr.active_thread
    if worker is not None:
        worker.join(timeout=30.0)
        assert not worker.is_alive()

    monkeypatch.setattr(server, "sim_engine", sim)
    monkeypatch.setattr(server, "training_manager", mgr)
    monkeypatch.setattr(server, "arena", arena)

    apply_res = server.apply_trained_model()
    assert apply_res["status"] == "ok"
    assert apply_res["algo"] == "DQN"
    assert apply_res["active_policy_type"] == "DQN"
    assert sim.rl_agent is not None and sim.rl_agent.active_policy_type == "DQN"

    tel_loaded = sim.trigger_step()
    assert tel_loaded["rl_policy_loaded"] is True
    assert tel_loaded["active_policy_type"] == "DQN"
    assert tel_loaded["reward"] is not None

    step_loaded = arena.step()
    assert step_loaded["rl_policy_loaded"] is True
    assert step_loaded["active_policy_type"] == "DQN"
    assert step_loaded["rl"]["power_w"] is not None
    assert step_loaded["comparison"]["watts_saved"] is not None

    # 4. Switching topology to nsfnet (no checkpoint) clears agent cleanly to UNLOADED.
    sim.set_topology("nsfnet")
    assert sim.rl_agent is None
    assert sim.trigger_step()["active_policy_type"] == "UNLOADED"


def test_cli_consumers_require_explicit_valid_checkpoint_and_load_cleanly(tmp_path: Path):
    """024-B (C1). benchmark.py, benchmark_k6.py, and generate_report.py fail without checkpoint and load valid bundles."""
    from scripts.benchmark import load_benchmark_rl_agent
    from scripts.benchmark_k6 import load_k6_benchmark_agents
    from scripts.generate_report import run_evaluation_suite

    env_k4 = GreenNetworkEnv(topology_type="fattree_k4", k=4, max_steps_per_episode=12)
    env_k6_a = GreenNetworkEnv(topology_type="fattree_k6", k=6, max_steps_per_episode=12)
    env_k6_b = GreenNetworkEnv(topology_type="fattree_k6", k=6, max_steps_per_episode=12)

    with pytest.raises(FileNotFoundError):
        load_benchmark_rl_agent(env_k4, models_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        load_k6_benchmark_agents(env_k6_a, env_k6_b, models_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        run_evaluation_suite(num_steps=8, seed=60001, models_dir=tmp_path)

    GreenRLAgent(
        env=GreenNetworkEnv(topology_type="fattree_k4", k=4, max_steps_per_episode=16, training_mode=True),
        algo="PPO",
        device="cpu",
        seed=1,
    ).train(total_timesteps=256, save_path=str(tmp_path / "ppo_green_agent_fattree_k4.zip"))
    GreenRLAgent(
        env=GreenNetworkEnv(topology_type="fattree_k6", k=6, max_steps_per_episode=16, training_mode=True),
        algo="PPO",
        device="cpu",
        seed=1,
    ).train(total_timesteps=256, save_path=str(tmp_path / "ppo_green_agent_fattree_k6.zip"))

    ag_bench = load_benchmark_rl_agent(env_k4, models_dir=tmp_path)
    assert ag_bench.is_trained and ag_bench.active_policy_type == "PPO"

    ag_raw, ag_sh = load_k6_benchmark_agents(env_k6_a, env_k6_b, models_dir=tmp_path)
    assert ag_raw.is_trained and ag_sh.is_trained

    suite = run_evaluation_suite(num_steps=8, seed=60001, models_dir=tmp_path)
    assert suite["Green RL Agent (Ours)"]["active_policy_type"] == "PPO"
    assert suite["Green RL Agent (Ours)"]["policy_origin"] == "pure_ppo"


def test_safe_checkpoint_selection_blocks_unsafe_final_and_preserves_existing_deployment(tmp_path: Path):
    """024-B (Safe Selection). Unsafe runs never overwrite best_model.zip or pre-existing deployment bundles."""
    from src.agents.checkpoint_bundle import sha256_file, verify_bundle
    from scripts.train_full_abilene import select_and_promote_safe_checkpoint

    out_dir = tmp_path / "abilene_run"
    deploy_dir = tmp_path / "deploy"
    out_dir.mkdir()
    deploy_dir.mkdir()

    env_ab = GreenNetworkEnv(
        topology_type="abilene",
        green_mode="link_level",
        traffic_source="synthetic",
        max_steps_per_episode=16,
        training_mode=True,
    )
    # 1. Pre-existing valid deployment bundle on disk.
    prev_deploy = deploy_dir / "ppo_green_agent_abilene.zip"
    GreenRLAgent(env=env_ab, algo="PPO", device="cpu", seed=10).train(total_timesteps=256, save_path=str(prev_deploy))
    prev_meta = verify_bundle(prev_deploy, require_metadata=True)
    assert prev_meta is not None
    prev_sha = sha256_file(prev_deploy)

    # 2. Candidate checkpoints from a new run where NONE meets QoS safety.
    cand_ckpt = out_dir / "checkpoint_step_256.zip"
    final_ckpt = out_dir / "final_model.zip"
    GreenRLAgent(env=env_ab, algo="PPO", device="cpu", seed=99).train(total_timesteps=256, save_path=str(cand_ckpt))
    GreenRLAgent(env=env_ab, algo="PPO", device="cpu", seed=100).train(total_timesteps=256, save_path=str(final_ckpt))

    unsafe_records = [
        {"timestep": 256, "checkpoint_path": str(cand_ckpt), "is_qos_safe": False, "ppo": {"energy_savings_percent": 25.0}}
    ]
    res_unsafe = select_and_promote_safe_checkpoint(unsafe_records, str(out_dir), str(prev_deploy))
    assert res_unsafe["selection_status"] == "NO_QOS_SAFE_CHECKPOINT"
    assert res_unsafe["best_model_path"] is None
    assert res_unsafe["deployment_updated"] is False
    assert not (out_dir / "best_model.zip").exists()
    # Pre-existing deployment bundle must remain completely intact!
    assert sha256_file(prev_deploy) == prev_sha
    assert verify_bundle(prev_deploy, require_metadata=True)["bundle"]["bundle_id"] == prev_meta["bundle"]["bundle_id"]

    # 3. Eligible QoS-safe candidate IS promoted cleanly via promote_bundle.
    safe_records = [
        {
            "timestep": 256,
            "checkpoint_path": str(cand_ckpt),
            "is_qos_safe": True,
            "ppo": {"energy_savings_percent": 14.5, "sla_violation_percent": 0.0, "mean_packet_loss_rate": 0.0},
        }
    ]
    res_safe = select_and_promote_safe_checkpoint(safe_records, str(out_dir), str(prev_deploy))
    assert res_safe["selection_status"] == "SAFE_CANDIDATE_PROMOTED"
    assert res_safe["deployment_updated"] is True
    assert (out_dir / "best_model.zip").is_file()
    assert sha256_file(out_dir / "best_model.zip") == sha256_file(cand_ckpt)
    assert sha256_file(prev_deploy) == sha256_file(cand_ckpt)
    assert verify_bundle(prev_deploy, require_metadata=True) is not None


# ---------------------------------------------------------------------------
# REV-05 024-C: C8 Resume/Warm-Start/DQN Replay, RNG Progression & C9 Reward Gating
# ---------------------------------------------------------------------------
def test_ppo_continue_preserves_optimizer_and_warm_start_resets_optimizer_lr_and_keeps_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """024-C (C8). PPO continue preserves optimizer/timesteps/norm; warm_start transfers weights into fresh optimizer & LR."""
    env1 = GreenNetworkEnv(topology_type="fattree_k4", k=4, max_steps_per_episode=32, training_mode=True)
    ag1 = GreenRLAgent(
        env=env1,
        algo="PPO",
        device="cpu",
        seed=42,
        learning_rate=3e-4,
        gamma=0.98,
        use_vec_normalize=True,
        norm_obs=True,
        norm_reward=True,
        use_shield=False,
    )
    ckpt1 = str(tmp_path / "ppo_s1.zip")
    meta1 = ag1.train(total_timesteps=256, save_path=ckpt1)
    s1_params = _snapshot_policy_params(ag1.model)
    s1_opt_steps = [int(st["step"]) for st in ag1.model.policy.optimizer.state.values() if "step" in st]
    assert s1_opt_steps and s1_opt_steps[0] > 0
    s1_obs_cnt = float(ag1._vec_normalize_env.obs_rms.count)
    s1_ret_cnt = float(ag1._vec_normalize_env.ret_rms.count)

    # 1. Continue mode: optimizer step count, timesteps, and VecNormalize stats all advance; weights update.
    ag_cont = GreenRLAgent(
        env=GreenNetworkEnv(topology_type="fattree_k4", k=4, max_steps_per_episode=32, training_mode=True),
        algo="PPO",
        device="cpu",
        seed=99,
        gamma=0.98,
        use_shield=False,
    )
    ckpt_cont = str(tmp_path / "ppo_cont.zip")
    meta_cont = ag_cont.resume_training(ckpt1, additional_timesteps=256, save_path=ckpt_cont, mode="continue")
    cont_opt_steps = [int(st["step"]) for st in ag_cont.model.policy.optimizer.state.values() if "step" in st]
    assert cont_opt_steps[0] > s1_opt_steps[0]
    assert meta_cont["num_timesteps"] >= meta1["num_timesteps"] + 256
    assert float(ag_cont._vec_normalize_env.obs_rms.count) > s1_obs_cnt
    assert float(ag_cont._vec_normalize_env.ret_rms.count) > s1_ret_cnt
    cont_params = _snapshot_policy_params(ag_cont.model)
    assert any(not torch.allclose(s1_params[k], cont_params[k]) for k in s1_params if s1_params[k].is_floating_point())

    # 2. Warm-start mode: transfers exact initial weights into a fresh optimizer with requested LR=1e-4 & reset timesteps.
    ag_ws = GreenRLAgent(
        env=GreenNetworkEnv(topology_type="fattree_k4", k=4, max_steps_per_episode=32, training_mode=True),
        algo="PPO",
        device="cpu",
        seed=7,
        learning_rate=1e-4,
        gamma=0.98,
        use_shield=False,
    )
    pre_learn_snapshot: dict[str, object] = {}
    orig_train = ag_ws.train

    def spy_train(*args, **kwargs):
        pre_learn_snapshot["params"] = _snapshot_policy_params(ag_ws.model)
        pre_learn_snapshot["opt_state_len"] = len(ag_ws.model.policy.optimizer.state)
        pre_learn_snapshot["lr"] = float(ag_ws.model.learning_rate)
        pre_learn_snapshot["num_timesteps"] = int(ag_ws.model.num_timesteps)
        pre_learn_snapshot["obs_cnt"] = float(ag_ws._vec_normalize_env.obs_rms.count)
        return orig_train(*args, **kwargs)

    monkeypatch.setattr(ag_ws, "train", spy_train)
    ckpt_ws = str(tmp_path / "ppo_ws.zip")
    meta_ws = ag_ws.resume_training(ckpt1, additional_timesteps=256, save_path=ckpt_ws, mode="warm_start")

    ws_init_params = pre_learn_snapshot["params"]
    for k in s1_params:
        assert torch.equal(s1_params[k], ws_init_params[k])  # type: ignore[index]
    assert pre_learn_snapshot["opt_state_len"] == 0
    assert pre_learn_snapshot["lr"] == pytest.approx(1e-4)
    assert pre_learn_snapshot["num_timesteps"] == 0
    assert pre_learn_snapshot["obs_cnt"] == pytest.approx(s1_obs_cnt)
    assert meta_ws["num_timesteps"] == 256
    ws_final_params = _snapshot_policy_params(ag_ws.model)
    assert any(not torch.allclose(s1_params[k], ws_final_params[k]) for k in s1_params if s1_params[k].is_floating_point())


def test_dqn_continue_requires_verified_replay_buffer_and_warm_start_uses_fresh_buffer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """024-C (C8). DQN continue requires verified replay buffer; warm_start starts with fresh empty buffer & requested LR."""
    from src.agents.checkpoint_bundle import CheckpointBundleError, replay_buffer_path

    # 1. DQN bundle without replay buffer is rejected for mode='continue'.
    ag_no_rb = GreenRLAgent(
        env=GreenNetworkEnv(topology_type="fattree_k4", k=4, max_steps_per_episode=32, training_mode=True),
        algo="DQN",
        device="cpu",
        seed=42,
    )
    ckpt_no_rb = str(tmp_path / "dqn_no_rb.zip")
    ag_no_rb.train(total_timesteps=520, save_path=ckpt_no_rb, save_replay_buffer=False)

    ag_fail = GreenRLAgent(
        env=GreenNetworkEnv(topology_type="fattree_k4", k=4, max_steps_per_episode=32, training_mode=True),
        algo="DQN",
        device="cpu",
        seed=42,
    )
    with pytest.raises(ValueError, match="requires a verified replay buffer"):
        ag_fail.resume_training(ckpt_no_rb, additional_timesteps=20, save_path=str(tmp_path / "x.zip"), mode="continue")

    # 2. DQN bundle WITH replay buffer: corrupted buffer rejected before training; valid buffer restored & continued.
    ckpt_rb = str(tmp_path / "dqn_with_rb.zip")
    meta_rb = ag_no_rb.train(total_timesteps=520, save_path=ckpt_rb, save_replay_buffer=True)
    expected_rb_size = int(ag_no_rb.model.replay_buffer.size())
    assert expected_rb_size >= 520
    assert meta_rb["has_replay_buffer"] is True
    rb_file = Path(replay_buffer_path(ckpt_rb))
    assert rb_file.is_file()

    orig_rb_bytes = rb_file.read_bytes()
    rb_file.write_bytes(orig_rb_bytes[:-1] + bytes([orig_rb_bytes[-1] ^ 0xFF]))
    with pytest.raises(CheckpointBundleError, match="digest mismatch"):
        ag_fail.resume_training(ckpt_rb, additional_timesteps=20, save_path=str(tmp_path / "y.zip"), mode="continue")
    rb_file.write_bytes(orig_rb_bytes)

    ag_cont = GreenRLAgent(
        env=GreenNetworkEnv(topology_type="fattree_k4", k=4, max_steps_per_episode=32, training_mode=True),
        algo="DQN",
        device="cpu",
        seed=42,
    )
    seen_rb_size: list[int] = []
    orig_train = ag_cont.train

    def spy_cont_train(*args, **kwargs):
        seen_rb_size.append(int(ag_cont.model.replay_buffer.size()))
        return orig_train(*args, **kwargs)

    monkeypatch.setattr(ag_cont, "train", spy_cont_train)
    ckpt_cont = str(tmp_path / "dqn_cont.zip")
    meta_cont = ag_cont.resume_training(
        ckpt_rb, additional_timesteps=24, save_path=ckpt_cont, mode="continue", save_replay_buffer=True
    )
    assert seen_rb_size == [expected_rb_size]
    assert meta_cont["num_timesteps"] >= meta_rb["num_timesteps"] + 24

    # 3. DQN warm_start uses a fresh empty replay buffer, fresh optimizer, and requested LR.
    ag_ws = GreenRLAgent(
        env=GreenNetworkEnv(topology_type="fattree_k4", k=4, max_steps_per_episode=32, training_mode=True),
        algo="DQN",
        device="cpu",
        seed=11,
        learning_rate=1e-4,
    )
    ws_obs: dict[str, object] = {}
    orig_ws_train = ag_ws.train

    def spy_ws_train(*args, **kwargs):
        ws_obs["rb_size"] = int(ag_ws.model.replay_buffer.size())
        ws_obs["opt_len"] = len(ag_ws.model.policy.optimizer.state)
        ws_obs["lr"] = float(ag_ws.model.learning_rate)
        return orig_ws_train(*args, **kwargs)

    monkeypatch.setattr(ag_ws, "train", spy_ws_train)
    meta_ws = ag_ws.resume_training(ckpt_rb, additional_timesteps=32, save_path=str(tmp_path / "dqn_ws.zip"), mode="warm_start")
    assert ws_obs == {"rb_size": 0, "opt_len": 0, "lr": pytest.approx(1e-4)}
    assert meta_ws["num_timesteps"] == 32


def test_eval_implicit_resets_progress_explicit_seeds_reproduce_and_callback_preserves_rng(tmp_path: Path):
    """024-C (C8). Consecutive unseeded eval resets do not repeat seed=42; callbacks never mutate global RNG."""
    import random
    from scripts.train_pilot_fattree_k4 import FatTreePilotCallback

    # 1. Consecutive implicit resets on an unseeded eval env must progress (not repeat seed=42).
    env_unseeded = GreenNetworkEnv(topology_type="fattree_k4", k=4, max_steps_per_episode=8, training_mode=False)
    env_unseeded.reset()
    _, _, _, _, i1 = env_unseeded.step(7)
    env_unseeded.reset()
    _, _, _, _, i2 = env_unseeded.step(7)
    env_unseeded.reset()
    _, _, _, _, i3 = env_unseeded.step(7)
    demands = {i1["total_demand_mbps"], i2["total_demand_mbps"], i3["total_demand_mbps"]}
    assert len(demands) >= 2, "Unseeded consecutive eval resets repeated the exact same seed"

    # 2. Explicit seed reproduces exact episode 1 and subsequent unseeded episode 2 across two envs.
    e_a = GreenNetworkEnv(topology_type="fattree_k4", k=4, max_steps_per_episode=8, training_mode=False)
    e_b = GreenNetworkEnv(topology_type="fattree_k4", k=4, max_steps_per_episode=8, training_mode=False)
    e_a.reset(seed=60010)
    e_b.reset(seed=60010)
    assert e_a.step(7)[4]["total_demand_mbps"] == e_b.step(7)[4]["total_demand_mbps"]
    e_a.reset()
    e_b.reset()
    assert e_a.step(7)[4]["total_demand_mbps"] == e_b.step(7)[4]["total_demand_mbps"]

    # 3. FatTreePilotCallback validation step does not mutate global Python, NumPy, or Torch RNG.
    ag = GreenRLAgent(
        env=GreenNetworkEnv(topology_type="fattree_k4", k=4, max_steps_per_episode=16, training_mode=True),
        algo="PPO",
        device="cpu",
        seed=42,
    )
    cb = FatTreePilotCallback(eval_freq=10, checkpoint_dir=str(tmp_path / "cb"), verbose=0)
    cb.init_callback(ag.model)
    py_before = random.getstate()
    np_before = np.random.get_state()[1].copy()
    th_before = torch.get_rng_state().clone()
    cb._run_evaluation_and_checkpoint(10)
    assert py_before == random.getstate()
    assert np.array_equal(np_before, np.random.get_state()[1])
    assert torch.equal(th_before, torch.get_rng_state())


def test_k4_intra_edge_congestion_does_not_suppress_excess_core_waste_penalty():
    """024-C (C9). Unrelated intra-edge congestion (100 vs 920 Mbps) keeps excess-core waste_penalty and lowers reward."""
    # 1. Intra-edge counterfactual (h_0_0_0 -> h_0_0_1 never traverses core switches) under Action 7 (4 active cores).
    e_100 = GreenNetworkEnv(topology_type="fattree_k4", max_steps_per_episode=10)
    e_920 = GreenNetworkEnv(topology_type="fattree_k4", max_steps_per_episode=10)
    e_100.reset(seed=1)
    e_920.reset(seed=1)
    _, r_100, _, _, i_100 = e_100.step(7, external_demands=[FlowDemand("f1", "h_0_0_0", "h_0_0_1", 100.0, 1)])
    _, r_920, _, _, i_920 = e_920.step(7, external_demands=[FlowDemand("f1", "h_0_0_0", "h_0_0_1", 920.0, 1)])

    assert i_100["packet_loss_rate"] == 0.0 and i_920["packet_loss_rate"] == 0.0
    assert i_920["max_utilization"] >= 0.90
    assert i_100["reward_components"]["waste_penalty"] == pytest.approx(10.5)
    assert i_920["reward_components"]["waste_penalty"] == pytest.approx(10.5)
    assert i_920["avg_delay_ms"] > i_100["avg_delay_ms"]
    assert i_920["reward_components"]["delay_penalty"] > i_100["reward_components"]["delay_penalty"]
    assert r_920 < r_100

    # 2. Genuine inter-pod backbone load (>= 0.70 on core links) legitimately suppresses waste_penalty.
    inter_pod_heavy = [
        FlowDemand("ip_0", "h_0_0_0", "h_1_0_0", 750.0, 1),
        FlowDemand("ip_1", "h_0_0_1", "h_2_0_0", 750.0, 1),
        FlowDemand("ip_2", "h_0_1_0", "h_3_0_0", 750.0, 1),
    ]
    e_bb = GreenNetworkEnv(topology_type="fattree_k4", max_steps_per_episode=10)
    e_bb.reset(seed=1)
    _, _, _, _, i_bb = e_bb.step(7, external_demands=inter_pod_heavy)
    assert i_bb["reward_components"]["waste_penalty"] == 0.0

    # 3. Flapping and override penalty directionality remain intact.
    fl = [FlowDemand("light", "h_0_0_0", "h_1_0_0", 50.0, 1)]
    ef_fast = GreenNetworkEnv(topology_type="fattree_k4", min_dwell_steps=3)
    ef_dwell = GreenNetworkEnv(topology_type="fattree_k4", min_dwell_steps=3)
    ef_fast.reset(seed=1)
    ef_dwell.reset(seed=1)
    ef_fast.step(0, external_demands=fl)
    _, r_fast, _, _, i_fast = ef_fast.step(4, external_demands=fl)
    for _ in range(3):
        ef_dwell.step(0, external_demands=fl)
    _, r_dwell, _, _, i_dwell = ef_dwell.step(4, external_demands=fl)
    assert i_fast["reward_components"]["flapping_penalty"] > 0.0
    assert i_dwell["reward_components"]["flapping_penalty"] == 0.0
    assert r_fast < r_dwell

    heavy = [FlowDemand(f"hf_{i}", f"h_{i % 4}_0_0", f"h_{(i + 1) % 4}_1_1", 700.0, 1) for i in range(4)]
    e_ov0 = GreenNetworkEnv(topology_type="fattree_k4", use_safety_filter=True, override_penalty_weight=0.0)
    e_ov2 = GreenNetworkEnv(topology_type="fattree_k4", use_safety_filter=True, override_penalty_weight=2.0)
    e_ov0.reset(seed=1)
    e_ov2.reset(seed=1)
    e_ov0.step(7, external_demands=heavy)
    e_ov2.step(7, external_demands=heavy)
    _, r_ov0, _, _, i_ov0 = e_ov0.step(0, external_demands=heavy)
    _, r_ov2, _, _, i_ov2 = e_ov2.step(0, external_demands=heavy)
    assert i_ov2["action_overridden"] is True
    assert i_ov2["reward_components"]["override_penalty"] == pytest.approx(2.0)
    assert (r_ov0 - r_ov2) == pytest.approx(2.0, abs=1e-6)
