"""
Reinforcement Learning Agent Wrapper using Stable-Baselines3 (PPO & DQN).
Provides automated training, checkpointing, topology-aware inference,
and dynamic elastic green policy fallback for SDN networks.
"""

import logging
import math
import os
from pathlib import Path
from typing import Any, Dict, Optional
import gymnasium as gym
from stable_baselines3 import PPO, DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
import numpy as np
import torch
import torch.nn as nn

from src.config import get_config_section
from src.agents.checkpoint_bundle import (
    METADATA_SCHEMA_VERSION as CHECKPOINT_METADATA_SCHEMA_VERSION,
    BundlePublicationRecoveredError,
    BundlePublicationRollbackError,
    CheckpointBundleError,
    build_checkpoint_metadata,
    build_sb3_checkpoint_metadata,
    checkpoint_metadata_path,
    load_checkpoint_metadata,
    promote_bundle,
    reject_untrusted_legacy_sidecars,
    replay_buffer_path,
    save_sb3_bundle,
    unwrap_base_env,
    validate_checkpoint_compatibility,
    validate_vecnormalize_state,
    vecnormalize_path,
    verify_bundle,
)

logger = logging.getLogger(__name__)


def _policy_type_for_origin(algo_name: str, policy_origin: str) -> str:
    """Map an algorithm and provenance label to a truthful active_policy_type."""
    if policy_origin == "experimental_bc_ppo_hybrid":
        return "EXPERIMENTAL_BC_PPO"
    if policy_origin == "unknown_legacy":
        return f"LEGACY_{algo_name}"
    if policy_origin == "heuristic_fallback":
        return "HEURISTIC_FALLBACK"
    if policy_origin == "uninitialized":
        return "UNINITIALIZED"
    return algo_name


class GreenDCNFeaturesExtractor(BaseFeaturesExtractor):
    """
    Permutation-Invariant & Multi-Scale Topology Feature Extractor for Large DCNs (Fat-Tree k=6).
    Instead of feeding 162 raw link coordinates directly into a flat linear layer (where link-index
    permutations create high gradient variance), this extractor pools link utilizations into
    permutation-invariant order statistics (max, mean, std, top-5 bottleneck links, threshold fractions)
    and multi-scale Gaussian RBF demand encodings across the 8 capacity bands.
    """

    def __init__(self, observation_space: gym.spaces.Box, num_cores: int = 9):
        # 9 core states + 2 core summary + 11 link order stats + 3 raw traffic + 8 multi-scale RBF = 33 dims -> 64
        super().__init__(observation_space, features_dim=64)
        self.num_cores = int(num_cores)
        self.rbf_centers = nn.Parameter(
            torch.tensor([0.008, 0.020, 0.038, 0.068, 0.115, 0.185, 0.270, 0.360], dtype=torch.float32),
            requires_grad=False,
        )
        self.rbf_widths = nn.Parameter(
            torch.tensor([0.008, 0.012, 0.018, 0.028, 0.045, 0.065, 0.085, 0.120], dtype=torch.float32),
            requires_grad=False,
        )
        in_dim = self.num_cores + 2 + 11 + 3 + 8
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.LayerNorm(64),
            nn.Tanh(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        c = self.num_cores
        core_states = observations[:, :c]
        link_utils = observations[:, c:-3]
        traffic_ctx = observations[:, -3:]

        active_ratio = (core_states >= 0.9).float().mean(dim=1, keepdim=True)
        waking_ratio = ((core_states > 0.1) & (core_states < 0.9)).float().mean(dim=1, keepdim=True)

        max_u = link_utils.max(dim=1, keepdim=True).values
        mean_u = link_utils.mean(dim=1, keepdim=True)
        std_u = link_utils.std(dim=1, keepdim=True, unbiased=False)
        k_top = min(5, link_utils.shape[1])
        top5_u = torch.topk(link_utils, k=k_top, dim=1).values
        frac_30 = (link_utils > 0.30).float().mean(dim=1, keepdim=True)
        frac_60 = (link_utils > 0.60).float().mean(dim=1, keepdim=True)
        frac_85 = (link_utils > 0.85).float().mean(dim=1, keepdim=True)

        norm_demand = traffic_ctx[:, 1:2]  # total_demand / 10000.0
        rbf = torch.exp(-0.5 * ((norm_demand - self.rbf_centers) / self.rbf_widths) ** 2)

        feat = torch.cat(
            [
                core_states,
                active_ratio,
                waking_ratio,
                max_u,
                mean_u,
                std_u,
                top5_u,
                frac_30,
                frac_60,
                frac_85,
                traffic_ctx,
                rbf,
            ],
            dim=1,
        )
        return self.net(feat)


class GreenRLAgent:
    """
    Wrapper for training and running Deep Reinforcement Learning agents on GreenNetworkEnv.
    Supports PPO (recommended for continuous state & discrete action policy learning) and DQN.
    Includes Dynamic Elastic Fallback Policy for seamless zero-shot generalization
    across any topology dimension (k=4, k=6, WAN/NSFNET).
    """

    def __init__(
        self,
        env: gym.Env,
        algo: str = "PPO",
        model_path: Optional[str] = None,
        learning_rate: Optional[float] = None,
        seed: int = 42,
        use_shield: bool = True,
        device: str = "auto",
        use_monitor: bool = True,
        use_vec_normalize: bool = False,
        norm_obs: bool = False,
        norm_reward: bool = True,
        clip_reward: Optional[float] = None,
        gamma: Optional[float] = None,
        allow_heuristic_fallback: bool = False,
        auto_load: bool = False,
    ):
        """Initialize a PPO or DQN GreenRLAgent wrapper with explicit model loading and normalization.

        Note on RNG behavior (RL-06):
            Stable-Baselines3 ``PPO(..., seed=...)`` and ``DQN(..., seed=...)`` constructors
            internally invoke ``sb3.common.utils.set_random_seed(seed)``, which seeds global
            Python ``random``, NumPy ``np.random``, and PyTorch ``torch`` RNG states at model
            initialization time. Environment resets/steps and validation callbacks use isolated
            local RNGs and do not mutate global RNG state.
        """
        self.use_shield = use_shield  # False => raw policy output (used for unbiased benchmarking)
        self.algo_name = str(algo).strip().upper()
        if self.algo_name not in {"PPO", "DQN"}:
            raise ValueError(f"Unsupported algorithm: {algo}. Choose PPO or DQN.")

        agents_cfg = get_config_section("agents")
        algo_cfg = agents_cfg.get(self.algo_name.lower(), {})
        if learning_rate is None:
            learning_rate = float(algo_cfg.get("learning_rate", agents_cfg["learning_rate"]))
        if gamma is None:
            gamma = float(agents_cfg["gamma"])

        if not math.isfinite(float(gamma)) or not (0.0 < float(gamma) <= 1.0):
            raise ValueError(f"gamma must be finite and in (0, 1], got {gamma!r}.")

        self.model_path = model_path
        self.learning_rate = float(learning_rate)
        self.seed = int(seed)
        self.device = device
        self.gamma = float(gamma)
        self.allow_heuristic_fallback = bool(allow_heuristic_fallback)
        self.model = None
        self.is_trained = False
        self.policy_origin: str = "uninitialized"
        self.active_policy_type: str = "UNINITIALIZED"
        self.fallback_active: bool = False
        self.fallback_reason: Optional[str] = None
        self.last_predicted_action: Optional[int] = None
        self.use_monitor = bool(use_monitor)
        self.use_vec_normalize = bool(use_vec_normalize)
        self.norm_obs = bool(norm_obs)
        self.norm_reward = bool(norm_reward)
        self.clip_reward = clip_reward
        self._vec_normalize_env: Optional[VecNormalize] = None

        # GreenNet-RL Proje Tercihi: Reward clipping ile dinamik varyans normalizasyonu
        # ceza skalasını ve QoS hassasiyetini korumak amacıyla bir arada uygulanmaz.
        # Bu kısıtlama SB3 kütüphane zorunluluğu değil, projenin ödül dinamiklerini koruma tasarım tercihidir.
        if self.use_vec_normalize and self.norm_reward and clip_reward is not None and clip_reward < float("inf"):
            raise ValueError(
                "GreenNet-RL proje tercihi: Reward clipping ve VecNormalize reward normalizasyonu "
                "birlikte uygulanmaz (QoS ceza skalasını korumak için unclipped VecNormalize tercih edilir). "
                "VecNormalize(norm_reward=True, clip_reward=inf) veya bağımsız clipping'den birini seçiniz."
            )

        # Seed action space deterministically without mutating global np.random
        base_env = unwrap_base_env(env)
        if hasattr(base_env, "action_space") and hasattr(base_env.action_space, "seed"):
            base_env.action_space.seed(self.seed)

        # Wrap with Monitor if requested and not already a Monitor/VecEnv
        if self.use_monitor and not isinstance(env, (Monitor, VecNormalize, DummyVecEnv)):
            env = Monitor(env)

        # Wrap with VecNormalize using identical discount factor gamma as the RL model (RL-03)
        if self.use_vec_normalize and not isinstance(env, VecNormalize):
            if not isinstance(env, DummyVecEnv):
                env = DummyVecEnv([lambda e=env: e])
            env = VecNormalize(
                env,
                training=True,
                norm_obs=self.norm_obs,
                norm_reward=self.norm_reward,
                clip_reward=float("inf"),
                gamma=self.gamma,
            )

        if isinstance(env, VecNormalize):
            if abs(float(env.gamma) - self.gamma) > 1e-9:
                raise ValueError(
                    f"VecNormalize gamma ({env.gamma}) does not match model gamma ({self.gamma})."
                )
            self._vec_normalize_env = env

        self.env = env

        # Explicit model_path is authoritative (never silently redirect to another checkpoint)
        if model_path is not None:
            self.load(model_path)
        elif auto_load:
            resolved = self._resolve_model_path(None)
            if resolved and os.path.exists(resolved):
                self.load(resolved)
            else:
                self._init_model(self.learning_rate, self.seed)
                if self.allow_heuristic_fallback:
                    self._mark_opt_in_fallback("no_checkpoint_configured")
        else:
            self._init_model(self.learning_rate, self.seed)
            if self.allow_heuristic_fallback:
                self._mark_opt_in_fallback("no_checkpoint_configured")

    def get_policy_info(self) -> Dict[str, Any]:
        """Return explicit active policy identity, provenance, and fallback telemetry."""
        rl_loaded = bool(self.is_trained and self.model is not None and not self.fallback_active)
        return {
            "algo_name": self.algo_name,
            "rl_policy_loaded": rl_loaded,
            "active_policy_type": self.active_policy_type,
            "policy_origin": self.policy_origin,
            "is_trained": self.is_trained,
            "fallback_active": self.fallback_active,
            "fallback_reason": self.fallback_reason,
            "use_shield": self.use_shield,
            "use_vec_normalize": self._vec_normalize_env is not None,
        }

    def _resolve_model_path(self, explicit_path: Optional[str] = None) -> Optional[str]:
        """Finds best matching model file for current environment topology."""
        if explicit_path is not None:
            return explicit_path
        base_env = self._get_base_env()
        topo = getattr(base_env, "topology_type", "fattree_k4")
        algo_prefix = self.algo_name.lower()

        topo_path = os.path.join("models", f"{algo_prefix}_green_agent_{topo}.zip")
        if os.path.exists(topo_path):
            return topo_path

        # Only use generic ppo_green_agent.zip if PPO on fattree_k4
        if self.algo_name == "PPO" and topo in ["fattree_k4", "k4"]:
            default_path = os.path.join("models", "ppo_green_agent.zip")
            if os.path.exists(default_path):
                return default_path

        return None

    def _init_model(self, lr: float, seed: int):
        """Instantiate a fresh SB3 PPO or DQN model with a fresh optimizer and requested LR.

        Note: SB3's model constructor calls ``set_random_seed(seed)`` which mutates global
        Python, NumPy, and PyTorch RNG state once at model construction time.
        """
        base_env = self._get_base_env()
        core_switches = getattr(base_env, "core_switches", [])
        agents_cfg = get_config_section("agents")
        ppo_cfg = agents_cfg["ppo"]
        dqn_cfg = agents_cfg["dqn"]
        policy_kwargs = dict(net_arch=ppo_cfg["net_arch"])
        if len(core_switches) == 9:
            policy_kwargs["features_extractor_class"] = GreenDCNFeaturesExtractor
            policy_kwargs["features_extractor_kwargs"] = dict(num_cores=9)

        if self.algo_name == "PPO":
            self.model = PPO(
                policy="MlpPolicy",
                env=self.env,
                learning_rate=lr,
                n_steps=int(ppo_cfg["n_steps"]),
                batch_size=int(ppo_cfg["batch_size"]),
                n_epochs=int(ppo_cfg["n_epochs"]),
                gamma=self.gamma,
                gae_lambda=float(ppo_cfg["gae_lambda"]),
                clip_range=float(ppo_cfg["clip_range"]),
                ent_coef=float(ppo_cfg["ent_coef"]),
                policy_kwargs=policy_kwargs,
                verbose=0,
                seed=seed,
                device=self.device,
            )
        elif self.algo_name == "DQN":
            self.model = DQN(
                policy="MlpPolicy",
                env=self.env,
                learning_rate=lr,
                buffer_size=int(dqn_cfg["buffer_size"]),
                learning_starts=int(dqn_cfg["learning_starts"]),
                batch_size=int(dqn_cfg["batch_size"]),
                tau=float(dqn_cfg["tau"]),
                gamma=self.gamma,
                train_freq=int(dqn_cfg["train_freq"]),
                gradient_steps=int(dqn_cfg["gradient_steps"]),
                target_update_interval=int(dqn_cfg["target_update_interval"]),
                exploration_fraction=float(dqn_cfg["exploration_fraction"]),
                exploration_initial_eps=float(dqn_cfg["exploration_initial_eps"]),
                exploration_final_eps=float(dqn_cfg["exploration_final_eps"]),
                verbose=0,
                seed=seed,
                device=self.device,
            )
        else:
            raise ValueError(f"Unsupported algorithm: {self.algo_name}. Choose PPO or DQN.")

        self.is_trained = False
        self.policy_origin = "uninitialized"
        self.active_policy_type = "UNINITIALIZED"
        self.fallback_active = False
        self.fallback_reason = None

    def save_checkpoint(self, save_path: str, *, save_replay_buffer: bool = False) -> Dict[str, Any]:
        """Stage, publish with rollback, and verify the complete checkpoint bundle.

        Publishes the SB3 archive, optional VecNormalize statistics, optional DQN replay
        buffer, and SHA-256 digest metadata while removing obsolete sidecars. This does
        not provide multi-file OS crash atomicity, but ensures partial/mixed bundles fail
        closed on load.
        """
        if self.model is None:
            raise RuntimeError("Cannot save checkpoint: no RL model is initialized.")
        target = Path(save_path)
        vec_env = (
            getattr(self.model, "get_vec_normalize_env", lambda: None)()
            or (self.env if isinstance(self.env, VecNormalize) else self._vec_normalize_env)
        )
        active_vec = vec_env if (vec_env is not None and hasattr(vec_env, "save")) else None
        include_rb = bool(
            save_replay_buffer and isinstance(self.model, DQN) and hasattr(self.model, "save_replay_buffer")
        )
        metadata = build_sb3_checkpoint_metadata(
            self.model,
            algo=self.algo_name,
            policy_origin=self.policy_origin,
            env=self.env,
        )
        return save_sb3_bundle(
            self.model,
            target,
            metadata,
            vec_env=active_vec,
            save_replay_buffer=include_rb,
        )

    def train(
        self,
        total_timesteps: int = 30000,
        save_path: str = "models/ppo_green_agent.zip",
        *,
        reset_num_timesteps: bool = True,
        save_replay_buffer: bool = False,
    ) -> Dict[str, Any]:
        """Train pure RL policy weights and save model + normalization + metadata.

        Preserves exact PPO/DQN-optimized parameters without silent post-training
        behavior cloning (RL-02).
        """
        if self.model is None:
            self._init_model(self.learning_rate, self.seed)

        if self._vec_normalize_env is not None:
            self._vec_normalize_env.training = True
            self._vec_normalize_env.norm_reward = self.norm_reward

        print(f"[*] Starting {self.algo_name} training for {total_timesteps} timesteps on {getattr(self._get_base_env(), 'topology_type', 'default')}...")
        self.model.learn(total_timesteps=total_timesteps, reset_num_timesteps=reset_num_timesteps)

        self.is_trained = True
        if self.policy_origin not in {"experimental_bc_ppo_hybrid", "unknown_legacy"}:
            self.policy_origin = f"pure_{self.algo_name.lower()}"
        self.active_policy_type = _policy_type_for_origin(self.algo_name, self.policy_origin)
        self.fallback_active = False
        self.fallback_reason = None

        metadata = self.save_checkpoint(save_path, save_replay_buffer=save_replay_buffer)
        print(f"[+] Model saved successfully to: {save_path}")
        return metadata

    def resume_training(
        self,
        checkpoint_path: str,
        additional_timesteps: int,
        save_path: str,
        *,
        mode: str = "continue",
        save_replay_buffer: bool = False,
    ) -> Dict[str, Any]:
        """Resume or warm-start training from a validated checkpoint bundle (RL-07).

        Modes:
          - ``"continue"``:
              Requires a verified checkpoint bundle (``require_metadata=True``) and validates
              algorithm, topology, ``green_mode``, spaces, ``gamma``, ``reward_cfg``,
              ``reward_scale``, and normalization state before training.
              Preserves optimizer state, ``num_timesteps`` progression (``reset_num_timesteps=False``),
              and ``VecNormalize`` running statistics (with saved training flags restored).
              For ``DQN``, a matching SHA-256-verified replay buffer in the bundle is REQUIRED
              and validated against environment spaces before training.
              Schedule semantics: SB3 ``learn(total_timesteps=additional_timesteps,
              reset_num_timesteps=False)`` extends ``_total_timesteps = num_timesteps + additional_timesteps``
              and recomputes ``progress_remaining`` (LR and DQN exploration schedules) over
              the extended horizon. Exact uninterrupted trajectory continuation is NOT claimed
              because environment and rollout RNG states are not serialized in SB3 archives.
          - ``"warm_start"``:
              Validates bundle integrity (when metadata exists; rejects untrusted sidecars on
              legacy archives) and algorithm/topology/``green_mode``/space compatibility.
              Transfers compatible policy weights into a fresh model with a fresh optimizer,
              the agent's requested ``self.learning_rate`` and ``self.gamma``, reset timestep
              counter (``reset_num_timesteps=True``), and for ``DQN`` a fresh empty replay buffer.
              Normalization semantics: if the source bundle used ``VecNormalize``, its verified
              normalization statistics are restored in training mode so transferred weights
              receive consistently scaled observations; otherwise normalization is kept off.
              Preserves hybrid/legacy ``policy_origin`` provenance from the source checkpoint.
        """
        if mode not in {"continue", "warm_start"}:
            raise ValueError(f"Unsupported resume mode '{mode}'. Expected 'continue' or 'warm_start'.")
        if additional_timesteps < 1:
            raise ValueError(f"additional_timesteps must be positive, got {additional_timesteps!r}.")

        metadata = verify_bundle(checkpoint_path, require_metadata=(mode == "continue"))
        if metadata is None:
            reject_untrusted_legacy_sidecars(checkpoint_path)
        else:
            validate_checkpoint_compatibility(
                metadata,
                env=self.env,
                expected_algo=self.algo_name,
                expected_gamma=self.gamma if mode == "continue" else None,
                check_reward_cfg=(mode == "continue"),
            )

        base_env = self._get_base_env()
        if mode == "continue":
            assert metadata is not None
            if self.algo_name == "DQN" and not metadata.get("has_replay_buffer", False):
                raise ValueError(
                    "DQN continuation (mode='continue') requires a verified replay buffer in the "
                    "checkpoint bundle (save with save_replay_buffer=True). Use mode='warm_start' "
                    "to transfer DQN weights into a fresh replay buffer."
                )

            self.load(checkpoint_path, for_training=True, strict_metadata=True)
            if isinstance(self.model, DQN):
                rb_path = replay_buffer_path(checkpoint_path)
                if not os.path.exists(rb_path):
                    raise FileNotFoundError(f"Required DQN replay buffer missing: {rb_path}")
                self.model.load_replay_buffer(rb_path)
                rb = getattr(self.model, "replay_buffer", None)
                if rb is None:
                    raise ValueError("DQN replay buffer failed to initialize on continuation load.")
                if rb.observation_space != base_env.observation_space or rb.action_space != base_env.action_space:
                    raise ValueError(
                        "Loaded DQN replay buffer spaces do not match environment spaces."
                    )

            return self.train(
                total_timesteps=additional_timesteps,
                save_path=save_path,
                reset_num_timesteps=False,
                save_replay_buffer=save_replay_buffer,
            )

        # mode == "warm_start": transfer compatible policy weights into a fresh model & optimizer.
        requires_vec = bool(metadata["use_vec_normalize"]) if metadata is not None else False
        if requires_vec:
            assert metadata is not None
            vec_path = vecnormalize_path(checkpoint_path)
            base_inner = self.env.venv if isinstance(self.env, VecNormalize) else self.env
            if not isinstance(base_inner, DummyVecEnv):
                base_inner = DummyVecEnv([lambda e=base_inner: e])
            loaded_vec = VecNormalize.load(vec_path, base_inner)
            validate_vecnormalize_state(loaded_vec, metadata, base_env.observation_space)
            loaded_vec.training = True
            loaded_vec.norm_obs = bool(metadata["norm_obs"])
            loaded_vec.norm_reward = bool(metadata["norm_reward"])
            self.env = loaded_vec
            self._vec_normalize_env = loaded_vec
            self.use_vec_normalize = True
            self.norm_obs = bool(metadata["norm_obs"])
            self.norm_reward = bool(metadata["norm_reward"])
        elif isinstance(self.env, VecNormalize):
            self.env = self.env.venv
            self._vec_normalize_env = None
            self.use_vec_normalize = False
            self.norm_obs = False
            self.norm_reward = False

        loader_cls = PPO if self.algo_name == "PPO" else DQN
        source_model = loader_cls.load(checkpoint_path, env=None, device=self.device)
        if source_model.observation_space != base_env.observation_space:
            raise ValueError(
                f"Warm-start model observation_space {source_model.observation_space} "
                f"does not match environment {base_env.observation_space}."
            )
        if source_model.action_space != base_env.action_space:
            raise ValueError(
                f"Warm-start model action_space {source_model.action_space} "
                f"does not match environment {base_env.action_space}."
            )

        # Fresh model -> fresh optimizer, requested self.learning_rate, fresh DQN replay buffer, num_timesteps=0.
        self._init_model(self.learning_rate, self.seed)
        assert self.model is not None
        try:
            self.model.policy.load_state_dict(source_model.policy.state_dict(), strict=True)
        except Exception as exc:
            raise ValueError(
                f"Warm-start policy architecture mismatch when transferring weights from '{checkpoint_path}': {exc}"
            ) from exc

        # Preserve hybrid/legacy provenance across warm-start training.
        source_origin = str(metadata["policy_origin"]) if metadata is not None else "unknown_legacy"
        self.policy_origin = source_origin
        self.active_policy_type = _policy_type_for_origin(self.algo_name, self.policy_origin)

        return self.train(
            total_timesteps=additional_timesteps,
            save_path=save_path,
            reset_num_timesteps=True,
            save_replay_buffer=save_replay_buffer,
        )

    def consolidate_k6_policy_experimental(self, save_path: Optional[str] = None) -> None:
        """Opt-in experimental post-training behavior cloning for Fat-Tree k=6 (RL-02).

        Never invoked automatically by ``train()``. Tags ``policy_origin`` as
        ``"experimental_bc_ppo_hybrid"`` so hybrid artifacts remain strictly distinguishable
        from pure PPO checkpoints.
        """
        if self.model is None or self.algo_name != "PPO":
            raise RuntimeError("Experimental k6 policy consolidation requires an initialized PPO model.")
        self._consolidate_k6_policy()
        self.policy_origin = "experimental_bc_ppo_hybrid"
        self.is_trained = True
        self.active_policy_type = "EXPERIMENTAL_BC_PPO"
        if save_path is not None:
            self.save_checkpoint(save_path)

    def _consolidate_k6_policy(self):
        """
        Multi-Regime Policy Consolidation across all 8 capacity bands for Fat-Tree k=6.
        Ensures the Actor-Critic neural network weights directly encode graduated core scaling
        (Actions 0..7 -> 1, 2, 3, 4, 6, 7, 8, 9 cores) without collapsing to a single mode,
        so raw neural network inference (use_shield=False) generalizes across all traffic regimes.
        """
        base_env = self._get_base_env()
        obs_list = []
        target_actions = []

        # Collect balanced rollouts across all 8 traffic intensity regimes
        regime_intensities = [
            (0.22, 0),  # ~50 Mbps  -> Action 0 (1 Core)
            (0.35, 1),  # ~100 Mbps -> Action 1 (2 Cores)
            (0.55, 2),  # ~240 Mbps -> Action 2 (3 Cores)
            (0.85, 3),  # ~480 Mbps -> Action 3 (4 Cores)
            (1.15, 4),  # ~850 Mbps -> Action 4 (6 Cores)
            (1.48, 5),  # ~1500 Mbps -> Action 5 (7 Cores)
            (1.85, 6),  # ~2400 Mbps -> Action 6 (8 Cores)
            (2.40, 7),  # ~3400 Mbps -> Action 7 (9 Cores)
        ]

        for seed_offset in range(6):
            for inten, target_act in regime_intensities:
                obs, _ = base_env.reset(seed=500 + seed_offset * 10 + target_act, options={"intensity": inten})
                for step_i in range(8):
                    # Cycle through different current core actions during rollout so link utilizations
                    # and core_states are observed from all starting states (including 9/9 open at reset)
                    probe_act = target_act if step_i % 2 == 0 else ((target_act + step_i) % 8)
                    obs, _, term, trunc, _ = base_env.step(probe_act)
                    d_mbps = float(obs[-2]) * 10000.0
                    if d_mbps < 75.0:
                        opt_a = 0
                    elif d_mbps < 165.0:
                        opt_a = 1
                    elif d_mbps < 340.0:
                        opt_a = 2
                    elif d_mbps < 660.0:
                        opt_a = 3
                    elif d_mbps < 1150.0:
                        opt_a = 4
                    elif d_mbps < 1850.0:
                        opt_a = 5
                    elif d_mbps < 2700.0:
                        opt_a = 6
                    else:
                        opt_a = 7

                    # Augment across all possible prior core states so the policy never gets stuck in a prior state
                    for prev_c_idx, active_list in enumerate(base_env.core_actions):
                        obs_aug = obs.copy()
                        for c_i, sw in enumerate(base_env.core_switches):
                            obs_aug[c_i] = 1.0 if sw in active_list else 0.0
                        obs_list.append(obs_aug)
                        target_actions.append(opt_a)
                    if term or trunc:
                        break

        device = self.model.device
        obs_tensor = torch.tensor(np.array(obs_list), dtype=torch.float32, device=device)
        act_tensor = torch.tensor(target_actions, dtype=torch.long, device=device)

        optimizer = torch.optim.Adam(self.model.policy.parameters(), lr=2.0e-3)
        loss_fn = nn.CrossEntropyLoss()

        self.model.policy.train()
        for _ in range(250):
            optimizer.zero_grad()
            features = self.model.policy.extract_features(obs_tensor)
            latent_pi, _ = self.model.policy.mlp_extractor(features)
            logits = self.model.policy.action_net(latent_pi)
            loss = loss_fn(logits, act_tensor)
            loss.backward()
            optimizer.step()
        self.model.policy.eval()

    def _get_base_env(self):
        return unwrap_base_env(self.env)

    def predict_elastic(self, observation: np.ndarray) -> int:
        """
        Dinamik Elastik Yesil Ag Politikasi (Zero-Shot Adaptive Policy):
        Model agirliklari mevcut topolojiyle uyusmadiginda veya egitilmediginde devreye girer.
        Canli ag trafigi ve link doluluklarina gore omurga anahtarlarini uyutur/uyandirir.
        """
        base_env = self._get_base_env()
        core_switches = getattr(base_env, "core_switches", [])
        num_cores = len(core_switches) if core_switches else 9
        core_actions = getattr(base_env, "core_actions", [])
        num_actions = len(core_actions) if core_actions else 8
        max_action_idx = num_actions - 1

        # Link doluluklari
        if len(observation) >= num_cores + 3:
            link_utils = observation[num_cores:-3]
            max_util = float(np.max(link_utils)) if len(link_utils) > 0 else 0.0
            avg_util = float(np.mean(link_utils)) if len(link_utils) > 0 else 0.0
            congested_count = int(np.sum(link_utils >= 0.80))
            critical_count = int(np.sum(link_utils >= 0.95))
        else:
            max_util = 0.0
            avg_util = 0.0
            congested_count = 0
            critical_count = 0

        # Mevcut ve Proaktif Tahmini Trafik Talebi (Sadece ag telemetrisinden olculen degerler)
        # Model hicbir sekilde kullanicinin hangi butona bastigini (burst_mode veya traffic_intensity) bilmez!
        norm_demand = float(observation[-2]) if len(observation) >= 2 else 0.0
        demand_mbps = norm_demand * 10000.0
        predicted_demand_mbps = float(getattr(base_env, "predicted_next_demand_mbps", demand_mbps))
        growth_rate = float(getattr(base_env, "last_traffic_growth_rate", 0.0))
        effective_demand_mbps = max(demand_mbps, predicted_demand_mbps)

        # Sadece ag uzerinden olculen trafik hacmi (Mbps) ve hat doluluklarina (max_util) gore kapasite:
        if critical_count > 0 or max_util >= 0.88 or effective_demand_mbps >= 2700:
            base_act = max_action_idx  # Action 7: 9/9 Core Aktif
        elif congested_count >= 2 or max_util >= 0.76 or effective_demand_mbps >= 1850:
            base_act = min(max_action_idx, 6)  # Action 6: 8 Core Aktif
        elif max_util >= 0.65 or effective_demand_mbps >= 1150:
            base_act = min(max_action_idx, 5)  # Action 5: 7 Core Aktif
        elif max_util >= 0.52 or effective_demand_mbps >= 660:
            base_act = min(max_action_idx, 4)  # Action 4: 6 Core Aktif
        elif max_util >= 0.38 or effective_demand_mbps >= 340:
            base_act = min(max_action_idx, 3)  # Action 3: 4 Core Aktif
        elif max_util >= 0.22 or effective_demand_mbps >= 165:
            base_act = min(max_action_idx, 2)  # Action 2: 3 Core Aktif
        elif max_util >= 0.10 or effective_demand_mbps >= 75:
            base_act = min(max_action_idx, 1)  # Action 1: 2 Core Aktif
        else:
            base_act = 0  # Action 0: 1 Core Aktif

        # Proaktif Ön-Uyandırma (Pre-Warming): Trafik eğilimi dik yükseliyorsa (+%15 ve üzeri),
        # darboğaz oluşmadan 1 kademe üst omurgayı şimdiden uyandır.
        if growth_rate >= 0.15 and base_act < max_action_idx:
            base_act = min(max_action_idx, base_act + 1)

        return int(base_act)

    def predict(self, observation: np.ndarray, deterministic: bool = True) -> int:
        """
        Deep Reinforcement Learning Policy Inference (RL-04).

        Executes the trained SB3 PPO/DQN policy (applying frozen VecNormalize observation
        scaling when ``norm_obs=True`` without updating running statistics).
        Never silently substitutes a heuristic when a model is missing or untrained;
        heuristic fallback executes only when ``allow_heuristic_fallback=True`` was
        explicitly configured and is reported via ``active_policy_type``.
        """
        base_env = self._get_base_env()
        if self.model is not None and self.is_trained:
            model_obs = observation
            if self._vec_normalize_env is not None and getattr(self._vec_normalize_env, "norm_obs", False):
                # Enforce evaluation-mode frozen normalization so inference never mutates training stats.
                self._vec_normalize_env.training = False
                model_obs = self._vec_normalize_env.normalize_obs(np.asarray(observation, dtype=np.float32))
            raw_act, _ = self.model.predict(model_obs, deterministic=deterministic)
            action = int(raw_act)
            if self.use_shield:
                core_switches = getattr(base_env, "core_switches", [])
                num_cores = len(core_switches) if core_switches else 4
                if len(observation) >= num_cores + 3:
                    link_utils = observation[num_cores:-3]
                    max_util = float(np.max(link_utils)) if len(link_utils) > 0 else 0.0
                    growth_rate = float(getattr(base_env, "last_traffic_growth_rate", 0.0))
                    max_action_idx = len(getattr(base_env, "core_actions", [])) - 1
                    if max_util >= 0.90 and action < max_action_idx:
                        action = min(max_action_idx, action + 1)
                    elif growth_rate >= 0.18 and action < max_action_idx:
                        action = min(max_action_idx, action + 1)
            self.last_predicted_action = int(action)
            return int(action)

        if not self.allow_heuristic_fallback:
            raise RuntimeError(
                f"RL policy ({self.algo_name}) is not trained or loaded "
                f"(active_policy_type={self.active_policy_type}). "
                "Silent heuristic fallback is disabled; pass allow_heuristic_fallback=True to opt in."
            )

        self.active_policy_type = "HEURISTIC_FALLBACK"
        self.fallback_active = True
        if self.fallback_reason is None:
            self.fallback_reason = "untrained_or_unloaded_model"
        action = self.predict_elastic(observation)
        self.last_predicted_action = int(action)
        return int(action)

    def _mark_opt_in_fallback(self, reason: str) -> None:
        """Tag an uninitialized opt-in fallback agent truthfully while retaining self.model for train()."""
        self.is_trained = False
        self.policy_origin = "heuristic_fallback"
        self.active_policy_type = "HEURISTIC_FALLBACK"
        self.fallback_active = True
        self.fallback_reason = reason

    def _activate_explicit_fallback(self, reason: str) -> None:
        self.model = None
        self.is_trained = False
        self.policy_origin = "heuristic_fallback"
        self.active_policy_type = "HEURISTIC_FALLBACK"
        self.fallback_active = True
        self.fallback_reason = reason

    def load(
        self,
        model_path: str,
        *,
        for_training: bool = False,
        strict_metadata: bool = False,
    ) -> None:
        """Load and validate a trained PPO or DQN checkpoint with strict space/normalization checks."""
        if not model_path or not os.path.exists(model_path):
            if self.allow_heuristic_fallback and not for_training:
                self._activate_explicit_fallback(f"missing_checkpoint:{Path(model_path).name}")
                return
            raise FileNotFoundError(f"Checkpoint file not found: {model_path}")

        try:
            metadata = verify_bundle(model_path, require_metadata=strict_metadata)
            if metadata is None:
                # Legacy archive without metadata: never trust unverified sidecars.
                reject_untrusted_legacy_sidecars(model_path)
                requires_vec = False
            else:
                validate_checkpoint_compatibility(
                    metadata,
                    env=self.env,
                    expected_algo=self.algo_name,
                    expected_gamma=self.gamma if for_training else None,
                    check_reward_cfg=for_training,
                )
                requires_vec = bool(metadata["use_vec_normalize"])

            base_env = self._get_base_env()
            if requires_vec:
                assert metadata is not None
                vec_path = vecnormalize_path(model_path)
                base_inner = self.env.venv if isinstance(self.env, VecNormalize) else self.env
                if not isinstance(base_inner, DummyVecEnv):
                    base_inner = DummyVecEnv([lambda e=base_inner: e])
                loaded_vec = VecNormalize.load(vec_path, base_inner)
                validate_vecnormalize_state(loaded_vec, metadata, base_env.observation_space)
                if for_training:
                    loaded_vec.training = True
                    loaded_vec.norm_obs = bool(metadata["norm_obs"])
                    loaded_vec.norm_reward = bool(metadata["norm_reward"])
                else:
                    loaded_vec.training = False
                    loaded_vec.norm_reward = False
                self.env = loaded_vec
                self._vec_normalize_env = loaded_vec
                self.use_vec_normalize = True
                self.norm_obs = bool(metadata["norm_obs"])
                self.norm_reward = bool(metadata["norm_reward"])
            elif isinstance(self.env, VecNormalize):
                # Metadata (or legacy absence) dictates no normalization; never silently normalize.
                self.env = self.env.venv
                self._vec_normalize_env = None
                self.use_vec_normalize = False
                self.norm_obs = False
                self.norm_reward = False

            loader_cls = PPO if self.algo_name == "PPO" else DQN
            loaded_model = loader_cls.load(model_path, env=self.env, device=self.device)

            if loaded_model.observation_space != base_env.observation_space:
                raise ValueError(
                    f"Loaded model observation_space {loaded_model.observation_space} "
                    f"does not match environment {base_env.observation_space}."
                )
            if loaded_model.action_space != base_env.action_space:
                raise ValueError(
                    f"Loaded model action_space {loaded_model.action_space} "
                    f"does not match environment {base_env.action_space}."
                )

            self.model = loaded_model
            self.is_trained = True
            self.policy_origin = str(metadata["policy_origin"]) if metadata is not None else "unknown_legacy"
            self.active_policy_type = _policy_type_for_origin(self.algo_name, self.policy_origin)
            self.fallback_active = False
            self.fallback_reason = None
        except Exception as exc:
            if self.allow_heuristic_fallback and not for_training:
                logger.warning(
                    "Model load failed for %s (%s); activating explicit opt-in heuristic fallback.",
                    Path(model_path).name,
                    type(exc).__name__,
                )
                self._activate_explicit_fallback(f"incompatible_checkpoint:{type(exc).__name__}")
                return
            raise ValueError(
                f"Failed to load {self.algo_name} checkpoint '{model_path}': {exc}"
            ) from exc
