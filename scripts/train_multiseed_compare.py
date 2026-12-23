#!/usr/bin/env python3
"""
GreenNet-RL Final — Reproducible Multi-Seed Training & Evaluation (PPO vs DQN).

Features:
  - Identical `Fat-Tree k=6` (1 Gbps full-duplex, 54 Gbps exact bisection, equal_split ECMP)
  - Zero safety filter (`use_safety_filter=False`), zero lookup table (`reward_mode="physics_util"`)
  - Exact `Cont-27G-LowLat` physics/utilization reward wrapper:
      energy*24 - loss*400 - (d/1.5 + max(0, d-2.0)*14) - util_band[0.35..0.62] - sw(0.20/0.15)
  - Continuous training traffic (wave, stairs, ramp, bounded random walk +/-12%)
    + optional sudden jump / burst injection (`--burst-prob`)
  - Multi-seed support (`--seeds 42 101 202`) -> mean +/- std reporting
  - Automatic evaluation across 4 unseen suites:
      1) diurnal_27g (120 steps)
      2) alibaba_27g (162 unseen test steps, chronological embargo split, train-only p98)
      3) perm_diurnal (random 1-to-1 inter-pod permutation <= 850 Mbps, 120 steps)
      4) hotspot_alibaba (asymmetric hotspot <= 850 Mbps, 162 steps)
  - Fair baseline comparison included automatically: OSPF (9/9), Calib-Thresh (27G), Util-Hysteresis

Examples:
  # Full 3-seed PPO vs DQN comparison (48k steps each):
  python scripts/train_multiseed_compare.py --algos PPO DQN --seeds 42 101 202 --timesteps 48000

  # With burst injection to teach proactive jump handling (pure RL, no shield):
  python scripts/train_multiseed_compare.py --algos PPO --seeds 42 101 202 --timesteps 48000 --burst-prob 0.12

  # Fast end-to-end smoke check:
  python scripts/train_multiseed_compare.py --algos PPO DQN --seeds 42 --timesteps 256 --smoke
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import gymnasium as gym
import numpy as np
from stable_baselines3 import A2C, DQN, PPO
from stable_baselines3.common.utils import set_random_seed

try:
    from sb3_contrib import QRDQN, RecurrentPPO
    HAS_SB3_CONTRIB = True
except ImportError:
    QRDQN = None
    RecurrentPPO = None
    HAS_SB3_CONTRIB = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.env.green_network_env import GreenNetworkEnv
from src.network.power_model import NetworkPowerModel, SwitchPowerProfile
from src.network.traffic import FlowDemand

PAI_CSV = PROJECT_ROOT / "data" / "alibaba" / "pai_job_no_estimate_100K.csv"
LINK_CAP_MBPS = 1000.0
MIN_GBPS = 1.5
MAX_GBPS = 27.0
SLA_DELAY_MS = 3.5
SLA_LOSS_PCT = 1.0
K6_CORES = [1, 2, 3, 4, 6, 7, 8, 9]


# ------------------------------------------------------------------ Reward wrapper
class Cont27GLowLatEnv(gym.Wrapper):
    """Wraps GreenNetworkEnv with the exact Cont-27G-LowLat reward and continuous traffic."""

    def __init__(
        self,
        env: GreenNetworkEnv,
        episode_len: int = 120,
        burst_prob: float = 0.0,
        reward_profile: str = "lowlat",
        seed: int = 42,
    ):
        super().__init__(env)
        self.episode_len = int(episode_len)
        self.burst_prob = float(burst_prob)
        self.reward_profile = reward_profile
        self._rng = np.random.RandomState(seed)
        self._hosts = list(env.topology.hosts)
        self._curve: List[float] = []
        self._t = 0
        self._prev_cores = 9

    def _generate_curve(self) -> List[float]:
        n = self.episode_len
        kind = int(self._rng.randint(0, 4))
        t = np.linspace(0.0, 1.0, n)
        if kind == 0:  # smooth diurnal wave
            phase = float(self._rng.uniform(-0.2, 0.2))
            base = MIN_GBPS + (MAX_GBPS - MIN_GBPS) * (0.5 - 0.5 * np.cos(2.0 * np.pi * (t + phase)))
        elif kind == 1:  # stairs
            levels = self._rng.choice([2.0, 4.5, 7.5, 11.0, 15.0, 19.5, 23.5, 27.0], size=8)
            base = np.repeat(levels, int(np.ceil(n / len(levels))))[:n]
        elif kind == 2:  # ramp up/down
            peak = float(self._rng.uniform(16.0, MAX_GBPS))
            up = np.linspace(MIN_GBPS, peak, n // 2)
            dn = np.linspace(peak, MIN_GBPS, n - n // 2)
            base = np.concatenate([up, dn])
        else:  # bounded random walk +/-12%
            cur = float(self._rng.uniform(MIN_GBPS, MAX_GBPS))
            vals = []
            for _ in range(n):
                cur = float(np.clip(cur * self._rng.uniform(0.88, 1.12), MIN_GBPS, MAX_GBPS))
                vals.append(cur)
            base = np.array(vals, dtype=np.float64)

        noise = self._rng.uniform(0.96, 1.04, size=n)
        curve = np.clip(base * noise, MIN_GBPS, MAX_GBPS)

        # Optional sudden upward burst injection to train jump readiness (pure RL, no shield)
        if self.burst_prob > 0.0:
            for i in range(1, n):
                if self._rng.rand() < self.burst_prob:
                    jump = float(self._rng.uniform(6.0, 12.0))
                    curve[i] = min(MAX_GBPS, curve[i - 1] + jump)
        return curve.tolist()

    def _demands_for(self, gbps: float, t_idx: int) -> List[FlowDemand]:
        n = len(self._hosts)
        half = n // 2
        pf = (float(gbps) * 1000.0) / n
        return [
            FlowDemand(
                flow_id=f"tr_{t_idx}_{i}",
                src=self._hosts[i],
                dst=self._hosts[(i + half) % n],
                demand_mbps=round(max(10.0, pf * float(self._rng.uniform(0.96, 1.04))), 2),
                duration_steps=1,
                is_burst=(gbps > 23.0),
            )
            for i in range(n)
        ]

    def _compute_reward(self, info: dict, active_cores: int) -> float:
        p_w = float(info["total_power_w"])
        p_max = max(1.0, float(info["max_power_w"]))
        energy_sav = (p_max - p_w) / p_max
        loss = float(info["packet_loss_rate"])
        d = float(info["avg_delay_ms"])
        util = float(info["max_utilization"])

        if self.reward_profile == "eco":
            d_pen = d / 2.2 + max(0.0, d - 3.3) * 12.0
            u_lo, u_hi = 0.40, 0.78
        else:  # exact Cont-27G-LowLat
            d_pen = d / 1.5 + max(0.0, d - 2.0) * 14.0
            u_lo, u_hi = 0.35, 0.62

        u_pen = 0.0
        if util < u_lo and active_cores > 2:
            u_pen = (u_lo - util) * 6.0
        elif util > u_hi and active_cores < 9:
            u_pen = (util - u_hi) * 10.0

        delta_c = abs(active_cores - self._prev_cores)
        sw_pen = (0.20 + 0.15 * delta_c) if delta_c > 0 else 0.0
        return float(energy_sav * 24.0 - loss * 400.0 - d_pen - u_pen - sw_pen)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self._rng = np.random.RandomState(int(seed))
        self._curve = self._generate_curve()
        self._t = 0
        self._prev_cores = 9
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        gbps = self._curve[min(self._t, len(self._curve) - 1)]
        demands = self._demands_for(gbps, self._t)
        obs, _, terminated, truncated, info = self.env.step(int(action), external_demands=demands)
        ac = len(info["active_cores"]) if isinstance(info["active_cores"], (list, tuple, set)) else int(info["active_cores"])
        reward = self._compute_reward(info, ac)
        self._prev_cores = ac
        self._t += 1
        truncated = bool(truncated or self._t >= self.episode_len)
        return obs, reward, bool(terminated), truncated, info


# ------------------------------------------------------------------ Traffic suites
def load_alibaba_test_gbps() -> np.ndarray:
    buckets: Dict[int, float] = {}
    with PAI_CSV.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                t = float(row["submit_time"])
                inst = max(1.0, float(row.get("num_inst") or 1.0))
                cpu = max(0.5, float(row.get("num_cpu") or 1.0))
                gpu = max(0.0, float(row.get("num_gpu") or 0.0))
                dur = max(1.0, min(3600.0, float(row.get("duration") or 10.0)))
            except (ValueError, TypeError):
                continue
            b = int(t // 600)
            buckets[b] = buckets.get(b, 0.0) + inst * (1.0 + 4.0 * gpu + 0.15 * cpu) * np.log1p(dur / 30.0)

    b_min, b_max = min(buckets), max(buckets)
    raw = np.array([buckets.get(b, 0.0) for b in range(b_min, b_max + 1)], dtype=np.float64)
    n = len(raw)
    train_end = int(n * 0.70)
    test_start = int(n * 0.85) + 4
    smooth = np.zeros_like(raw)
    smooth[0] = raw[0]
    for i in range(1, n):
        smooth[i] = 0.65 * raw[i] + 0.35 * smooth[i - 1]
    train_p98 = max(1e-6, float(np.percentile(smooth[:train_end], 98)))
    norm = np.clip(smooth / train_p98, 0.0, 1.0)
    return MIN_GBPS + (MAX_GBPS - MIN_GBPS) * np.power(norm[test_start:], 1.05)


def diurnal_curve(steps: int = 120) -> np.ndarray:
    t = np.linspace(0.0, 1.0, steps)
    return MIN_GBPS + (MAX_GBPS - MIN_GBPS) * (0.5 - 0.5 * np.cos(2.0 * np.pi * t))


def build_stride_demands(hosts: List[str], curve: np.ndarray, seed: int = 70001) -> List[List[FlowDemand]]:
    rng = np.random.RandomState(seed)
    n = len(hosts)
    half = n // 2
    seq = []
    for ti, g in enumerate(curve):
        pf = (float(g) * 1000.0) / n
        seq.append([
            FlowDemand(f"s_{ti}_{i}", hosts[i], hosts[(i + half) % n], round(max(10.0, pf * float(rng.uniform(0.96, 1.04))), 2), 1, float(g) > 23.0)
            for i in range(n)
        ])
    return seq


def build_perm_demands(hosts: List[str], curve: np.ndarray, seed: int = 70101) -> List[List[FlowDemand]]:
    """Random 1-to-1 inter-pod permutation changing every 6 steps (host TX/RX <= 850 Mbps)."""
    rng = np.random.RandomState(seed)
    n = len(hosts)
    pods = [hosts[i:i + 9] for i in range(0, n, 9)]
    seq = []
    perm_pairs: List[Tuple[str, str]] = []
    for ti, g in enumerate(curve):
        if ti % 6 == 0:
            srcs = list(hosts)
            dsts = []
            for p_idx in range(len(pods)):
                other_pod = (p_idx + int(rng.randint(1, len(pods)))) % len(pods)
                dsts.extend(rng.permutation(pods[other_pod]).tolist())
            perm_pairs = list(zip(srcs, dsts))
        weights = np.exp(rng.normal(0.0, 0.22, size=n))
        target_total = float(g) * 1000.0
        scaled = np.clip(weights / np.sum(weights) * target_total, 10.0, 850.0)
        seq.append([
            FlowDemand(f"p_{ti}_{i}", s, d, round(float(scaled[i]), 2), 1, float(g) > 23.0)
            for i, (s, d) in enumerate(perm_pairs)
        ])
    return seq


def build_hotspot_demands(hosts: List[str], curve: np.ndarray, seed: int = 70202) -> List[List[FlowDemand]]:
    """Asymmetric hotspot (2 hot pods x2.5, 25% elephant / 75% mice, host <= 850 Mbps)."""
    rng = np.random.RandomState(seed)
    n = len(hosts)
    half = n // 2
    seq = []
    for ti, g in enumerate(curve):
        w = np.ones(n, dtype=np.float64)
        for i in range(n):
            pod = i // 9
            if pod in (0, 3):
                w[i] *= 2.5
            if rng.rand() < 0.25:
                w[i] *= 3.0
        scaled = np.clip(w / np.sum(w) * (float(g) * 1000.0), 10.0, 850.0)
        seq.append([
            FlowDemand(f"h_{ti}_{i}", hosts[i], hosts[(i + half) % n], round(float(scaled[i]), 2), 1, float(g) > 23.0)
            for i in range(n)
        ])
    return seq


# ------------------------------------------------------------------ Fair baselines & eval
def calib_thresh_predict(obs: np.ndarray) -> int:
    # obs[-2] = total_demand / 10000.0 (1G link) -> convert back to Gbps
    gbps = float(obs[-2]) * 10.0
    if gbps < 6.5:
        return 1  # 2 cores
    if gbps < 13.0:
        return 3  # 4 cores
    if gbps < 21.0:
        return 5  # 7 cores
    return 6  # 8 cores


class UtilHysteresisPolicy:
    def __init__(self, n_core_feats: int = 9, n_link_feats: int = 162, up_thr: float = 0.65, dn_thr: float = 0.28):
        self.nc = n_core_feats
        self.nl = n_link_feats
        self.up_thr = up_thr
        self.dn_thr = dn_thr
        self.cur_action = 6

    def reset(self):
        self.cur_action = 6

    def predict(self, obs: np.ndarray) -> int:
        link_u = obs[self.nc:self.nc + self.nl]
        max_u = float(np.max(link_u)) if len(link_u) else 0.0
        if max_u > self.up_thr:
            self.cur_action = min(7, self.cur_action + 1)
        elif max_u < self.dn_thr:
            self.cur_action = max(1, self.cur_action - 1)
        return self.cur_action


class ElasticTreeGreedyPolicy:
    """Causal ElasticTree-Greedy (Heller et al., USENIX NSDI 2010) reference.

    Uses only observed t-1 link utilizations with target utilization 75%,
    15% safety headroom, and asymmetric downscale dwell (min_dwell=2).
    """

    def __init__(
        self,
        n_core_feats: int = 9,
        n_link_feats: int = 162,
        target_util: float = 0.75,
        headroom: float = 1.15,
        min_dwell: int = 2,
    ):
        self.nc = n_core_feats
        self.nl = n_link_feats
        self.target_util = target_util
        self.headroom = headroom
        self.min_dwell = min_dwell
        self.cur_action = 7
        self.steps_in_action = 0

    def reset(self):
        self.cur_action = 7
        self.steps_in_action = 0

    def predict(self, obs: np.ndarray) -> int:
        # obs[-2] = total_demand_mbps / 10000.0 (1G full-duplex k=6: 54 Gbps bisection = 6 Gbps/core)
        demand_gbps = float(obs[-2]) * 10.0 * self.headroom
        cap_per_core_gbps = 6.0 * self.target_util  # 4.5 Gbps effective target per core
        needed = max(2, min(9, int(np.ceil(demand_gbps / max(1e-6, cap_per_core_gbps)))))

        # Map needed cores -> smallest K6 action index >= needed
        target_action = 7
        for idx, c in enumerate(K6_CORES):
            if c >= needed:
                target_action = idx
                break

        link_u = obs[self.nc:self.nc + self.nl]
        max_u = float(np.max(link_u)) if len(link_u) else 0.0
        if max_u > self.target_util and target_action < min(7, self.cur_action + 1):
            target_action = min(7, self.cur_action + 1)

        if target_action > self.cur_action:
            # Scale-up immediately
            self.cur_action = target_action
            self.steps_in_action = 0
        elif target_action < self.cur_action and self.steps_in_action >= self.min_dwell:
            self.cur_action = target_action
            self.steps_in_action = 0
        else:
            self.steps_in_action += 1
        return self.cur_action


def make_env(max_steps: int = 162, training: bool = False) -> GreenNetworkEnv:
    env = GreenNetworkEnv(
        k=6,
        topology_type="fattree_k6",
        link_capacity_mbps=LINK_CAP_MBPS,
        green_mode="switch_sleep",
        max_steps_per_episode=max_steps,
        training_mode=training,
        use_safety_filter=False,
        reward_mode="physics_util",
        full_duplex=True,
        ecmp_mode="equal_split",
    )
    env.power_model = NetworkPowerModel(profile=SwitchPowerProfile())
    return env


def evaluate_policy(demands: List[List[FlowDemand]], predict_fn: Callable[[np.ndarray], int]) -> dict:
    env = make_env(max_steps=len(demands), training=False)
    obs, _ = env.reset(seed=70001)
    pw, opw, dl, ls, cores = [], [], [], [], []
    sla_v, dcore, prev_c = 0, 0, None
    for t in range(len(demands)):
        act = int(predict_fn(obs))
        obs, _, _, _, info = env.step(act, external_demands=demands[t])
        ac = len(info["active_cores"]) if isinstance(info["active_cores"], (list, tuple, set)) else int(info["active_cores"])
        pw.append(float(info["total_power_w"]))
        opw.append(float(info["ospf_power_w"]))
        dl.append(float(info["avg_delay_ms"]))
        ls.append(float(info["packet_loss_percent"]))
        cores.append(ac)
        if float(info["avg_delay_ms"]) > SLA_DELAY_MS or float(info["packet_loss_percent"]) > SLA_LOSS_PCT:
            sla_v += 1
        if prev_c is not None and ac != prev_c:
            dcore += abs(ac - prev_c)
        prev_c = ac

    mp, mop = float(np.mean(pw)), float(np.mean(opw))
    dem_np = np.array([sum(f.demand_mbps for f in step) for step in demands], dtype=np.float64)
    cor_np = np.array(cores, dtype=np.float64)
    corr = float(np.corrcoef(dem_np, cor_np)[0, 1]) if np.std(dem_np) > 1e-6 and np.std(cor_np) > 1e-6 else 0.0
    return {
        "savings_vs_ospf_eee_pct": round((mop - mp) / max(1e-6, mop) * 100.0, 2),
        "mean_delay_ms": round(float(np.mean(dl)), 3),
        "max_delay_ms": round(float(np.max(dl)), 3),
        "mean_loss_pct": round(float(np.mean(ls)), 4),
        "sla_violation_pct": round(sla_v / len(demands) * 100.0, 2),
        "corr_r": round(corr, 3),
        "core_delta": int(dcore),
        "unique_cores": sorted(set(cores)),
    }


def train_one(algo: str, seed: int, timesteps: int, burst_prob: float, reward_profile: str, out_dir: Path) -> Tuple[Path, float]:
    set_random_seed(seed)
    base_env = make_env(max_steps=120, training=True)
    env = Cont27GLowLatEnv(base_env, episode_len=120, burst_prob=burst_prob, reward_profile=reward_profile, seed=seed)
    t0 = time.time()
    if algo.upper() == "PPO":
        model = PPO(
            "MlpPolicy",
            env,
            seed=seed,
            learning_rate=3e-4,
            n_steps=256,
            batch_size=64,
            n_epochs=10,
            gamma=0.98,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            policy_kwargs={"net_arch": [128, 128]},
            device="cpu",
            verbose=0,
        )
    elif algo.upper() == "DQN":
        model = DQN(
            "MlpPolicy",
            env,
            seed=seed,
            learning_rate=3e-4,
            buffer_size=15000,
            learning_starts=min(500, max(64, timesteps // 4)),
            batch_size=64,
            gamma=0.98,
            train_freq=4,
            target_update_interval=250,
            exploration_fraction=0.25,
            exploration_final_eps=0.05,
            policy_kwargs={"net_arch": [128, 128]},
            device="cpu",
            verbose=0,
        )
    elif algo.upper() == "A2C":
        model = A2C(
            "MlpPolicy",
            env,
            seed=seed,
            learning_rate=7e-4,
            n_steps=16,
            gamma=0.98,
            gae_lambda=0.95,
            ent_coef=0.01,
            policy_kwargs={"net_arch": [128, 128]},
            device="cpu",
            verbose=0,
        )
    elif algo.upper() == "RPPO":
        if not HAS_SB3_CONTRIB:
            raise ImportError("RecurrentPPO requires sb3-contrib: pip install sb3-contrib")
        model = RecurrentPPO(
            "MlpLstmPolicy",
            env,
            seed=seed,
            learning_rate=3e-4,
            n_steps=256,
            batch_size=64,
            n_epochs=10,
            gamma=0.98,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            policy_kwargs={"net_arch": [128], "lstm_hidden_size": 128},
            device="cpu",
            verbose=0,
        )
    elif algo.upper() == "QRDQN":
        if not HAS_SB3_CONTRIB:
            raise ImportError("QRDQN requires sb3-contrib: pip install sb3-contrib")
        model = QRDQN(
            "MlpPolicy",
            env,
            seed=seed,
            learning_rate=3e-4,
            buffer_size=15000,
            learning_starts=min(500, max(64, timesteps // 4)),
            batch_size=64,
            gamma=0.98,
            train_freq=4,
            target_update_interval=250,
            exploration_fraction=0.25,
            exploration_final_eps=0.05,
            policy_kwargs={"net_arch": [128, 128]},
            device="cpu",
            verbose=0,
        )
    else:
        raise ValueError(f"Unsupported algo: {algo}")

    model.learn(total_timesteps=timesteps)
    elapsed = round(time.time() - t0, 1)
    model_path = out_dir / "models" / f"{algo.lower()}_seed{seed}.zip"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(model_path))
    return model_path, elapsed


def aggregate_seeds(rows: List[dict]) -> dict:
    keys = ["savings_vs_ospf_eee_pct", "mean_delay_ms", "max_delay_ms", "mean_loss_pct", "sla_violation_pct", "corr_r", "core_delta"]
    out = {}
    for k in keys:
        vals = np.array([float(r[k]) for r in rows], dtype=np.float64)
        out[k] = {"mean": round(float(np.mean(vals)), 3), "std": round(float(np.std(vals)), 3)}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Multi-seed PPO/A2C/DQN/RPPO/QRDQN training & 4-suite evaluation")
    p.add_argument("--algos", nargs="+", default=["PPO", "DQN"], choices=["PPO", "DQN", "A2C", "RPPO", "QRDQN"])
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 101, 202])
    p.add_argument("--timesteps", type=int, default=48000)
    p.add_argument("--burst-prob", type=float, default=0.0, help="Per-step upward jump probability during training")
    p.add_argument("--reward-profile", default="lowlat", choices=["lowlat", "eco"])
    p.add_argument("--out-dir", default=str(PROJECT_ROOT / "results" / "multiseed_compare"))
    p.add_argument("--smoke", action="store_true", help="Shorter evaluation horizon for quick sanity check")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    probe = make_env(max_steps=162)
    hosts = list(probe.topology.hosts)
    ali = load_alibaba_test_gbps()
    diur = diurnal_curve(24 if args.smoke else 120)
    if args.smoke:
        ali = ali[:24]

    suites = {
        "diurnal_27g": build_stride_demands(hosts, diur, seed=70001),
        "alibaba_27g": build_stride_demands(hosts, ali, seed=70001),
        "perm_diurnal": build_perm_demands(hosts, diur, seed=70101),
        "hotspot_alibaba": build_hotspot_demands(hosts, ali, seed=70202),
    }

    # Evaluate fair baselines once
    baselines: Dict[str, Dict[str, dict]] = {}
    for sname, sdem in suites.items():
        uh = UtilHysteresisPolicy()
        uh.reset()
        et = ElasticTreeGreedyPolicy()
        et.reset()
        baselines[sname] = {
            "OSPF (9/9)": evaluate_policy(sdem, lambda _o: 7),
            "ElasticTree-Greedy (NSDI'10)": evaluate_policy(sdem, et.predict),
            "Calib-Thresh (27G)": evaluate_policy(sdem, calib_thresh_predict),
            "Util-Hysteresis": evaluate_policy(sdem, uh.predict),
        }

    # Train & evaluate each algo across all seeds
    per_seed: Dict[str, Dict[str, List[dict]]] = {a: {s: [] for s in suites} for a in args.algos}
    train_times: Dict[str, List[float]] = {a: [] for a in args.algos}

    algo_cls_map = {"PPO": PPO, "DQN": DQN, "A2C": A2C, "RPPO": RecurrentPPO, "QRDQN": QRDQN}

    for algo in args.algos:
        for seed in args.seeds:
            print(f"[*] Training {algo} (seed={seed}, steps={args.timesteps}, burst_prob={args.burst_prob})...")
            mpath, secs = train_one(algo, seed, args.timesteps, args.burst_prob, args.reward_profile, out_dir)
            train_times[algo].append(secs)
            cls = algo_cls_map[algo]
            model = cls.load(str(mpath), device="cpu")
            for sname, sdem in suites.items():
                if algo == "RPPO":
                    state_box = [None]
                    ep_start_box = [np.ones((1,), dtype=bool)]

                    def _pred_rppo(o, m=model, sb=state_box, eb=ep_start_box):
                        act, st = m.predict(o, state=sb[0], episode_start=eb[0], deterministic=True)
                        sb[0] = st
                        eb[0] = np.zeros((1,), dtype=bool)
                        return int(act)

                    res = evaluate_policy(sdem, _pred_rppo)
                else:
                    res = evaluate_policy(sdem, lambda o, m=model: int(m.predict(o, deterministic=True)[0]))
                res["seed"] = seed
                per_seed[algo][sname].append(res)
            print(f"    done in {secs:.1f}s -> {mpath.name}")

    summary = {
        "config": {
            "algos": args.algos,
            "seeds": args.seeds,
            "timesteps": args.timesteps,
            "burst_prob": args.burst_prob,
            "reward_profile": args.reward_profile,
            "smoke": args.smoke,
        },
        "train_seconds": {a: round(float(np.mean(v)), 1) for a, v in train_times.items()},
        "baselines": baselines,
        "aggregated": {
            a: {s: aggregate_seeds(per_seed[a][s]) for s in suites}
            for a in args.algos
        },
        "per_seed": per_seed,
    }

    (out_dir / "multiseed_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write Markdown report
    lines = [
        "# GreenNet-RL Final — Çoklu-Seed PPO vs DQN Karşılaştırma Raporu",
        "",
        f"- **Algoritmalar:** `{args.algos}` | **Seeds:** `{args.seeds}` | **Adım:** `{args.timesteps}`",
        f"- **Ödül Profili:** `{args.reward_profile}` (`use_safety_filter=False`, `reward_mode=physics_util`) | **Burst Olasılığı:** `{args.burst_prob}`",
        "",
    ]
    for sname in suites:
        lines.append(f"## Senaryo: `{sname}`")
        lines.append("| Politika | Tasarruf (`vs OSPF+EEE`) | Ort. Gecikme (ms) | Kayıp (%) | SLA (%) | `r` | Core Δ |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for bname, bres in baselines[sname].items():
            lines.append(
                f"| **{bname}** | %{bres['savings_vs_ospf_eee_pct']:.2f} | {bres['mean_delay_ms']:.3f} "
                f"| %{bres['mean_loss_pct']:.4f} | %{bres['sla_violation_pct']:.2f} | {bres['corr_r']:.3f} | {bres['core_delta']} |"
            )
        for algo in args.algos:
            ag = summary["aggregated"][algo][sname]
            lines.append(
                f"| **{algo} ({len(args.seeds)} seed)** "
                f"| %{ag['savings_vs_ospf_eee_pct']['mean']:.2f} ± {ag['savings_vs_ospf_eee_pct']['std']:.2f} "
                f"| {ag['mean_delay_ms']['mean']:.3f} ± {ag['mean_delay_ms']['std']:.3f} "
                f"| %{ag['mean_loss_pct']['mean']:.4f} ± {ag['mean_loss_pct']['std']:.4f} "
                f"| %{ag['sla_violation_pct']['mean']:.2f} ± {ag['sla_violation_pct']['std']:.2f} "
                f"| {ag['corr_r']['mean']:.3f} ± {ag['corr_r']['std']:.3f} "
                f"| {ag['core_delta']['mean']:.1f} ± {ag['core_delta']['std']:.1f} |"
            )
        lines.append("")

    (out_dir / "MULTISEED_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[+] Saved: {out_dir / 'multiseed_summary.json'}")
    print(f"[+] Saved: {out_dir / 'MULTISEED_REPORT.md'}")


if __name__ == "__main__":
    main()

