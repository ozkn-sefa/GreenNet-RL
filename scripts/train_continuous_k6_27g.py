#!/usr/bin/env python3
"""CONTINUOUS-Traffic Real Full-Duplex Fat-Tree k=6 (1 Gbps, 1.5 -> 27 Gbps) — Pure PPO.

Key fix: REMOVES unrealistic 'uniform' 3->35 Gbps single-step teleportation from training!
Uses ONLY realistic continuous workloads:
  - Smooth diurnal waves (1.5 -> 27 -> 1.5 Gbps)
  - Gradual ramps
  - Held staircase plateaus (10 steps/level so PPO learns exact core count per load!)
  - Bounded random walk (max +/-12% change per step)

NO lookup table, NO shield, NO SafeFilter.
Real 1 Gbps full-duplex Ethernet + equal_split ECMP.

Outputs:
  - models/continuous_k6_27g/ppo_cont_27g.zip
  - models/continuous_k6_27g/vecnorm.pkl
  - results/continuous_k6_27g/summary.json
  - results/continuous_k6_27g/continuous_27g_proof.png
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.env.green_network_env import GreenNetworkEnv
from src.network.power_model import NetworkPowerModel, SwitchPowerProfile
from src.network.traffic import FlowDemand

LINK_CAP_MBPS = 1000.0
MIN_GBPS = 1.5
MAX_GBPS = 27.0

MODELS_DIR = PROJECT_ROOT / "models" / "continuous_k6_27g"
RESULTS_DIR = PROJECT_ROOT / "results" / "continuous_k6_27g"
PAI_CSV = PROJECT_ROOT / "data" / "alibaba" / "pai_job_no_estimate_100K.csv"


def make_fd_demands(
    hosts: List[str],
    total_gbps: float,
    rng: np.random.RandomState,
    tag: str,
    jitter_amp: float = 0.03,
) -> List[FlowDemand]:
    total_mbps = float(np.clip(total_gbps * 1000.0, 1000.0, 27500.0))
    n = len(hosts)
    half = n // 2
    pf = total_mbps / n
    return [
        FlowDemand(
            flow_id=f"{tag}_{i}",
            src=hosts[i],
            dst=hosts[(i + half) % n],
            demand_mbps=round(max(10.0, pf * float(rng.uniform(1.0 - jitter_amp, 1.0 + jitter_amp))), 2),
            duration_steps=1,
            is_burst=(total_gbps > 23.0),
        )
        for i in range(n)
    ]


def continuous_reward(info: dict, action_changed: bool, switch_wakeups: int) -> float:
    """Clean lookup-table-free reward: strong energy savings + utilization band [0.40..0.78] + 0% loss."""
    active_cores = len(info["active_cores"]) if isinstance(info["active_cores"], (list, tuple, set)) else int(info["active_cores"])
    total_cores = 9.0
    u = float(info.get("max_utilization", 0.0))
    loss_rate = float(info.get("packet_loss_percent", 0.0)) / 100.0
    delay_ms = float(info.get("avg_delay_ms", 0.0))

    energy_r = ((total_cores - active_cores) / total_cores) * 24.0
    loss_p = loss_rate * 400.0
    delay_p = (delay_ms / 2.2) + max(0.0, delay_ms - 3.3) * 12.0

    # Pure utilization sweet spot [0.40 .. 0.78] — ZERO lookup table, ZERO Mbps!
    waste_p = ((0.40 - u) / 0.40) * (active_cores - 1) * 2.2 if (active_cores > 1 and u < 0.40) else 0.0
    hot_p = min(3.0, (u - 0.78) / 0.22) * 12.0 if (active_cores < int(total_cores) and u > 0.78) else 0.0

    sw_p = (0.20 if action_changed else 0.0) + 0.15 * float(switch_wakeups)
    return float(energy_r - loss_p - delay_p - waste_p - hot_p - sw_p)


class ContinuousK627GEnv(gym.Wrapper):
    """NO teleportation: smooth waves, ramps, held staircases, and bounded +/-12% random walk."""

    def __init__(self, episode_len: int = 120, seed: int = 42) -> None:
        base = GreenNetworkEnv(
            k=6,
            topology_type="fattree_k6",
            link_capacity_mbps=LINK_CAP_MBPS,
            green_mode="switch_sleep",
            max_steps_per_episode=episode_len,
            training_mode=True,
            use_safety_filter=False,
            reward_mode="physics_util",
            full_duplex=True,
            ecmp_mode="equal_split",
        )
        base.power_model = NetworkPowerModel(profile=SwitchPowerProfile())
        super().__init__(base)
        self.hosts = list(base.topology.hosts)
        self.episode_len = episode_len
        self._rng = np.random.RandomState(seed)
        self._ep = 0
        self._step_i = 0
        self._mode = "wave"
        self._phase = 0.0
        self._walk_g = 10.0
        self._prev_act: Optional[int] = None
        self._prev_cores = 9

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self._rng = np.random.RandomState(int(seed))
        self._ep += 1
        self._step_i = 0
        self._mode = str(self._rng.choice(["wave", "stairs", "ramp", "random_walk"]))
        self._phase = float(self._rng.uniform(0.0, 2.0 * np.pi))
        self._walk_g = float(self._rng.uniform(2.0, 24.0))
        self._prev_act = None
        self._prev_cores = 9
        obs, info = self.env.reset(seed=int(self._rng.randint(0, 50_000)))
        return obs, info

    def _next_gbps(self) -> float:
        t = self._step_i
        if self._mode == "wave":
            frac = 0.5 * (1.0 + np.sin(2.0 * np.pi * (t / self.episode_len) + self._phase))
            return float(MIN_GBPS + (MAX_GBPS - MIN_GBPS) * frac)
        if self._mode == "stairs":
            levels = [1.8, 3.8, 6.5, 9.5, 13.0, 17.0, 21.5, 26.5]
            return float(levels[(t // 10) % len(levels)] * self._rng.uniform(0.96, 1.04))
        if self._mode == "ramp":
            frac = abs((t / (self.episode_len * 0.5)) - 1.0)
            return float(MIN_GBPS + (MAX_GBPS - MIN_GBPS) * (1.0 - frac))
        # Bounded continuous random walk (max +/-12% per step — NO 3->35G teleportation!)
        self._walk_g = float(np.clip(self._walk_g * self._rng.uniform(0.88, 1.12), MIN_GBPS, MAX_GBPS))
        return self._walk_g

    def step(self, action):
        gbps = self._next_gbps()
        dems = make_fd_demands(self.hosts, gbps, self._rng, f"ct_{self._ep}_{self._step_i}")
        self._step_i += 1
        obs, _, term, trunc, info = self.env.step(int(action), external_demands=dems)
        ac = len(info["active_cores"]) if isinstance(info["active_cores"], (list, tuple, set)) else int(info["active_cores"])
        act_changed = self._prev_act is not None and int(action) != self._prev_act
        wakeups = max(0, ac - self._prev_cores)
        reward = continuous_reward(info, act_changed, wakeups)
        self._prev_act = int(action)
        self._prev_cores = ac
        if self._step_i >= self.episode_len:
            trunc = True
        return obs, reward, term, trunc, info


class LogCB(BaseCallback):
    def __init__(self, every: int = 12_000) -> None:
        super().__init__()
        self.every = every
        self.nxt = every
        self.t0 = time.time()
        self._er = 0.0
        self.ers: List[float] = []

    def _on_step(self) -> bool:
        self._er += float(self.locals["rewards"][0])
        if bool(self.locals["dones"][0]):
            self.ers.append(self._er)
            self._er = 0.0
        if self.num_timesteps >= self.nxt:
            dt = time.time() - self.t0
            r10 = float(np.mean(self.ers[-10:])) if self.ers else float("nan")
            print(f"  [PPO-Cont27G] step={self.num_timesteps:6d} | elapsed={dt:5.1f}s | fps={self.num_timesteps / max(1e-6, dt):5.1f} | r10={r10:6.2f}", flush=True)
            self.nxt += self.every
        return True


def build_diurnal_27g(hosts: List[str], seed: int = 42) -> List[List[FlowDemand]]:
    rng = np.random.RandomState(seed)
    t = np.arange(120)
    gbps = 1.5 + 25.5 * 0.5 * (1.0 + np.sin(2.0 * np.pi * t / 120.0 - np.pi / 2.0))
    return [make_fd_demands(hosts, float(g), rng, f"dc_{i}", jitter_amp=0.03) for i, g in enumerate(gbps)]


def build_alibaba_27g(hosts: List[str], seed: int = 70001) -> List[List[FlowDemand]]:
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
    train_end = int(len(raw) * 0.70)
    test_start = int(len(raw) * 0.85) + 4
    smooth = np.zeros_like(raw)
    smooth[0] = raw[0]
    for i in range(1, len(raw)):
        smooth[i] = 0.65 * raw[i] + 0.35 * smooth[i - 1]
    p98 = max(1e-6, float(np.percentile(smooth[:train_end], 98)))
    norm = np.clip(smooth / p98, 0.0, 1.0)
    gbps = 1.5 + 25.5 * np.power(norm[test_start:], 1.05)
    rng = np.random.RandomState(seed)
    return [make_fd_demands(hosts, float(g), rng, f"ac_{i}", jitter_amp=0.04) for i, g in enumerate(gbps)]


def evaluate(label: str, demands: List[List[FlowDemand]], predict_fn) -> dict:
    env = GreenNetworkEnv(
        k=6, topology_type="fattree_k6", link_capacity_mbps=LINK_CAP_MBPS,
        green_mode="switch_sleep", max_steps_per_episode=len(demands),
        training_mode=False, use_safety_filter=False, reward_mode="physics_util",
        full_duplex=True, ecmp_mode="equal_split",
    )
    env.power_model = NetworkPowerModel(profile=SwitchPowerProfile())
    obs, _ = env.reset(seed=70001)
    dem, pw, opw, mpw, dl, ls, utils, cores = [], [], [], [], [], [], [], []
    dcore = 0
    prev_c = None
    for t in range(len(demands)):
        act = int(predict_fn(obs))
        obs, _, _, _, info = env.step(act, external_demands=demands[t])
        dem.append(float(info["total_demand_mbps"]))
        pw.append(float(info["total_power_w"]))
        opw.append(float(info["ospf_power_w"]))
        mpw.append(float(info["max_power_w"]))
        dl.append(float(info["avg_delay_ms"]))
        ls.append(float(info["packet_loss_percent"]))
        utils.append(float(info["max_utilization"]) * 100.0)
        ac = len(info["active_cores"]) if isinstance(info["active_cores"], (list, tuple, set)) else int(info["active_cores"])
        cores.append(ac)
        if prev_c is not None and ac != prev_c:
            dcore += abs(ac - prev_c)
        prev_c = ac

    d_np, c_np = np.asarray(dem), np.asarray(cores)
    corr = float(np.corrcoef(d_np, c_np)[0, 1]) if np.std(d_np) > 1e-6 and np.std(c_np) > 1e-6 else 0.0
    q33, q66 = np.percentile(d_np, [33.3, 66.7])
    mp, mop, mmp = float(np.mean(pw)), float(np.mean(opw)), float(np.mean(mpw))
    return {
        "label": label,
        "mean_power_w": round(mp, 1),
        "savings_vs_ospf_eee_pct": round((mop - mp) / mop * 100.0, 2),
        "savings_vs_max_chassis_pct": round((mmp - mp) / mmp * 100.0, 2),
        "saved_w_vs_ospf": round(mop - mp, 1),
        "mean_delay_ms": round(float(np.mean(dl)), 3),
        "max_delay_ms": round(float(np.max(dl)), 3),
        "mean_loss_pct": round(float(np.mean(ls)), 4),
        "max_util_pct": round(float(np.max(utils)), 1),
        "low_cores": round(float(np.mean(c_np[d_np <= q33])), 2),
        "mid_cores": round(float(np.mean(c_np[(d_np > q33) & (d_np <= q66)])), 2),
        "high_cores": round(float(np.mean(c_np[d_np > q66])), 2),
        "corr_r": round(corr, 3),
        "unique_cores": sorted(set(cores)),
        "core_switches_delta": int(dcore),
        "series": {
            "demand_gbps": [round(x / 1000.0, 2) for x in dem],
            "active_cores": cores,
            "power_w": [round(x, 1) for x in pw],
            "ospf_power_w": [round(x, 1) for x in opw],
            "delay_ms": [round(x, 3) for x in dl],
        },
    }


def probe_ladder(model: PPO, hosts: List[str]) -> List[dict]:
    env = GreenNetworkEnv(
        k=6, topology_type="fattree_k6", link_capacity_mbps=LINK_CAP_MBPS,
        use_safety_filter=False, reward_mode="physics_util", full_duplex=True, ecmp_mode="equal_split",
    )
    rng = np.random.RandomState(42)
    rows = []
    for g in [1.5, 3.0, 4.5, 7.0, 10.0, 14.0, 18.0, 22.0, 27.0]:
        obs, _ = env.reset(seed=42)
        d = make_fd_demands(hosts, g, rng, f"lc_{g}", jitter_amp=0.02)
        for _ in range(12):
            act = int(model.predict(obs, deterministic=True)[0])
            obs, _, _, _, info = env.step(act, external_demands=d)
        ac = len(info["active_cores"])
        row = {"gbps": g, "cores": ac, "delay_ms": round(float(info["avg_delay_ms"]), 2), "loss_pct": round(float(info["packet_loss_percent"]), 4), "util_pct": round(float(info["max_utilization"]) * 100.0, 1)}
        rows.append(row)
        print(f"  {g:4.1f} G -> {ac} core | d={row['delay_ms']:4.2f} ms | U={row['util_pct']:4.1f}% | L={row['loss_pct']:.4f}%", flush=True)
    return rows


def plot_results(data: dict, out_png: Path) -> None:
    day = data["suites"]["diurnal_27g"]
    ali = data["suites"]["alibaba_27g"]
    fig, axes = plt.subplots(4, 2, figsize=(13.8, 10.6), dpi=160, sharex="col")

    for col, (suite, title) in enumerate([
        (day, "A) Gece–Gündüz Döngüsü (1.5 → 27.0 → 1.5 Gbps)"),
        (ali, "B) Alibaba PAI 2020 Test (1.5 → 27.0 Gbps, Zero-Shot)"),
    ]):
        t = np.arange(len(suite["OSPF"]["series"]["demand_gbps"]))
        dem = suite["OSPF"]["series"]["demand_gbps"]
        axes[0, col].fill_between(t, 0, dem, color="#bae6fd", alpha=0.5)
        axes[0, col].plot(t, dem, color="#0284c7", lw=1.7, label="Trafik (Gbps)")
        axes[0, col].set_ylabel("Trafik (Gbps)")
        axes[0, col].set_title(title)
        axes[0, col].grid(True, alpha=0.25)
        axes[0, col].legend(loc="upper right", fontsize=8)

        ppo = suite["PPO Cont-27G"]
        axes[1, col].step(t, suite["OSPF"]["series"]["active_cores"], where="post", color="#dc2626", ls="--", lw=1.2, label="OSPF (9/9)")
        axes[1, col].step(t, ppo["series"]["active_cores"], where="post", color="#059669", lw=2.2, label=f"PPO Cont-27G (r={ppo['corr_r']:.3f}, Δ={ppo['core_switches_delta']})")
        axes[1, col].set_ylabel("Aktif Core")
        axes[1, col].set_ylim(0.5, 9.6)
        axes[1, col].set_yticks([1, 2, 3, 4, 6, 7, 8, 9])
        axes[1, col].grid(True, alpha=0.25)
        axes[1, col].legend(loc="lower right", fontsize=7.8)

        op = suite["OSPF"]["series"]["ospf_power_w"]
        pp = ppo["series"]["power_w"]
        axes[2, col].plot(t, op, color="#dc2626", ls="--", lw=1.3, label="OSPF (EEE-aware)")
        axes[2, col].plot(t, pp, color="#059669", lw=1.9, label=f"PPO Cont-27G (%{ppo['savings_vs_ospf_eee_pct']:.2f} net / -{ppo['saved_w_vs_ospf']:.0f} W)")
        axes[2, col].fill_between(t, pp, op, where=np.array(op) >= np.array(pp), color="#10b981", alpha=0.22)
        axes[2, col].set_ylabel("Güç (W)")
        axes[2, col].grid(True, alpha=0.25)
        axes[2, col].legend(loc="lower right", fontsize=7.8)

        axes[3, col].plot(t, suite["OSPF"]["series"]["delay_ms"], color="#dc2626", ls="--", lw=1.2, label=f"OSPF (ort {suite['OSPF']['mean_delay_ms']:.2f} ms)")
        axes[3, col].plot(t, ppo["series"]["delay_ms"], color="#059669", lw=1.7, label=f"PPO Cont-27G (ort {ppo['mean_delay_ms']:.2f} ms | %{ppo['mean_loss_pct']:.4f} kayıp)")
        axes[3, col].axhline(3.5, color="#b91c1c", ls=":", lw=1.0, label="SLA (3.5 ms)")
        axes[3, col].set_ylabel("Gecikme (ms)")
        axes[3, col].set_xlabel("Adım (t)")
        axes[3, col].grid(True, alpha=0.25)
        axes[3, col].legend(loc="upper right", fontsize=7.6)

    fig.suptitle(
        "IŞINLANMASIZ SÜREKLİ TRAFİK PPO (1.5 → 27 Gbps, 1 Gbps Full-Duplex k=6, Tablosuz & Kalkansız)",
        fontsize=12.0,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=48_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Training CONTINUOUS-Traffic Pure PPO (NO teleportation, NO lookup, NO shield) ===", flush=True)
    vec_env = DummyVecEnv([lambda: ContinuousK627GEnv(episode_len=120, seed=args.seed)])
    vec_env = VecNormalize(vec_env, norm_obs=False, norm_reward=True, clip_obs=10.0)

    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=128,
        n_epochs=6,
        gamma=0.98,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.03,
        policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])),
        seed=args.seed,
        device="cpu",
        verbose=0,
    )
    t0 = time.time()
    model.learn(total_timesteps=args.timesteps, callback=LogCB(12_000), progress_bar=False)
    train_s = time.time() - t0
    model.save(str(MODELS_DIR / "ppo_cont_27g"))
    vec_env.save(str(MODELS_DIR / "vecnorm.pkl"))
    print(f"[+] Training complete in {train_s:.1f}s\n", flush=True)

    hosts = list(vec_env.envs[0].hosts)
    print("--- Steady-State Core Ladder (1.5 -> 27 Gbps) ---", flush=True)
    ladder = probe_ladder(model, hosts)
    print("", flush=True)

    suites = {}
    for skey, dems in [("diurnal_27g", build_diurnal_27g(hosts)), ("alibaba_27g", build_alibaba_27g(hosts))]:
        print(f"--- Suite: {skey} ---", flush=True)
        suites[skey] = {
            "OSPF": evaluate("OSPF", dems, lambda o: 7),
            "PPO Cont-27G": evaluate("PPO Cont-27G", dems, lambda o: int(model.predict(o, deterministic=True)[0])),
        }
        for k, r in suites[skey].items():
            print(
                f"  {k:14s} | L/M/H={r['low_cores']:.1f}/{r['mid_cores']:.1f}/{r['high_cores']:.1f} "
                f"| r={r['corr_r']:6.3f} | uniq={str(r['unique_cores']):24s} "
                f"| vsEEE={r['savings_vs_ospf_eee_pct']:5.2f}% | vsMax={r['savings_vs_max_chassis_pct']:5.2f}% "
                f"| d={r['mean_delay_ms']:.3f}ms (max {r['max_delay_ms']:.2f}) | L={r['mean_loss_pct']:.4f}% | dCore={r['core_switches_delta']:3d}",
                flush=True,
            )
        print("", flush=True)

    out_json = RESULTS_DIR / "summary.json"
    out_png = RESULTS_DIR / "continuous_27g_proof.png"
    payload = {
        "topology": "fattree_k6",
        "training_traffic": "continuous_only (wave, stairs, ramp, bounded_random_walk +/-12%) - NO uniform teleport",
        "reward": "energy*24 - loss*400 - (d/2.2 + max(0,d-3.3)*12) - util_band[0.40..0.78] - sw(0.20/0.15)",
        "timesteps": args.timesteps,
        "train_seconds": round(train_s, 1),
        "ladder": ladder,
        "suites": suites,
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_results(payload, out_png)
    print(f"[+] Saved JSON: {out_json}", flush=True)
    print(f"[+] Saved PNG : {out_png}", flush=True)


if __name__ == "__main__":
    main()

