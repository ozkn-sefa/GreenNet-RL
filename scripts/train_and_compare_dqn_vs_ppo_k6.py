#!/usr/bin/env python3
"""
Train a DQN counterpart for our Mininet-validated Fat-Tree k=6 (1 Gbps) Digital Twin
WITHOUT touching models/ppo_green_agent_fattree_k6.zip, and compare PPO vs DQN fairly
(use_shield=False) across:
  1. 120-step Diurnal cycle (seed=42)
  2. 8-band load sweep (matching our Mininet 8-band validation!)
  3. Burst / Pareto stress test
  4. Unseen Alibaba PAI 2020 + DCTCP real-trace window (162 steps)

Saves:
  - models/dqn_green_agent_fattree_k6.zip   (best/final DQN for Digital Twin)
  - models/dqn_k6_digital_twin/dqn_k6_{25k,50k,75k,100k}.zip
  - results/dqn_vs_ppo_k6_digital_twin/summary.json
  - results/dqn_vs_ppo_k6_digital_twin/dqn_vs_ppo_comparison.png
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.env.green_network_env import GreenNetworkEnv
from src.agents.baselines import OSPFBaselineAgent, StaticHeuristicAgent, ThresholdLoadAgent
from src.network.power_model import NetworkPowerModel, SwitchPowerProfile
from scripts.train_rlv3_normalized_k6 import (
    PAI_CSV, load_all_cdfs, load_alibaba_pai_series,
    normalize_and_split_trace, build_fixed_eval_demands, evaluate_policy_on_demands,
)

PPO_PROD_PATH = PROJECT_ROOT / "models" / "ppo_green_agent_fattree_k6.zip"
DQN_PROD_PATH = PROJECT_ROOT / "models" / "dqn_green_agent_fattree_k6.zip"
CKPT_DIR = PROJECT_ROOT / "models" / "dqn_k6_digital_twin"
RESULTS_DIR = PROJECT_ROOT / "results" / "dqn_vs_ppo_k6_digital_twin"

TOTAL_TIMESTEPS = 100_000
CHECKPOINT_STEPS = [25_000, 50_000, 75_000, 100_000]
LINK_CAPACITY_MBPS = 1000.0


def make_power_model() -> NetworkPowerModel:
    return NetworkPowerModel(
        profile=SwitchPowerProfile(
            model_name="1U-10G-DC-Switch (Arista 7050 / Nexus 93180 class)",
            chassis_base_power_w=140.0,
            switch_sleep_power_w=8.0,
            port_active_power_w=3.0,
            port_lpi_power_w=0.5,
            wakeup_energy_penalty_j=350.0,
            base_carbon_intensity_g_per_kwh=420.0,
        )
    )


def make_env(training_mode: bool = False, max_steps: int = 120) -> GreenNetworkEnv:
    env = GreenNetworkEnv(
        k=6,
        topology_type="fattree_k6",
        link_capacity_mbps=LINK_CAPACITY_MBPS,
        green_mode="switch_sleep",
        max_steps_per_episode=max_steps,
        training_mode=training_mode,
        use_safety_filter=False,
    )
    env.power_model = make_power_model()
    return env


class DQNStopCallback(BaseCallback):
    def __init__(self, stop_steps: List[int], save_dir: Path):
        super().__init__()
        self.stop_steps = sorted(stop_steps)
        self.save_dir = save_dir
        self.saved = set()
        self.t0 = time.time()
        self._ep_rew = 0.0
        self.ep_rewards: List[Tuple[int, float]] = []

    def _on_step(self) -> bool:
        self._ep_rew += float(self.locals["rewards"][0])
        if bool(self.locals["dones"][0]):
            self.ep_rewards.append((int(self.num_timesteps), round(self._ep_rew, 2)))
            self._ep_rew = 0.0
        for stop in self.stop_steps:
            if stop not in self.saved and self.num_timesteps >= stop:
                lbl = f"{stop // 1000}k"
                path = self.save_dir / f"dqn_k6_{lbl}"
                self.model.save(str(path))
                self.saved.add(stop)
                rec = [r for _, r in self.ep_rewards[-10:]]
                avg = float(np.mean(rec)) if rec else float("nan")
                print(f"  [DQN-DT] Checkpoint {lbl} saved -> {path}.zip | {time.time()-self.t0:.1f}s | recent10_ep_rew={avg:.1f}", flush=True)
        return True


def eval_diurnal(label: str, predict_fn, steps: int = 120, seed: int = 42, record_series: bool = False) -> Dict:
    env = make_env(training_mode=False, max_steps=steps)
    obs, _ = env.reset(seed=seed)
    powers, ospf_p, delays, losses, rewards, cores, demands = [], [], [], [], [], [], []
    toggles, prev_c = 0, None
    for _ in range(steps):
        act = int(predict_fn(obs))
        obs, rew, term, trunc, info = env.step(act)
        p = float(info.get("total_power_w", 0.0))
        op = float(info.get("ospf_power_w", p))
        d = float(info.get("avg_delay_ms", 0.0))
        l = float(info.get("packet_loss_percent", 0.0))
        ac_raw = info.get("active_cores", 0)
        ac = len(ac_raw) if isinstance(ac_raw, (list, tuple, set)) else int(ac_raw)
        dm = float(info.get("total_demand_mbps", 0.0))

        powers.append(p)
        ospf_p.append(op)
        delays.append(d)
        losses.append(l)
        rewards.append(float(rew))
        cores.append(ac)
        demands.append(dm)
        if prev_c is not None and ac != prev_c:
            toggles += abs(ac - prev_c)
        prev_c = ac
        if term or trunc:
            break

    mp, mo = float(np.mean(powers)), float(np.mean(ospf_p))
    sav = (mo - mp) / max(1e-9, mo) * 100.0
    out = {
        "label": label,
        "mean_power_w": round(mp, 1),
        "mean_ospf_power_w": round(mo, 1),
        "savings_vs_ospf_pct": round(sav, 2),
        "mean_delay_ms": round(float(np.mean(delays)), 3),
        "max_delay_ms": round(float(np.max(delays)), 3),
        "mean_loss_pct": round(float(np.mean(losses)), 4),
        "total_reward": round(float(np.sum(rewards)), 2),
        "mean_cores": round(float(np.mean(cores)), 2),
        "unique_cores": sorted(list(set(cores))),
        "core_switches_delta": int(toggles),
    }
    if record_series:
        out["series"] = {
            "demand_mbps": [round(x, 1) for x in demands],
            "power_w": [round(x, 1) for x in powers],
            "ospf_power_w": [round(x, 1) for x in ospf_p],
            "delay_ms": [round(x, 3) for x in delays],
            "active_cores": cores,
        }
    return out


def eval_8band_sweep(predict_fn, steps_per_band: int = 12) -> List[Dict]:
    """Sweeps intensity from very quiet (~60 Mbps) to Burst (~3.8 Gbps), mirroring Mininet 8-band test."""
    bands = [
        ("B1_VeryLow", 0.25, "diurnal", False),
        ("B2_Night", 0.35, "diurnal", False),
        ("B3_Light", 0.55, "diurnal", False),
        ("B4_Normal", 0.85, "diurnal", False),
        ("B5_MedHigh", 1.15, "diurnal", False),
        ("B6_Heavy", 1.55, "datacenter_pareto", False),
        ("B7_VeryHeavy", 2.00, "datacenter_pareto", False),
        ("B8_Burst", 2.40, "flash_crowd", True),
    ]
    rows = []
    for idx, (name, intensity, profile, burst) in enumerate(bands):
        env = make_env(training_mode=False, max_steps=steps_per_band + 5)
        obs, _ = env.reset(seed=60100 + idx)
        if hasattr(env.traffic_gen, "intensity"):
            env.traffic_gen.intensity = intensity
        if hasattr(env.traffic_gen, "profile"):
            env.traffic_gen.profile = profile
        if hasattr(env.traffic_gen, "burst_enabled"):
            env.traffic_gen.burst_enabled = burst

        cores, losses, delays, demands, savs = [], [], [], [], []
        for _ in range(steps_per_band):
            act = int(predict_fn(obs))
            obs, _, _, _, info = env.step(act)
            ac_raw = info.get("active_cores", 0)
            cores.append(len(ac_raw) if isinstance(ac_raw, (list, tuple, set)) else int(ac_raw))
            losses.append(float(info.get("packet_loss_percent", 0.0)))
            delays.append(float(info.get("avg_delay_ms", 0.0)))
            demands.append(float(info.get("total_demand_mbps", 0.0)))
            p = float(info.get("total_power_w", 0.0))
            op = float(info.get("ospf_power_w", p))
            savs.append((op - p) / max(1e-9, op) * 100.0)
        rows.append({
            "band": name,
            "mean_mbps": round(float(np.mean(demands)), 1),
            "mean_cores": round(float(np.mean(cores)), 2),
            "min_core": int(np.min(cores)),
            "max_core": int(np.max(cores)),
            "mean_savings_pct": round(float(np.mean(savs)), 2),
            "mean_delay_ms": round(float(np.mean(delays)), 3),
            "mean_loss_pct": round(float(np.mean(losses)), 4),
        })
    return rows


def plot_comparison(results: Dict, out_path: Path):
    C_OSPF, C_HEUR, C_THR, C_PPO, C_DQN = "#dc2626", "#d97706", "#7c3aed", "#059669", "#2563eb"
    diurnal = results["diurnal_120"]
    ali = results["alibaba_dctcp"]
    ppo_s = diurnal["PPO (Prod)"]["series"]
    dqn_s = diurnal["DQN (Best)"]["series"]
    ospf_s = diurnal["OSPF"]["series"]
    t = np.arange(len(ppo_s["demand_mbps"]))

    fig = plt.figure(figsize=(14.0, 9.0), dpi=160)
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1.0, 1.0, 1.15])

    # Row 0 Left: Diurnal Traffic + Active Cores
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.step(t, ospf_s["active_cores"], where="post", color=C_OSPF, ls="--", lw=1.2, label="OSPF (9/9)")
    ax0.step(t, ppo_s["active_cores"], where="post", color=C_PPO, lw=1.8, label="PPO (Üretim)")
    ax0.step(t, dqn_s["active_cores"], where="post", color=C_DQN, lw=1.6, alpha=0.9, label="DQN (Dijital İkiz)")
    ax0.set_ylim(0.5, 9.6); ax0.set_yticks([1, 2, 3, 4, 6, 7, 8, 9])
    ax0.set_ylabel("Aktif Core")
    ax0.set_title("1) Diurnal 120 Adım — Aktif Core Ölçeklenmesi")
    ax0.legend(loc="lower right", ncol=3, fontsize=8); ax0.grid(True, alpha=0.25)

    # Row 0 Right: Diurnal Power
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.plot(t, ospf_s["power_w"], color=C_OSPF, ls="--", lw=1.2, label="OSPF EEE (W)")
    ax1.plot(t, ppo_s["power_w"], color=C_PPO, lw=1.6, label="PPO (Üretim)")
    ax1.plot(t, dqn_s["power_w"], color=C_DQN, lw=1.5, alpha=0.9, label="DQN (Dijital İkiz)")
    ax1.set_ylabel("Güç (Watt)")
    ax1.set_title("2) Diurnal 120 Adım — Güç Tüketimi (3W/0.5W Profil)")
    ax1.legend(loc="lower right", ncol=3, fontsize=8); ax1.grid(True, alpha=0.25)

    # Row 1 Left: 8-Band Core Scaling
    ax2 = fig.add_subplot(gs[1, 0])
    bands = [r["band"] for r in results["eight_band"]["PPO (Prod)"]]
    xb = np.arange(len(bands))
    ax2.plot(xb, [r["mean_cores"] for r in results["eight_band"]["PPO (Prod)"]], "o-", color=C_PPO, lw=2.2, label="PPO (Üretim)")
    ax2.plot(xb, [r["mean_cores"] for r in results["eight_band"]["DQN (Best)"]], "s-", color=C_DQN, lw=2.2, label="DQN (Dijital İkiz)")
    ax2.axhline(9, color=C_OSPF, ls="--", lw=1.1, label="OSPF (9)")
    ax2.set_xticks(xb); ax2.set_xticklabels([b.split("_")[0] for b in bands], fontsize=8.5)
    ax2.set_ylim(0.5, 9.6); ax2.set_ylabel("Ort. Aktif Core")
    ax2.set_title("3) 8-Bant Yük Taraması (B1 Düşük → B8 Burst) Core Tepkisi")
    ax2.legend(fontsize=8); ax2.grid(True, alpha=0.25)

    # Row 1 Right: 4-Stop DQN Learning Curve vs PPO Prod
    ax3 = fig.add_subplot(gs[1, 1])
    st_lbl = ["25k", "50k", "75k", "100k"]
    xs = np.arange(len(st_lbl))
    dqn_ck = [results["dqn_checkpoints"][k] for k in st_lbl]
    ax3.plot(xs, [m["total_reward"] for m in dqn_ck], "s-", color=C_DQN, lw=2.2, ms=7, label="DQN Durakları (Diurnal)")
    ax3.axhline(diurnal["PPO (Prod)"]["total_reward"], color=C_PPO, ls="--", lw=1.8, label=f"PPO Üretim ({diurnal['PPO (Prod)']['total_reward']:.0f})")
    ax3.axhline(diurnal["Threshold"]["total_reward"], color=C_THR, ls="-.", lw=1.3, label=f"Threshold ({diurnal['Threshold']['total_reward']:.0f})")
    ax3.axhline(diurnal["OSPF"]["total_reward"], color=C_OSPF, ls=":", lw=1.2, label=f"OSPF ({diurnal['OSPF']['total_reward']:.0f})")
    for i, m in enumerate(dqn_ck):
        ax3.annotate(f"{m['total_reward']:.0f}", (xs[i], m["total_reward"]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, fontweight="bold", color=C_DQN)
    ax3.set_xticks(xs); ax3.set_xticklabels(st_lbl); ax3.set_ylabel("Toplam Ödül")
    ax3.set_title("4) DQN 4 Duraklı Eğitim Gelişimi vs. Üretim PPO")
    ax3.legend(fontsize=7.6, loc="best"); ax3.grid(True, alpha=0.25)

    # Row 2 Full: Side-by-side summary bars (Savings, Reward, Flapping)
    keys = ["OSPF", "Heuristic", "Threshold", "PPO (Prod)", "DQN (Best)"]
    disp = ["OSPF", "Heuristic", "Threshold", "PPO\n(Üretim)", "DQN\n(Dijital İkiz)"]
    x = np.arange(len(keys))
    w = 0.36

    ax4 = fig.add_subplot(gs[2, 0])
    ax4.bar(x - w/2, [diurnal[k]["savings_vs_ospf_pct"] for k in keys], w, color=C_PPO, label="Diurnal (120 Adım)")
    ax4.bar(x + w/2, [ali[k]["savings_vs_ospf_pct"] for k in keys], w, color=C_DQN, label="Alibaba + DCTCP (162 Adım)")
    ax4.set_xticks(x); ax4.set_xticklabels(disp, fontsize=8.5)
    ax4.set_ylabel("Net Tasarruf (%)")
    ax4.set_title("5) Enerji Tasarrufu Karşılaştırması (%)")
    ax4.legend(fontsize=8); ax4.grid(True, axis="y", alpha=0.25)

    ax5 = fig.add_subplot(gs[2, 1])
    ax5.bar(x - w/2, [diurnal[k]["core_switches_delta"] for k in keys], w, color=C_PPO, label="Diurnal (120 Adım)")
    ax5.bar(x + w/2, [ali[k]["core_switches_delta"] for k in keys], w, color=C_DQN, label="Alibaba + DCTCP (162 Adım)")
    ax5.set_xticks(x); ax5.set_xticklabels(disp, fontsize=8.5)
    ax5.set_ylabel("Core Değişim (Δ)")
    ax5.set_title("6) Switch Aç-Kapa / Flapping (Düşük = Daha Kararlı)")
    ax5.legend(fontsize=8); ax5.grid(True, axis="y", alpha=0.25)

    fig.suptitle("Fat-Tree k=6 (1 Gbps, Dijital İkiz) — Üretim PPO vs. Yeni DQN (Kalkansız)", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== 1) Training DQN on Digital Twin (Fat-Tree k=6, 1G, 100k steps, 4 stops) ===")
    print(f"    (Production PPO untouched at: {PPO_PROD_PATH})")
    train_env = make_env(training_mode=True, max_steps=120)
    dqn_model = DQN(
        "MlpPolicy",
        train_env,
        learning_rate=3e-4,
        buffer_size=30_000,
        learning_starts=1_000,
        batch_size=64,
        gamma=0.98,
        tau=1.0,
        train_freq=4,
        gradient_steps=1,
        target_update_interval=500,
        exploration_fraction=0.35,
        exploration_initial_eps=1.0,
        exploration_final_eps=0.05,
        policy_kwargs=dict(net_arch=[128, 128]),
        seed=42,
        device="cpu",
        verbose=0,
    )
    cb = DQNStopCallback(CHECKPOINT_STEPS, CKPT_DIR)
    dqn_model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=cb, progress_bar=False)
    print(f"    DQN training done in {time.time() - cb.t0:.1f}s")

    print("\n=== 2) Selecting Best DQN Checkpoint on Digital Twin Diurnal (seed=42) ===")
    dqn_ckpts = {}
    best_lbl, best_score = "100k", -1e18
    for stop in CHECKPOINT_STEPS:
        lbl = f"{stop // 1000}k"
        mdl = DQN.load(str(CKPT_DIR / f"dqn_k6_{lbl}.zip"), device="cpu")
        m = eval_diurnal(f"DQN {lbl}", lambda o, x=mdl: int(x.predict(o, deterministic=True)[0]), steps=120, seed=42)
        dqn_ckpts[lbl] = m
        print(f"  DQN {lbl:4s} | P={m['mean_power_w']:7.1f}W (sav {m['savings_vs_ospf_pct']:5.2f}%) | loss={m['mean_loss_pct']:.4f}% | R={m['total_reward']:8.2f} | cores={m['mean_cores']:.2f} {m['unique_cores']} | dC={m['core_switches_delta']}")
        # Prefer zero-loss, highest reward (tie-break by number of unique core levels used)
        score = m["total_reward"] - 500.0 * m["mean_loss_pct"] + 5.0 * len(m["unique_cores"])
        if score > best_score:
            best_score, best_lbl = score, lbl

    shutil.copy2(str(CKPT_DIR / f"dqn_k6_{best_lbl}.zip"), str(DQN_PROD_PATH))
    print(f"  => Best DQN checkpoint: {best_lbl} copied to {DQN_PROD_PATH}")

    print("\n=== 3) Side-by-Side Comparison: PPO (Prod) vs DQN (Best) vs Baselines ===")
    probe = make_env()
    ospf = OSPFBaselineAgent(env=probe)
    heur = StaticHeuristicAgent(env=probe)
    thr = ThresholdLoadAgent(low_thresh=0.10, high_thresh=0.35, env=probe)
    ppo_prod = PPO.load(str(PPO_PROD_PATH), device="cpu")
    dqn_best = DQN.load(str(DQN_PROD_PATH), device="cpu")

    agents = [
        ("OSPF", lambda o: int(ospf.predict(o))),
        ("Heuristic", lambda o: int(heur.predict(o))),
        ("Threshold", lambda o: int(thr.predict(o))),
        ("PPO (Prod)", lambda o: int(ppo_prod.predict(o, deterministic=True)[0])),
        ("DQN (Best)", lambda o: int(dqn_best.predict(o, deterministic=True)[0])),
    ]

    diurnal_res = {}
    print("  --- A) Diurnal 120 steps (seed=42) ---")
    for name, fn in agents:
        m = eval_diurnal(name, fn, steps=120, seed=42, record_series=(name in {"OSPF", "PPO (Prod)", "DQN (Best)"}))
        diurnal_res[name] = m
        print(f"    {name:11s} | P={m['mean_power_w']:7.1f}W (sav {m['savings_vs_ospf_pct']:5.2f}%) | d={m['mean_delay_ms']:.3f}ms | loss={m['mean_loss_pct']:.4f}% | R={m['total_reward']:9.2f} | cores={m['mean_cores']:.2f} {m['unique_cores']} | dC={m['core_switches_delta']}")

    print("  --- B) Alibaba PAI 2020 + DCTCP (162 unseen steps) ---")
    cdfs = load_all_cdfs()
    raw, _ = load_alibaba_pai_series(PAI_CSV)
    split = normalize_and_split_trace(raw)
    dems_dctcp = build_fixed_eval_demands(list(probe.topology.hosts), split["test"], cdfs["DCTCP"], seed=70001, tag="dt_cmp")
    ali_res = {}
    for name, fn in agents:
        m = evaluate_policy_on_demands(name, dems_dctcp, lambda o, e, f=fn: f(o))
        ali_res[name] = m
        print(f"    {name:11s} | P={m['mean_power_w']:7.1f}W (sav {m['savings_vs_ospf_pct']:5.2f}%) | d={m['mean_delay_ms']:.3f}ms | loss={m['mean_loss_pct']:.4f}% | R={m['total_reward']:9.2f} | cores={m['mean_cores']:.2f} {m['unique_cores']} | dC={m['core_switches_delta']}")

    print("  --- C) 8-Band Load Sweep (B1 VeryLow -> B8 Burst) ---")
    eight_band = {
        "PPO (Prod)": eval_8band_sweep(lambda o: int(ppo_prod.predict(o, deterministic=True)[0])),
        "DQN (Best)": eval_8band_sweep(lambda o: int(dqn_best.predict(o, deterministic=True)[0])),
    }
    for bp, bd in zip(eight_band["PPO (Prod)"], eight_band["DQN (Best)"]):
        print(f"    {bp['band']:12s} (~{bp['mean_mbps']:6.0f} Mbps) | PPO: {bp['mean_cores']:4.2f} cores (loss {bp['mean_loss_pct']:.3f}%) | DQN: {bd['mean_cores']:4.2f} cores (loss {bd['mean_loss_pct']:.3f}%)")

    summary = {
        "best_dqn_checkpoint": best_lbl,
        "dqn_train_seconds": round(time.time() - cb.t0, 1),
        "dqn_checkpoints": dqn_ckpts,
        "diurnal_120": diurnal_res,
        "alibaba_dctcp": ali_res,
        "eight_band": eight_band,
    }
    out_json = RESULTS_DIR / "summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    out_png = RESULTS_DIR / "dqn_vs_ppo_comparison.png"
    plot_comparison(summary, out_png)
    print(f"\nSaved: {out_json}")
    print(f"Saved: {out_png}")


if __name__ == "__main__":
    main()

