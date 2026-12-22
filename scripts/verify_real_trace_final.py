#!/usr/bin/env python3
"""Standalone Reproducible Verification on Real Alibaba PAI 2020 Fluctuation Curve.

Uses ONLY local files inside GreenNet-RL-Final/:
  - Trace : data/alibaba/pai_job_no_estimate_100K.csv (100,000 real jobs)
  - Split : Strict chronological 70% train / 4-bin embargo / 15% val / 4-bin embargo / 15% UNSEEN test
  - Scale : Fit p98 strictly on TRAIN split -> calibrated to 1.5 .. 27.0 Gbps
            on real 1 Gbps full-duplex Fat-Tree k=6 (54 Gbps exact bisection, equal_split ECMP)
  - Models: Zero lookup table, zero safety filter / shield!
            Compares OSPF (9/9), Static Heuristic, Threshold Rule,
            PPO Cont-27G, and PPO Cont-27G-LowLat side-by-side.

Outputs:
  - results/final_verification/verification_results.json
  - results/final_verification/real_trace_verification.png
  - results/final_verification/VERIFICATION_REPORT.md
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Callable, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.baselines import OSPFBaselineAgent, StaticHeuristicAgent, ThresholdLoadAgent
from src.env.green_network_env import GreenNetworkEnv
from src.network.power_model import NetworkPowerModel, SwitchPowerProfile
from src.network.traffic import FlowDemand

PAI_CSV = PROJECT_ROOT / "data" / "alibaba" / "pai_job_no_estimate_100K.csv"
OUT_DIR = PROJECT_ROOT / "results" / "final_verification"

LINK_CAP_MBPS = 1000.0
MIN_GBPS = 1.5
MAX_GBPS = 27.0
BUCKET_S = 600
EMBARGO_BINS = 4
SLA_DELAY_MS = 3.5
SLA_LOSS_PCT = 1.0


def load_unseen_alibaba_fluctuation(csv_path: Path) -> Dict[str, object]:
    """Load real Alibaba PAI 2020 job intensity and extract unseen last 15% test curve."""
    buckets: Dict[int, float] = {}
    job_count = 0
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                t = float(row["submit_time"])
                inst = max(1.0, float(row.get("num_inst") or 1.0))
                cpu = max(0.5, float(row.get("num_cpu") or 1.0))
                gpu = max(0.0, float(row.get("num_gpu") or 0.0))
                dur = max(1.0, min(3600.0, float(row.get("duration") or 10.0)))
            except (ValueError, TypeError):
                continue
            job_count += 1
            b = int(t // BUCKET_S)
            buckets[b] = buckets.get(b, 0.0) + inst * (1.0 + 4.0 * gpu + 0.15 * cpu) * np.log1p(dur / 30.0)

    b_min, b_max = min(buckets), max(buckets)
    raw = np.array([buckets.get(b, 0.0) for b in range(b_min, b_max + 1)], dtype=np.float64)
    n = len(raw)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)
    test_start = val_end + EMBARGO_BINS

    smooth = np.zeros_like(raw)
    smooth[0] = raw[0]
    for i in range(1, n):
        smooth[i] = 0.65 * raw[i] + 0.35 * smooth[i - 1]

    # Scaler fit STRICTLY on train split (zero data leakage)
    train_p98 = max(1e-6, float(np.percentile(smooth[:train_end], 98)))
    norm = np.clip(smooth / train_p98, 0.0, 1.0)
    test_gbps = MIN_GBPS + (MAX_GBPS - MIN_GBPS) * np.power(norm[test_start:], 1.05)

    return {
        "jobs_parsed": job_count,
        "total_bins": n,
        "train_bins": train_end,
        "val_bins": val_end - (train_end + EMBARGO_BINS),
        "test_bins": len(test_gbps),
        "embargo_bins": EMBARGO_BINS,
        "train_p98_raw": round(train_p98, 2),
        "test_gbps": test_gbps,
    }


def build_demands_from_gbps_curve(hosts: List[str], gbps_curve: np.ndarray, seed: int = 70001) -> List[List[FlowDemand]]:
    rng = np.random.RandomState(seed)
    n = len(hosts)
    half = n // 2
    seq: List[List[FlowDemand]] = []
    for t_idx, g in enumerate(gbps_curve):
        pf = (float(g) * 1000.0) / n
        seq.append([
            FlowDemand(
                flow_id=f"ali_final_{t_idx}_{i}",
                src=hosts[i],
                dst=hosts[(i + half) % n],
                demand_mbps=round(max(10.0, pf * float(rng.uniform(0.96, 1.04))), 2),
                duration_steps=1,
                is_burst=(float(g) > 23.0),
            )
            for i in range(n)
        ])
    return seq


def evaluate(label: str, demands: List[List[FlowDemand]], predict_fn: Callable[[np.ndarray], int]) -> dict:
    env = GreenNetworkEnv(
        k=6,
        topology_type="fattree_k6",
        link_capacity_mbps=LINK_CAP_MBPS,
        green_mode="switch_sleep",
        max_steps_per_episode=len(demands),
        training_mode=False,
        use_safety_filter=False,
        reward_mode="physics_util",
        full_duplex=True,
        ecmp_mode="equal_split",
    )
    env.power_model = NetworkPowerModel(profile=SwitchPowerProfile())
    obs, _ = env.reset(seed=70001)

    dem, pw, opw, mpw, dl, ls, utils, cores = [], [], [], [], [], [], [], []
    sla_v = 0
    dcore = 0
    prev_c = None
    for t in range(len(demands)):
        act = int(predict_fn(obs))
        obs, _, _, _, info = env.step(act, external_demands=demands[t])
        d_mbps = float(info["total_demand_mbps"])
        p_w = float(info["total_power_w"])
        op_w = float(info["ospf_power_w"])
        mp_w = float(info["max_power_w"])
        d_ms = float(info["avg_delay_ms"])
        l_pct = float(info["packet_loss_percent"])
        u_pct = float(info["max_utilization"]) * 100.0
        ac = len(info["active_cores"]) if isinstance(info["active_cores"], (list, tuple, set)) else int(info["active_cores"])

        dem.append(d_mbps)
        pw.append(p_w)
        opw.append(op_w)
        mpw.append(mp_w)
        dl.append(d_ms)
        ls.append(l_pct)
        utils.append(u_pct)
        cores.append(ac)
        if d_ms > SLA_DELAY_MS or l_pct > SLA_LOSS_PCT:
            sla_v += 1
        if prev_c is not None and ac != prev_c:
            dcore += abs(ac - prev_c)
        prev_c = ac

    d_np, c_np = np.asarray(dem), np.asarray(cores)
    corr = float(np.corrcoef(d_np, c_np)[0, 1]) if np.std(d_np) > 1e-6 and np.std(c_np) > 1e-6 else 0.0
    q33, q66 = np.percentile(d_np, [33.3, 66.7])
    mp, mop, mmp = float(np.mean(pw)), float(np.mean(opw)), float(np.mean(mpw))
    sav_eee = (mop - mp) / max(1e-6, mop) * 100.0
    sav_max = (mmp - mp) / max(1e-6, mmp) * 100.0
    co2_day_kg = max(0.0, (mop - mp) * 24.0 / 1000.0 * 0.420)

    return {
        "label": label,
        "steps": len(demands),
        "mean_demand_gbps": round(float(np.mean(d_np)) / 1000.0, 2),
        "peak_demand_gbps": round(float(np.max(d_np)) / 1000.0, 2),
        "mean_power_w": round(mp, 1),
        "saved_w_vs_ospf_eee": round(mop - mp, 1),
        "savings_vs_ospf_eee_pct": round(sav_eee, 2),
        "savings_vs_max_chassis_pct": round(sav_max, 2),
        "saved_co2_kg_per_day": round(co2_day_kg, 2),
        "mean_delay_ms": round(float(np.mean(dl)), 3),
        "max_delay_ms": round(float(np.max(dl)), 3),
        "mean_loss_pct": round(float(np.mean(ls)), 4),
        "max_util_pct": round(float(np.max(utils)), 1),
        "sla_violation_pct": round(sla_v / len(demands) * 100.0, 2),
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


def plot_verification(results: Dict[str, dict], out_png: Path) -> None:
    ospf = results["OSPF (9/9)"]
    best = results["PPO Cont-27G-LowLat"]
    eco = results["PPO Cont-27G"]
    t = np.arange(len(ospf["series"]["demand_gbps"]))

    fig, axes = plt.subplots(4, 1, figsize=(12.6, 9.6), dpi=160, sharex=True)

    axes[0].fill_between(t, 0, ospf["series"]["demand_gbps"], color="#bae6fd", alpha=0.5)
    axes[0].plot(t, ospf["series"]["demand_gbps"], color="#0284c7", lw=1.7, label="Alibaba PAI 2020 Gerçek İz (1.5 → 27.0 Gbps)")
    axes[0].set_ylabel("Trafik (Gbps)")
    axes[0].set_title("Son Doğrulama: Gerçek Alibaba PAI 2020 Dalgalanması (Görülmemiş %15 Test Dilimi, 162 Adım)")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(loc="upper right")

    axes[1].step(t, ospf["series"]["active_cores"], where="post", color="#dc2626", ls="--", lw=1.3, label="OSPF (9/9)")
    axes[1].step(t, eco["series"]["active_cores"], where="post", color="#f59e0b", lw=1.5, alpha=0.85, label=f"PPO Cont-27G (r={eco['corr_r']:.3f})")
    axes[1].step(t, best["series"]["active_cores"], where="post", color="#059669", lw=2.0, label=f"PPO Cont-27G-LowLat (r={best['corr_r']:.3f})")
    axes[1].set_ylabel("Aktif Core")
    axes[1].set_ylim(0.5, 9.6)
    axes[1].set_yticks([1, 2, 3, 4, 6, 7, 8, 9])
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(loc="lower right", ncol=3, fontsize=8.5)

    axes[2].plot(t, ospf["series"]["ospf_power_w"], color="#dc2626", ls="--", lw=1.4, label=f"OSPF EEE ({ospf['mean_power_w']:.0f} W)")
    axes[2].plot(t, best["series"]["power_w"], color="#059669", lw=1.8, label=f"Cont-27G-LowLat ({best['mean_power_w']:.0f} W | %{best['savings_vs_ospf_eee_pct']:.2f} net)")
    axes[2].fill_between(t, best["series"]["power_w"], ospf["series"]["ospf_power_w"], where=np.array(ospf["series"]["ospf_power_w"]) >= np.array(best["series"]["power_w"]), color="#10b981", alpha=0.22)
    axes[2].set_ylabel("Güç (W)")
    axes[2].grid(True, alpha=0.25)
    axes[2].legend(loc="lower right", fontsize=8.5)

    axes[3].plot(t, ospf["series"]["delay_ms"], color="#dc2626", ls="--", lw=1.3, label=f"OSPF (ort {ospf['mean_delay_ms']:.2f} ms)")
    axes[3].plot(t, best["series"]["delay_ms"], color="#059669", lw=1.6, label=f"Cont-27G-LowLat (ort {best['mean_delay_ms']:.2f} ms | %{best['mean_loss_pct']:.3f} kayıp)")
    axes[3].axhline(SLA_DELAY_MS, color="#b91c1c", ls=":", lw=1.1, label="SLA (3.5 ms)")
    axes[3].set_ylabel("Gecikme (ms)")
    axes[3].set_xlabel("Görülmemiş Alibaba PAI 2020 Test Adımı (10 dk'lık dilimler)")
    axes[3].grid(True, alpha=0.25)
    axes[3].legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def write_report(meta: dict, results: Dict[str, dict], out_md: Path) -> None:
    lines = [
        "# GreenNet-RL Final — Gerçek Veri (Alibaba PAI 2020) Doğrulama Raporu",
        "",
        "- **Kaynak İz:** `data/alibaba/pai_job_no_estimate_100K.csv` (`{jobs_parsed:,}` gerçek iş, `{total_bins}` adet 10 dk'lık dilim)".format(**meta),
        "- **Sızıntısız Bölme:** %70 Train (`{train_bins}`) | Embargo (`{embargo_bins}`) | %15 Val (`{val_bins}`) | Embargo (`{embargo_bins}`) | **%15 Görülmemiş Test (`{test_bins}`)**".format(**meta),
        "- **Ölçekleme:** `p98` ölçekleyicisi yalnızca `Train` diliminden hesaplandı → `1.5 – 27.0 Gbps` gerçek `1 Gbps` full-duplex `Fat-Tree k=6` (`54 Gbps` exact bisection, `equal_split` ECMP)",
        "- **Kalkan / Lookup Tablosu:** **KAPALI** (tamamen saf politika çıktısı)",
        "",
        "## Karşılaştırma Tablosu (162 Görülmemiş Test Adımı)",
        "",
        "| Politika | L/M/H Core | Korelasyon `r` | Benzersiz Core | `vs OSPF+EEE` (Net) | `vs Max Chassis` | CO₂ (kg/gün) | Ort. Gecikme | Kayıp | SLA İhlali | Core Δ |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, r in results.items():
        lines.append(
            f"| **{k}** | `{r['low_cores']:.1f} / {r['mid_cores']:.1f} / {r['high_cores']:.1f}` | **`{r['corr_r']:.3f}`** "
            f"| `{r['unique_cores']}` | **%{r['savings_vs_ospf_eee_pct']:.2f}** | %{r['savings_vs_max_chassis_pct']:.2f} "
            f"| {r['saved_co2_kg_per_day']:.2f} | {r['mean_delay_ms']:.3f} ms | %{r['mean_loss_pct']:.4f} "
            f"| %{r['sla_violation_pct']:.2f} | {r['core_switches_delta']} |"
        )
    lines.extend([
        "",
        "> **Akademik Not:** Watt/kWh/CO₂ metrikleri üretici datasheet aralıklarına dayalı analitik `[SIMULATED_ENERGY]` modelidir; donanım wattmetresiyle ölçülmemiştir. Alibaba PAI 2020 doğrudan ağ paketi değil GPU iş yoğunluğu zaman serisidir (trace-driven proxy).",
        "",
    ])
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    trace = load_unseen_alibaba_fluctuation(PAI_CSV)
    print(
        f"[+] Loaded {trace['jobs_parsed']:,} real Alibaba PAI jobs -> "
        f"{trace['test_bins']} unseen test steps (embargo={trace['embargo_bins']}, train_p98={trace['train_p98_raw']})"
    )

    probe = GreenNetworkEnv(
        k=6, topology_type="fattree_k6", link_capacity_mbps=LINK_CAP_MBPS,
        green_mode="switch_sleep", full_duplex=True, ecmp_mode="equal_split",
    )
    hosts = list(probe.topology.hosts)
    demands = build_demands_from_gbps_curve(hosts, trace["test_gbps"], seed=70001)

    ospf = OSPFBaselineAgent(env=probe)
    heur = StaticHeuristicAgent(env=probe)
    thr = ThresholdLoadAgent(low_thresh=0.10, high_thresh=0.35, env=probe)
    ppo_eco = PPO.load(str(PROJECT_ROOT / "models" / "continuous_k6_27g" / "ppo_cont_27g.zip"), device="cpu")
    ppo_ll = PPO.load(str(PROJECT_ROOT / "models" / "cont27g_lowlat" / "ppo_cont27g_lowlat.zip"), device="cpu")

    specs = [
        ("OSPF (9/9)", lambda o: ospf.predict(o)),
        ("Static Heuristic", lambda o: heur.predict(o)),
        ("Threshold Rule", lambda o: thr.predict(o)),
        ("PPO Cont-27G", lambda o: int(ppo_eco.predict(o, deterministic=True)[0])),
        ("PPO Cont-27G-LowLat", lambda o: int(ppo_ll.predict(o, deterministic=True)[0])),
    ]

    results: Dict[str, dict] = {}
    for name, fn in specs:
        r = evaluate(name, demands, fn)
        results[name] = r
        print(
            f"  {name:20s} | L/M/H={r['low_cores']:.1f}/{r['mid_cores']:.1f}/{r['high_cores']:.1f} "
            f"| r={r['corr_r']:6.3f} | vsEEE={r['savings_vs_ospf_eee_pct']:5.2f}% | vsMax={r['savings_vs_max_chassis_pct']:5.2f}% "
            f"| d={r['mean_delay_ms']:.3f}ms | L={r['mean_loss_pct']:.4f}% | SLA={r['sla_violation_pct']:4.1f}% | dCore={r['core_switches_delta']:3d}"
        )

    meta = {k: v for k, v in trace.items() if k != "test_gbps"}
    (OUT_DIR / "verification_results.json").write_text(
        json.dumps({"provenance": meta, "policies": results}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    plot_verification(results, OUT_DIR / "real_trace_verification.png")
    write_report(meta, results, OUT_DIR / "VERIFICATION_REPORT.md")
    print(f"[+] Saved: {OUT_DIR / 'verification_results.json'}")
    print(f"[+] Saved: {OUT_DIR / 'real_trace_verification.png'}")
    print(f"[+] Saved: {OUT_DIR / 'VERIFICATION_REPORT.md'}")


if __name__ == "__main__":
    main()

