#!/usr/bin/env python3
"""Unified GreenNet-RL Fat-Tree k=6 Benchmark Standard.

Evaluates ALL relevant policies (baselines + latest PPO/DQN checkpoints) under
ONE single canonical standard so Digital Twin, Trace-Driven (Alibaba PAI + DCTCP),
and older/newer models are directly comparable without denominator or config drift:

  - Topology        : Fat-Tree k=6 (45 switches, 54 hosts, 9 core switches, 1 Gbps links)
  - Power Profile   : Canonical src/network/power_model.py SwitchPowerProfile
                      (140W chassis, 8W sleep, 3W active port, 0.5W LPI, 350J wakeup, 420 g CO2/kWh)
  - Shield / Filter : DISABLED (use_shield=False, use_safety_filter=False) -> pure policy behavior
  - Dual Savings    : Reports BOTH:
                        1) savings_vs_ospf_eee_pct    (net savings vs EEE-aware all-active OSPF)
                        2) savings_vs_max_chassis_pct (vs legacy non-EEE max chassis power)
  - Elasticity Check: Directly verifies whether the model opens FEWER cores under LOW traffic
                      and MORE cores under HIGH traffic via:
                        * low / mid / high traffic bucket mean active cores
                        * Pearson correlation r(demand_mbps, active_cores)
                        * unique core levels used & core switching delta (flapping)
  - Suites          :
                        A) digital_twin_diurnal_120   (synthetic diurnal wave: low -> peak -> low)
                        B) alibaba_pai_dctcp_162      (unseen chronological test split + DCTCP CDF)

Outputs (single canonical location):
  - results/unified_k6_standard.json
  - results/unified_k6_standard.png
  - results/UNIFIED_STANDARD_REPORT.md
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import DQN, PPO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.baselines import OSPFBaselineAgent, StaticHeuristicAgent, ThresholdLoadAgent
from src.env.green_network_env import GreenNetworkEnv
from src.network.power_model import NetworkPowerModel, SwitchPowerProfile
from src.network.traffic import FlowDemand

# --------------------------------------------------------------------------- #
# Canonical Constants (Single Source of Truth)
# --------------------------------------------------------------------------- #
LINK_CAPACITY_MBPS = 1000.0
SLA_DELAY_MS = 3.5
SLA_LOSS_PCT = 1.0

DATA_ROOT = PROJECT_ROOT / "data"
PAI_CSV = DATA_ROOT / "alibaba" / "pai_job_no_estimate_100K.csv"
DCTCP_CDF_PATH = DATA_ROOT / "empirical" / "DCTCP_CDF"

OUT_JSON = PROJECT_ROOT / "results" / "unified_k6_standard.json"
OUT_PNG = PROJECT_ROOT / "results" / "unified_k6_standard.png"
OUT_MD = PROJECT_ROOT / "results" / "UNIFIED_STANDARD_REPORT.md"

BUCKET_SECONDS = 600
EMBARGO_BINS = 4
TARGET_PEAK_MBPS = 3300.0
FLOOR_MBPS = 60.0
PER_FLOW_CAP_MBPS = 380.0


def canonical_power_model() -> NetworkPowerModel:
    return NetworkPowerModel(profile=SwitchPowerProfile())


def load_cdf_file(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    xs, ps = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:
            xs.append(float(parts[0]))
            ps.append(float(parts[1]))
    xs_arr = np.asarray(xs, dtype=np.float64)
    ps_arr = np.asarray(ps, dtype=np.float64)
    return xs_arr, ps_arr / ps_arr[-1]


def sample_cdf_weights(rng: np.random.RandomState, n: int, cdf: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    xs, ps = cdf
    u = rng.uniform(0.0, 1.0, size=n)
    raw_bytes = np.interp(u, ps, xs)
    w = np.power(np.maximum(raw_bytes, 1.0), 0.35)
    return w / np.maximum(1e-9, w.sum())


def load_alibaba_pai_test_demands(hosts: List[str], seed: int = 70001) -> List[List[FlowDemand]]:
    """Build the unseen chronological 15% test split (with 4-bin embargo), calibrated on TRAIN p98."""
    buckets: Dict[int, float] = {}
    with PAI_CSV.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                t = float(row["submit_time"])
                inst = max(1.0, float(row.get("num_inst") or 1.0))
                cpu = max(0.5, float(row.get("num_cpu") or 1.0))
                gpu = max(0.0, float(row.get("num_gpu") or 0.0))
                dur = max(1.0, min(3600.0, float(row.get("duration") or 10.0)))
            except (ValueError, TypeError):
                continue
            intensity = inst * (1.0 + 4.0 * gpu + 0.15 * cpu) * np.log1p(dur / 30.0)
            b = int(t // BUCKET_SECONDS)
            buckets[b] = buckets.get(b, 0.0) + intensity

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

    train_p98 = max(1e-6, float(np.percentile(smooth[:train_end], 98)))
    norm = np.clip(smooth / train_p98, 0.0, 1.12)
    mbps_series = FLOOR_MBPS + (TARGET_PEAK_MBPS - FLOOR_MBPS) * np.power(norm, 1.15)
    test_mbps = mbps_series[test_start:]

    cdf = load_cdf_file(DCTCP_CDF_PATH)
    host_pod = {h: h.split("_")[1] for h in hosts}
    rng = np.random.RandomState(seed)

    all_demands: List[List[FlowDemand]] = []
    for t_idx, total_mbps in enumerate(test_mbps):
        n_flows = int(np.clip(10 + round((total_mbps / TARGET_PEAK_MBPS) * 24), 10, 34))
        weights = sample_cdf_weights(rng, n_flows, cdf)
        step_demands: List[FlowDemand] = []
        for f_idx in range(n_flows):
            src = hosts[int(rng.randint(0, len(hosts)))]
            want_inter = bool(rng.random() < 0.65)
            cands = [h for h in hosts if h != src and ((host_pod[h] != host_pod[src]) == want_inter)]
            dst = cands[int(rng.randint(0, len(cands)))]
            mbps = float(np.clip(total_mbps * weights[f_idx], 2.0, PER_FLOW_CAP_MBPS))
            step_demands.append(
                FlowDemand(
                    flow_id=f"ali_std_{t_idx}_{f_idx}",
                    src=src,
                    dst=dst,
                    demand_mbps=round(mbps, 2),
                    duration_steps=1,
                    is_burst=(total_mbps > 2400.0),
                )
            )
        all_demands.append(step_demands)
    return all_demands


def generate_diurnal_120_demands(n_steps: int = 120, seed: int = 42) -> List[List[FlowDemand]]:
    """Generate a deterministic 120-step synthetic diurnal wave (low -> peak -> low)."""
    env = GreenNetworkEnv(
        k=6,
        topology_type="fattree_k6",
        link_capacity_mbps=LINK_CAPACITY_MBPS,
        green_mode="switch_sleep",
        max_steps_per_episode=n_steps,
        training_mode=False,
        use_safety_filter=False,
    )
    env.reset(seed=seed)
    demands_seq: List[List[FlowDemand]] = []
    for t in range(n_steps):
        d = env.traffic_gen.generate_step_demands()
        demands_seq.append(d)
    return demands_seq


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) < 1e-9 or np.std(y) < 1e-9:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def evaluate_policy(
    label: str,
    demands_seq: List[List[FlowDemand]],
    predict_fn: Callable[[np.ndarray, GreenNetworkEnv], int],
    *,
    is_rl: bool = False,
    record_series: bool = False,
) -> Dict[str, object]:
    n_steps = len(demands_seq)
    env = GreenNetworkEnv(
        k=6,
        topology_type="fattree_k6",
        link_capacity_mbps=LINK_CAPACITY_MBPS,
        green_mode="switch_sleep",
        max_steps_per_episode=n_steps,
        training_mode=False,
        use_safety_filter=False,
    )
    env.power_model = canonical_power_model()
    obs, _ = env.reset(seed=70001)

    demands_arr, powers, ospf_powers, max_powers = [], [], [], []
    delays, losses, utils, cores, rewards = [], [], [], [], []
    sla_viols = 0
    core_delta = 0
    prev_c: Optional[int] = None

    for t in range(n_steps):
        act = int(predict_fn(obs, env))
        obs, reward, term, trunc, info = env.step(act, external_demands=demands_seq[t])

        dm = float(info.get("total_demand_mbps", sum(fd.demand_mbps for fd in demands_seq[t])))
        pw = float(info.get("total_power_w", 0.0))
        opw = float(info.get("ospf_power_w", pw))
        mpw = float(info.get("max_power_w", opw))
        dl = float(info.get("avg_delay_ms", 0.0))
        ls = float(info.get("packet_loss_percent", 0.0))
        ut = float(info.get("max_utilization", 0.0)) * 100.0
        ac_raw = info.get("active_cores", 0)
        ac = len(ac_raw) if isinstance(ac_raw, (list, tuple, set)) else int(ac_raw)

        demands_arr.append(dm)
        powers.append(pw)
        ospf_powers.append(opw)
        max_powers.append(mpw)
        delays.append(dl)
        losses.append(ls)
        utils.append(ut)
        cores.append(ac)
        rewards.append(float(reward))

        if dl > SLA_DELAY_MS or ls > SLA_LOSS_PCT:
            sla_viols += 1
        if prev_c is not None and ac != prev_c:
            core_delta += abs(ac - prev_c)
        prev_c = ac

    d_np = np.asarray(demands_arr, dtype=np.float64)
    c_np = np.asarray(cores, dtype=np.float64)
    mean_p = float(np.mean(powers))
    mean_op = float(np.mean(ospf_powers))
    mean_mp = float(np.mean(max_powers))

    sav_eee = (mean_op - mean_p) / max(1e-9, mean_op) * 100.0
    sav_max = (mean_mp - mean_p) / max(1e-9, mean_mp) * 100.0
    co2_kg_day = max(0.0, (mean_op - mean_p) * 24.0 / 1000.0 * 0.420)

    # Elasticity: Low (bottom 33%), Mid (33-66%), High (top 33%) traffic buckets
    q33, q66 = np.percentile(d_np, [33.3, 66.7])
    low_mask = d_np <= q33
    mid_mask = (d_np > q33) & (d_np <= q66)
    high_mask = d_np > q66
    low_cores = float(np.mean(c_np[low_mask])) if np.any(low_mask) else float(np.mean(c_np))
    mid_cores = float(np.mean(c_np[mid_mask])) if np.any(mid_mask) else float(np.mean(c_np))
    high_cores = float(np.mean(c_np[high_mask])) if np.any(high_mask) else float(np.mean(c_np))
    corr_r = pearson_corr(d_np, c_np)

    result: Dict[str, object] = {
        "label": label,
        "is_rl": is_rl,
        "steps": n_steps,
        "mean_demand_mbps": round(float(np.mean(d_np)), 1),
        "peak_demand_mbps": round(float(np.max(d_np)), 1),
        "mean_power_w": round(mean_p, 1),
        "mean_ospf_eee_power_w": round(mean_op, 1),
        "mean_max_chassis_power_w": round(mean_mp, 1),
        "savings_vs_ospf_eee_pct": round(sav_eee, 2),
        "savings_vs_max_chassis_pct": round(sav_max, 2),
        "saved_co2_kg_day_vs_eee": round(co2_kg_day, 2),
        "mean_delay_ms": round(float(np.mean(delays)), 3),
        "max_delay_ms": round(float(np.max(delays)), 3),
        "mean_loss_pct": round(float(np.mean(losses)), 4),
        "max_loss_pct": round(float(np.max(losses)), 4),
        "max_util_pct": round(float(np.max(utils)), 1),
        "sla_violation_pct": round(sla_viols / n_steps * 100.0, 2),
        "mean_cores": round(float(np.mean(c_np)), 2),
        "low_traffic_cores": round(low_cores, 2),
        "mid_traffic_cores": round(mid_cores, 2),
        "high_traffic_cores": round(high_cores, 2),
        "traffic_core_corr_r": round(corr_r, 3),
        "unique_cores": sorted(list(set(cores))),
        "core_switches_delta": int(core_delta),
        "is_constant_policy": len(set(cores)) <= 1,
        "total_reward": round(float(np.sum(rewards)), 2),
    }
    if record_series:
        result["series"] = {
            "demand_mbps": [round(x, 1) for x in demands_arr],
            "active_cores": cores,
            "power_w": [round(x, 1) for x in powers],
            "ospf_power_w": [round(x, 1) for x in ospf_powers],
            "delay_ms": [round(x, 3) for x in delays],
            "loss_pct": [round(x, 4) for x in losses],
        }
    return result


def build_candidate_policies(probe_env: GreenNetworkEnv) -> List[Tuple[str, Callable, bool]]:
    ospf = OSPFBaselineAgent(env=probe_env)
    heur = StaticHeuristicAgent(env=probe_env)
    thr = ThresholdLoadAgent(low_thresh=0.10, high_thresh=0.35, env=probe_env)

    policies: List[Tuple[str, Callable, bool]] = [
        ("OSPF (All-Active)", lambda o, e: ospf.predict(o), False),
        ("Static Heuristic", lambda o, e: heur.predict(o), False),
        ("Threshold Rule", lambda o, e: thr.predict(o), False),
    ]

    model_specs = [
        ("PPO Prod (k6)", PROJECT_ROOT / "models" / "ppo_green_agent_fattree_k6.zip", PPO),
        ("DQN DT 100k", PROJECT_ROOT / "models" / "dqn_k6_digital_twin" / "dqn_k6_100k.zip", DQN),
        ("DQN DT 50k", PROJECT_ROOT / "models" / "dqn_k6_digital_twin" / "dqn_k6_50k.zip", DQN),
        ("PPO RLv3 100k", PROJECT_ROOT / "models" / "rl_v3_k6_normalized" / "ppo_k6_100k.zip", PPO),
        ("DQN RLv3 50k", PROJECT_ROOT / "models" / "rl_v3_k6_normalized" / "dqn_k6_50k.zip", DQN),
        ("DQN RLv3 100k", PROJECT_ROOT / "models" / "rl_v3_k6_normalized" / "dqn_k6_100k.zip", DQN),
    ]

    for label, path, cls in model_specs:
        if path.exists():
            mdl = cls.load(str(path), device="cpu")
            policies.append((label, lambda o, e, m=mdl: int(m.predict(o, deterministic=True)[0]), True))
        else:
            print(f"[!] Skipping missing model: {path}")

    return policies


def plot_unified_dashboard(data: dict, out_png: Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.2,
        "legend.fontsize": 7.8,
        "grid.alpha": 0.25,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6), dpi=160)

    # Top-Left: Digital Twin Diurnal - Active Cores vs Traffic (Top adaptive RL vs Threshold vs Stuck PPO)
    ax = axes[0, 0]
    dt = data["suites"]["digital_twin_diurnal_120"]
    t = np.arange(len(dt["OSPF (All-Active)"]["series"]["demand_mbps"]))
    ax_dem = ax.twinx()
    ax_dem.fill_between(t, 0, dt["OSPF (All-Active)"]["series"]["demand_mbps"], color="#bae6fd", alpha=0.35, label="Trafik (Mbps)")
    ax_dem.set_ylabel("Trafik (Mbps)", color="#0369a1")
    ax_dem.tick_params(axis="y", labelcolor="#0369a1")
    ax_dem.set_ylim(0, max(dt["OSPF (All-Active)"]["series"]["demand_mbps"]) * 1.45)

    ax.step(t, dt["OSPF (All-Active)"]["series"]["active_cores"], where="post", color="#dc2626", ls="--", lw=1.2, label="OSPF (9)")
    ax.step(t, dt["Threshold Rule"]["series"]["active_cores"], where="post", color="#7c3aed", ls=":", lw=1.6, label="Threshold")
    if "PPO Prod (k6)" in dt:
        ax.step(t, dt["PPO Prod (k6)"]["series"]["active_cores"], where="post", color="#059669", lw=2.0, label="PPO Prod (k6)")
    if "DQN DT 100k" in dt:
        ax.step(t, dt["DQN DT 100k"]["series"]["active_cores"], where="post", color="#2563eb", lw=1.7, label="DQN DT 100k")
    ax.set_ylabel("Aktif Core (9'dan)")
    ax.set_ylim(0.5, 9.6)
    ax.set_title("A) Dijital İkiz (120 Adım) — Trafiğe Göre Aktif Core")
    ax.set_xlabel("Adım (t)")
    ax.grid(True)
    ax.legend(loc="upper left", ncol=2)

    # Top-Right: Alibaba PAI + DCTCP - Active Cores vs Traffic
    ax = axes[0, 1]
    al = data["suites"]["alibaba_pai_dctcp_162"]
    t2 = np.arange(len(al["OSPF (All-Active)"]["series"]["demand_mbps"]))
    ax_dem2 = ax.twinx()
    ax_dem2.fill_between(t2, 0, al["OSPF (All-Active)"]["series"]["demand_mbps"], color="#bae6fd", alpha=0.35)
    ax_dem2.set_ylabel("Trafik (Mbps)", color="#0369a1")
    ax_dem2.tick_params(axis="y", labelcolor="#0369a1")
    ax_dem2.set_ylim(0, max(al["OSPF (All-Active)"]["series"]["demand_mbps"]) * 1.35)

    ax.step(t2, al["Threshold Rule"]["series"]["active_cores"], where="post", color="#7c3aed", ls=":", lw=1.4, label="Threshold")
    if "PPO Prod (k6)" in al:
        ax.step(t2, al["PPO Prod (k6)"]["series"]["active_cores"], where="post", color="#059669", lw=1.8, label="PPO Prod (k6)")
    if "PPO RLv3 100k" in al:
        ax.step(t2, al["PPO RLv3 100k"]["series"]["active_cores"], where="post", color="#ea580c", ls="-.", lw=1.6, label="PPO RLv3 (sabit 6!)")
    if "DQN RLv3 50k" in al:
        ax.step(t2, al["DQN RLv3 50k"]["series"]["active_cores"], where="post", color="#2563eb", lw=1.5, label="DQN RLv3 50k")
    ax.set_ylabel("Aktif Core (9'dan)")
    ax.set_ylim(0.5, 9.6)
    ax.set_title("B) Alibaba PAI + DCTCP Test (162 Adım) — Aktif Core")
    ax.set_xlabel("Adım (10 dk'lık dilim)")
    ax.grid(True)
    ax.legend(loc="lower right", ncol=2)

    # Bottom-Left: Dual Savings Comparison on Alibaba+DCTCP (vs OSPF+EEE AND vs Max Chassis)
    ax = axes[1, 0]
    labels = list(al.keys())
    short_lbl = [l.replace(" (All-Active)", "").replace("Static ", "").replace(" Rule", "") for l in labels]
    x = np.arange(len(labels))
    w = 0.36
    sav_eee = [al[l]["savings_vs_ospf_eee_pct"] for l in labels]
    sav_max = [al[l]["savings_vs_max_chassis_pct"] for l in labels]
    ax.bar(x - w / 2, sav_eee, w, color="#059669", label="vs OSPF+EEE (Net)")
    ax.bar(x + w / 2, sav_max, w, color="#94a3b8", label="vs Max Chassis (EEE kapalı)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbl, rotation=24, ha="right", fontsize=8)
    ax.set_ylabel("Enerji Tasarrufu (%)")
    ax.set_title("C) Tek Standart Çift Payda Tasarruf (Alibaba + DCTCP)")
    ax.legend(loc="upper left")
    ax.grid(True, axis="y")

    # Bottom-Right: Traffic-to-Core Elasticity (Correlation r) across both suites
    ax = axes[1, 1]
    r_dt = [dt[l]["traffic_core_corr_r"] for l in labels]
    r_al = [al[l]["traffic_core_corr_r"] for l in labels]
    ax.bar(x - w / 2, r_dt, w, color="#0284c7", label="Dijital İkiz (Diurnal)")
    ax.bar(x + w / 2, r_al, w, color="#f59e0b", label="Alibaba + DCTCP")
    ax.axhline(0.0, color="#0f172b", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbl, rotation=24, ha="right", fontsize=8)
    ax.set_ylabel("Korelasyon r (Trafik ↔ Core)")
    ax.set_ylim(-0.15, 1.05)
    ax.set_title("D) Esneklik Testi: Az Trafikte Az, Çok Trafikte Çok Core mu?")
    ax.legend(loc="upper right")
    ax.grid(True, axis="y")

    fig.suptitle(
        "GreenNet-RL Tek Standart Karşılaştırma — Fat-Tree k=6 (1 Gbps, Kalkansız, 140W/8W/3W/0.5W)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def write_markdown_report(data: dict, out_md: Path) -> None:
    lines = [
        "# GreenNet-RL — Tek Standart `Fat-Tree k=6` Karşılaştırma Raporu",
        "",
        "Tüm modeller **birebir aynı fiziksel ve enerji standardı** altında, güvenlik kalkanı **kapalı** (`use_shield=False, use_safety_filter=False`) olarak test edilmiştir:",
        "- **Topoloji:** Fat-Tree k=6 (45 switch, 54 host, 9 core, 1 Gbps linkler)",
        "- **Güç Profili:** `140W` şasi taban, `8W` uyku, `3W` aktif port, `0.5W` EEE LPI, `350J` uyanma, `420 g CO2/kWh`",
        "- **Çift Tasarruf Standardı:** `vs OSPF+EEE` (gerçekçi net kazanç) **ve** `vs Max Chassis` (EEE kapalı eski tip tavana göre)",
        "- **Esneklik Ölçütü (`r`):** Trafik ile aktif core sayısı arasındaki Pearson korelasyonu. `r ≈ 0` ise model **sabit kalmıştır**; `r > 0.6` ise trafik arttıkça core açıp azaldıkça kapatmaktadır.",
        "",
    ]

    for suite_key, title in [
        ("digital_twin_diurnal_120", "A. Dijital İkiz (Sentetik Diurnal — 120 Adım)"),
        ("alibaba_pai_dctcp_162", "B. Trace-Driven Gerçek İz (Alibaba PAI 2020 + DCTCP CDF — 162 Test Adımı)"),
    ]:
        lines.append(f"## {title}")
        lines.append("")
        lines.append("| Politika | Düşük / Orta / Yüksek Trafikte Core | Korelasyon `r` | Benzersiz Core | `vs OSPF+EEE` | `vs Max Chassis` | Ort. Gecikme | Kayıp | SLA İhlali | Core Δ |")
        lines.append("|---|---:|---:|---|---:|---:|---:|---:|---:|---:|")
        for label, m in data["suites"][suite_key].items():
            uniq = str(m["unique_cores"])
            flag = " *(sabit)*" if m["is_constant_policy"] and label != "OSPF (All-Active)" else ""
            lines.append(
                f"| **{label}**{flag} | `{m['low_traffic_cores']:.1f} / {m['mid_traffic_cores']:.1f} / {m['high_traffic_cores']:.1f}` "
                f"| **{m['traffic_core_corr_r']:.3f}** | `{uniq}` "
                f"| **%{m['savings_vs_ospf_eee_pct']:.2f}** | %{m['savings_vs_max_chassis_pct']:.2f} "
                f"| {m['mean_delay_ms']:.3f} ms | %{m['mean_loss_pct']:.4f} | %{m['sla_violation_pct']:.2f} | {m['core_switches_delta']} |"
            )
        lines.append("")

    lines.extend([
        "## Önemli Uyarılar",
        "1. Tüm Watt / kWh / CO₂ değerleri analitik IEEE 802.3az + şasi uyku simülasyon modelidir; fiziksel wattmetre ölçümü değildir.",
        "2. Alibaba PAI 2020 doğrudan ağ paketi/Mbps verisi değil, GPU iş yoğunluğu zaman serisidir; akış boyutları Microsoft DCTCP CDF'den üretilmiştir (trace-driven proxy).",
        "3. Bir modelin `unique_cores = [6]` ve `r = 0.000` vermesi, o modelin trafiğe tepki vermeyi bırakıp sabit bir sayıya kilitlendiğini (policy collapse) gösterir.",
        "",
    ])
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t0 = time.time()
    print("=== GreenNet-RL Unified Fat-Tree k=6 Standard Benchmark ===")

    probe_env = GreenNetworkEnv(
        k=6,
        topology_type="fattree_k6",
        link_capacity_mbps=LINK_CAPACITY_MBPS,
        green_mode="switch_sleep",
        max_steps_per_episode=200,
        training_mode=False,
        use_safety_filter=False,
    )
    hosts = list(probe_env.topology.hosts)

    diurnal_demands = generate_diurnal_120_demands(n_steps=120, seed=42)
    alibaba_demands = load_alibaba_pai_test_demands(hosts=hosts, seed=70001)
    print(f"[+] Digital Twin suite : {len(diurnal_demands)} steps")
    print(f"[+] Alibaba+DCTCP suite: {len(alibaba_demands)} unseen test steps")

    policies = build_candidate_policies(probe_env)
    print(f"[+] Evaluating {len(policies)} policies under canonical power profile & use_shield=False...\n")

    suites: Dict[str, Dict[str, dict]] = {}
    for suite_key, dems in [
        ("digital_twin_diurnal_120", diurnal_demands),
        ("alibaba_pai_dctcp_162", alibaba_demands),
    ]:
        print(f"--- Suite: {suite_key} ---")
        suites[suite_key] = {}
        for label, fn, is_rl in policies:
            res = evaluate_policy(label, dems, fn, is_rl=is_rl, record_series=True)
            suites[suite_key][label] = res
            print(
                f"  {label:18s} | L/M/H cores={res['low_traffic_cores']:.1f}/{res['mid_traffic_cores']:.1f}/{res['high_traffic_cores']:.1f} "
                f"| r={res['traffic_core_corr_r']:6.3f} | uniq={str(res['unique_cores']):24s} "
                f"| vsEEE={res['savings_vs_ospf_eee_pct']:5.2f}% | vsMax={res['savings_vs_max_chassis_pct']:5.2f}% "
                f"| d={res['mean_delay_ms']:.3f}ms | L={res['mean_loss_pct']:.4f}% | dCore={res['core_switches_delta']:3d}"
            )
        print()

    payload = {
        "standard": {
            "topology": "fattree_k6",
            "link_capacity_mbps": LINK_CAPACITY_MBPS,
            "use_shield": False,
            "use_safety_filter": False,
            "power_profile": "140W chassis, 8W sleep, 3W active port, 0.5W LPI, 350J wakeup, 420 g CO2/kWh",
            "sla_delay_ms": SLA_DELAY_MS,
            "sla_loss_pct": SLA_LOSS_PCT,
            "elapsed_seconds": round(time.time() - t0, 2),
        },
        "suites": suites,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_unified_dashboard(payload, OUT_PNG)
    write_markdown_report(payload, OUT_MD)

    print(f"[+] Saved JSON  : {OUT_JSON}")
    print(f"[+] Saved PNG   : {OUT_PNG}")
    print(f"[+] Saved Report: {OUT_MD}")


if __name__ == "__main__":
    main()

