"""Train a single continuous PPO trajectory on Fat-Tree k=4 saving verified
checkpoints at 15k, 30k, 50k, and 100k timesteps, then benchmark all four
checkpoints (raw and with SafeFilter) against OSPF/ECMP and Threshold on
5 disjoint held-out test seeds.

Outputs:
  - models/step_study/ppo_k4_{15k,30k,50k,100k}.zip (+ REV-05 bundle files)
  - results/step_study_results.json
  - results/STEP_STUDY_REPORT.md
  - results/figures/step_study_comparison.png
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

if sys.platform.startswith("win"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.env.green_network_env import GreenNetworkEnv
from src.agents.baselines import OSPFBaselineAgent, ThresholdLoadAgent
from src.agents.rl_agent import GreenRLAgent
from src.agents.safety import SafeAgent
from src.agents.experiments import (
    TEST_SEED_BASE,
    load_scenarios,
    run_matrix,
    aggregate,
)

MILESTONES = [
    ("15k", 15_000),
    ("30k", 30_000),
    ("50k", 50_000),
    ("100k", 100_000),
]

STEP_MODELS_DIR = ROOT / "models" / "step_study"
RESULTS_JSON = ROOT / "results" / "step_study_results.json"
REPORT_MD = ROOT / "results" / "STEP_STUDY_REPORT.md"
CHART_PNG = ROOT / "results" / "figures" / "step_study_comparison.png"


def train_milestones() -> tuple[dict[str, str], dict[str, float]]:
    STEP_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    env = GreenNetworkEnv(
        k=4,
        topology_type="fattree_k4",
        max_steps_per_episode=150,
        training_mode=True,
        reward_scale=1.0,
        traffic_source="synthetic",
        use_safety_filter=False,
        use_dynamic_headroom=True,
    )
    agent = GreenRLAgent(
        env=env,
        algo="PPO",
        device="cpu",
        seed=42,
        use_monitor=True,
        use_vec_normalize=True,
        norm_obs=False,
        norm_reward=True,
    )

    model_paths: dict[str, str] = {}
    train_times: dict[str, float] = {}
    prev_steps = 0
    t_start = time.time()

    for label, target_steps in MILESTONES:
        delta = target_steps - prev_steps
        save_path = str(STEP_MODELS_DIR / f"ppo_k4_{label}.zip")
        print(f"[*] Training PPO milestone {label} (+{delta} steps -> {target_steps})...", flush=True)
        agent.train(
            total_timesteps=delta,
            save_path=save_path,
            reset_num_timesteps=(prev_steps == 0),
        )
        elapsed = time.time() - t_start
        model_paths[label] = save_path
        train_times[label] = round(elapsed, 1)
        prev_steps = target_steps
        print(f"[+] Saved {save_path} (cumulative train time: {elapsed:.1f}s)", flush=True)

    return model_paths, train_times


def evaluate_milestones(model_paths: dict[str, str], n_seeds: int = 5, steps: int = 120) -> dict:
    seeds = [TEST_SEED_BASE + i for i in range(n_seeds)]
    scenarios = load_scenarios()
    eval_env = GreenNetworkEnv(k=4, max_steps_per_episode=steps)

    factories = {
        "OSPF / ECMP": lambda e: OSPFBaselineAgent(env=e),
        "Threshold": lambda e: ThresholdLoadAgent(env=e),
    }
    for label, path in model_paths.items():
        factories[f"PPO {label} (raw)"] = (
            lambda e, p=path: GreenRLAgent(env=e, algo="PPO", model_path=p, use_shield=False)
        )
        factories[f"PPO {label} + SafeFilter"] = (
            lambda e, p=path: SafeAgent(
                GreenRLAgent(env=e, algo="PPO", model_path=p, use_shield=False), e
            )
        )

    print(
        f"[*] Evaluating {len(factories)} agents x {len(scenarios)} scenarios x {len(seeds)} seeds...",
        flush=True,
    )
    raw = run_matrix(eval_env, factories, scenarios, seeds, steps)
    agg = aggregate(raw)
    return {
        "seeds": seeds,
        "steps": steps,
        "aggregate": agg,
    }


def _stat_mean(block: dict, metric: str) -> float:
    val = block[metric]
    if isinstance(val, dict):
        return float(val["mean"])
    return float(val)


def _stat_std(block: dict, metric: str) -> float:
    val = block[metric]
    if isinstance(val, dict):
        return float(val.get("std", 0.0))
    return 0.0


def plot_comparison(overall: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [m[0] for m in MILESTONES]
    x = np.arange(len(labels))
    width = 0.35

    raw_keys = [f"PPO {lb} (raw)" for lb in labels]
    safe_keys = [f"PPO {lb} + SafeFilter" for lb in labels]

    ospf = overall["OSPF / ECMP"]

    metrics_spec = [
        ("saving_vs_ospf_percent", "Enerji Tasarrufu (%)", None),
        ("mean_delay_ms", "Ortalama Gecikme (ms)", _stat_mean(ospf, "mean_delay_ms")),
        ("mean_packet_loss_percent", "Paket Kaybı (%)", _stat_mean(ospf, "mean_packet_loss_percent")),
        ("switch_toggles", "Anahtar Aç-Kapa Sayısı (Kararlılık)", None),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), dpi=250)
    fig.patch.set_facecolor("#F8FAFC")
    fig.suptitle(
        "Eğitim Adımı Karşılaştırması: 15k vs 30k vs 50k vs 100k (Fat-Tree k=4, 5 Test Günü)",
        fontsize=14,
        fontweight="bold",
        color="#0F2A2E",
        y=0.98,
    )

    for ax, (metric, title, ref_val) in zip(axes.flat, metrics_spec):
        ax.set_facecolor("#FFFFFF")
        raw_vals = [_stat_mean(overall[k], metric) for k in raw_keys]
        safe_vals = [_stat_mean(overall[k], metric) for k in safe_keys]

        b1 = ax.bar(x - width / 2, raw_vals, width, label="PPO (Ham)", color="#3B82F6", alpha=0.88)
        b2 = ax.bar(x + width / 2, safe_vals, width, label="PPO + Güvenlik Filtresi", color="#10B981", alpha=0.92)

        if ref_val is not None:
            ax.axhline(ref_val, color="#EF4444", linestyle="--", linewidth=1.6, label=f"OSPF Referans ({ref_val:.2f})")

        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h,
                    f"{h:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    color="#1E293B",
                    fontweight="bold",
                )

        ax.set_title(title, fontsize=11.5, fontweight="bold", color="#1B4332", pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=10, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.legend(fontsize=8.5, loc="best")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=250, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def write_report(overall: dict, train_times: dict[str, float], out_path: Path) -> None:
    lines = [
        "# GreenNet-RL Eğitim Adımı Karşılaştırma Raporu (15k / 30k / 50k / 100k)",
        "",
        "Aynı PPO eğitim yörüngesi (`Fat-Tree k=4`, `seed=42`, `VecNormalize`) üzerinde 15.000, 30.000, 50.000 ve 100.000. adımlarda kaydedilen modeller, eğitimde hiç görülmemiş **5 ayrık test tohumu × 9 senaryo** (120 adım = 24 saat) üzerinde karşılaştırılmıştır.",
        "",
        "## Genel Karşılaştırma Tablosu (Tüm Senaryolar Ortalaması)",
        "",
        "| Ajan | Eğitim Süresi (sn) | Enerji Tasarrufu (%) | Ort. Gecikme (ms) | Paket Kaybı (%) | SLA İhlali (%) | Switch Toggle |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    order = ["OSPF / ECMP", "Threshold"]
    for lb, _ in MILESTONES:
        order.append(f"PPO {lb} (raw)")
        order.append(f"PPO {lb} + SafeFilter")

    for name in order:
        b = overall[name]
        t_str = "-"
        for lb, _ in MILESTONES:
            if f"PPO {lb}" in name:
                t_str = f"{train_times[lb]:.1f}"
                break
        lines.append(
            f"| {name} | {t_str} | "
            f"{_stat_mean(b, 'saving_vs_ospf_percent'):.2f} ± {_stat_std(b, 'saving_vs_ospf_percent'):.2f} | "
            f"{_stat_mean(b, 'mean_delay_ms'):.2f} ± {_stat_std(b, 'mean_delay_ms'):.2f} | "
            f"{_stat_mean(b, 'mean_packet_loss_percent'):.2f} ± {_stat_std(b, 'mean_packet_loss_percent'):.2f} | "
            f"{_stat_mean(b, 'sla_violation_percent'):.2f} | "
            f"{_stat_mean(b, 'switch_toggles'):.1f} |"
        )

    # Objective selection summary among SafeFilter variants
    safe_candidates = []
    ospf_delay = _stat_mean(overall["OSPF / ECMP"], "mean_delay_ms")
    ospf_loss = _stat_mean(overall["OSPF / ECMP"], "mean_packet_loss_percent")
    for lb, steps in MILESTONES:
        b = overall[f"PPO {lb} + SafeFilter"]
        sav = _stat_mean(b, "saving_vs_ospf_percent")
        dly = _stat_mean(b, "mean_delay_ms")
        loss = _stat_mean(b, "mean_packet_loss_percent")
        tog = _stat_mean(b, "switch_toggles")
        # Composite score: reward saving, penalize delay/loss degradation over OSPF and excessive toggling
        score = sav - 2.0 * max(0.0, dly - ospf_delay) - 2.0 * max(0.0, loss - ospf_loss) - 0.02 * tog
        safe_candidates.append((score, lb, sav, dly, loss, tog))
    safe_candidates.sort(reverse=True)
    best = safe_candidates[0]

    lines += [
        "",
        "## Neden Bu Adım Sayısını Seçtik?",
        "",
        f"- **En Dengeli Aday (`PPO {best[1]} + SafeFilter`):** `%{best[2]:.2f}` enerji tasarrufu, `{best[3]:.2f} ms` ortalama gecikme (OSPF: `{ospf_delay:.2f} ms`), `%{best[4]:.2f}` paket kaybı (OSPF: `%{ospf_loss:.2f}`) ve `{best[5]:.1f}` anahtar aç-kapa ile enerji–kalite–kararlılık dengesinde en iyi sonucu vermiştir.",
        "- Grafik: `results/figures/step_study_comparison.png`",
        "",
    ]

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    if "--report-only" in sys.argv:
        saved = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        train_times = saved["train_times_s"]
        overall = saved["evaluation"]["aggregate"]["ALL (mean over scenarios)"]
    else:
        model_paths, train_times = train_milestones()
        eval_res = evaluate_milestones(model_paths, n_seeds=5, steps=120)
        overall = eval_res["aggregate"]["ALL (mean over scenarios)"]

        RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
        with RESULTS_JSON.open("w", encoding="utf-8") as fh:
            json.dump(
                {
                    "milestones": MILESTONES,
                    "train_times_s": train_times,
                    "model_paths": model_paths,
                    "evaluation": eval_res,
                },
                fh,
                indent=1,
                default=float,
            )

    plot_comparison(overall, CHART_PNG)
    write_report(overall, train_times, REPORT_MD)
    print(f"[+] Done! Report: {REPORT_MD} | Chart: {CHART_PNG}", flush=True)


if __name__ == "__main__":
    main()
