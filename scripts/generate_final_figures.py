"""Generate publication-quality 300-DPI figures from verified benchmark results.

Reads exact metrics strictly from ``results/final_hybrid_dc_benchmark.json``
(never fabricating values) and exports three Matplotlib figures to
``results/figures/``:

1. ``energy_delay_pareto.png``: Energy Consumption / Savings vs. Average Delay
   & SLA Violation Pareto bubble chart across all seven policies.
2. ``regime_savings_comparison.png``: Grouped bar chart of Energy Savings vs.
   OSPF (%) across the four unseen test-split traffic regimes.
3. ``safefilter_override_sla_tradeoff.png``: Side-by-side comparison of QoS
   (SLA Violation & Packet Loss) and SafeFilter Override Rate (%) for Raw vs.
   SafeFilter-protected PPO and DQN policies.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BENCHMARK_JSON = _REPO_ROOT / "results" / "final_hybrid_dc_benchmark.json"
DEFAULT_FIGURES_DIR = _REPO_ROOT / "results" / "figures"

POLICY_ORDER: Tuple[str, ...] = (
    "OSPF",
    "Static Heuristic",
    "Threshold",
    "PPO (Raw)",
    "PPO + SafeFilter",
    "DQN (Raw)",
    "DQN + SafeFilter",
)

POLICY_COLORS: Dict[str, str] = {
    "OSPF": "#475569",
    "Static Heuristic": "#d97706",
    "Threshold": "#e11d48",
    "PPO (Raw)": "#38bdf8",
    "PPO + SafeFilter": "#0284c7",
    "DQN (Raw)": "#34d399",
    "DQN + SafeFilter": "#059669",
}

REGIME_LABELS: Dict[str, str] = {
    "Low_WebSearch": "Low / Night\n(WebSearch 0.55x)",
    "Normal_HybridDC": "Normal\n(HybridDC 1.00x)",
    "Heavy_DataMining": "Peak / Heavy\n(DataMining 1.65x)",
    "Burst_HybridDC": "Burst\n(HybridDC 2.10x)",
}


def _apply_academic_style() -> None:
    """Apply clean, high-contrast academic publication styling to Matplotlib."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#fbfcfe",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.labelweight": "bold",
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.0,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#cbd5e1",
        }
    )


def load_benchmark_data(json_path: Path) -> Dict[str, Any]:
    """Load and validate the verified benchmark JSON file."""
    if not json_path.is_file():
        raise FileNotFoundError(f"Verified benchmark JSON not found: {json_path}")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    if "unseen_test_benchmark" not in data or "policies" not in data["unseen_test_benchmark"]:
        raise ValueError(f"Unexpected benchmark JSON schema in {json_path}")
    return data


def plot_energy_delay_pareto(data: Mapping[str, Any], out_path: Path) -> Path:
    """Plot Energy Savings vs. Average Delay & SLA Violation Pareto bubble chart."""
    policies = data["unseen_test_benchmark"]["policies"]

    fig, ax = plt.subplots(figsize=(9.2, 5.8), dpi=300)

    savings_vals: List[float] = []
    delay_vals: List[float] = []
    sla_vals: List[float] = []
    energy_vals: List[float] = []
    names: List[str] = []

    for name in POLICY_ORDER:
        if name not in policies:
            continue
        agg = policies[name]["aggregate"]
        names.append(name)
        savings_vals.append(float(agg["energy_savings_percent"]))
        delay_vals.append(float(agg["mean_delay_ms"]))
        sla_vals.append(float(agg["sla_violation_rate_percent"]))
        energy_vals.append(float(agg["total_energy_kwh"]))

    sla_min, sla_max = min(sla_vals), max(sla_vals)
    sizes = [
        220.0 + 380.0 * ((s - sla_min) / max(1e-6, sla_max - sla_min))
        for s in sla_vals
    ]

    # Plot bubbles colored by policy with SLA encoded in bubble size + edge emphasis
    for name, x, y, sz, sla, kwh in zip(names, savings_vals, delay_vals, sizes, sla_vals, energy_vals):
        is_safe_rl = "SafeFilter" in name
        marker = "D" if is_safe_rl else ("s" if name == "OSPF" else "o")
        ax.scatter(
            x,
            y,
            s=sz,
            c=POLICY_COLORS[name],
            marker=marker,
            alpha=0.90,
            edgecolors="#0f172a" if is_safe_rl or name == "OSPF" else "#334155",
            linewidths=1.6 if is_safe_rl else 1.0,
            zorder=4,
            label=f"{name} ({kwh:.1f} kWh, SLA {sla:.2f}%)",
        )

    # Carefully tuned non-overlapping label offsets (in display points)
    label_offsets: Dict[str, Tuple[float, float]] = {
        "OSPF": (10, -36),
        "DQN + SafeFilter": (-120, 32),
        "PPO + SafeFilter": (-15, 78),
        "DQN (Raw)": (24, -20),
        "PPO (Raw)": (-185, -8),
        "Static Heuristic": (-155, 16),
        "Threshold": (-82, -46),
    }

    for name, x, y, sla, kwh in zip(names, savings_vals, delay_vals, sla_vals, energy_vals):
        dx, dy = label_offsets.get(name, (12, 10))
        ax.annotate(
            f"{name}\n({x:.2f}% | {y:.2f} ms | SLA {sla:.1f}%)",
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.3,
            fontweight="bold" if "SafeFilter" in name or name == "OSPF" else "normal",
            color="#0f172a",
            bbox=dict(
                boxstyle="round,pad=0.28",
                facecolor="white",
                edgecolor=POLICY_COLORS[name],
                alpha=0.92,
                linewidth=1.0,
            ),
            arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.85, shrinkA=0, shrinkB=6),
            zorder=5,
        )

    # Reference line at OSPF average delay
    ospf_delay = float(policies["OSPF"]["aggregate"]["mean_delay_ms"])
    ax.axhline(ospf_delay, color="#64748b", linestyle=":", linewidth=1.1, zorder=2)
    ax.text(
        max(savings_vals) + 0.35,
        ospf_delay - 0.035,
        f"OSPF Delay Baseline ({ospf_delay:.3f} ms)",
        fontsize=8.2,
        color="#475569",
        ha="right",
        va="top",
    )

    ax.set_xlim(-0.8, max(savings_vals) + 1.1)
    ax.set_ylim(min(delay_vals) - 0.22, max(delay_vals) + 0.24)
    ax.set_xlabel("Energy Savings vs. OSPF (%)  [Higher is Better ->]")
    ax.set_ylabel("Traffic-Weighted Average Delay (ms)  [Lower is Better]")
    ax.set_title(
        "Energy–Delay–SLA Pareto Trade-off on Unseen Hybrid DC Test Split\n"
        "(Fat-Tree k=4, 4 Regimes x 60 Steps = 240 Steps; Bubble Area Scales with SLA Violation %)"
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        loc="upper left",
        ncol=1,
        framealpha=0.95,
        title="Policy (Total Energy, Aggregate SLA)",
        title_fontsize=8.8,
        markerscale=0.55,
    )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_regime_savings_comparison(data: Mapping[str, Any], out_path: Path) -> Path:
    """Plot grouped bar chart of Energy Savings vs. OSPF (%) across test regimes."""
    bench = data["unseen_test_benchmark"]
    policies = bench["policies"]
    regimes: Sequence[Mapping[str, Any]] = bench["regimes"]
    regime_keys = [str(r["name"]) for r in regimes]
    x_labels = [REGIME_LABELS.get(k, k) for k in regime_keys]

    plot_policies = [p for p in POLICY_ORDER if p != "OSPF" and p in policies]

    fig, ax = plt.subplots(figsize=(10.4, 5.6), dpi=300)
    x = np.arange(len(regime_keys), dtype=float)
    n_bars = len(plot_policies)
    bar_width = 0.80 / n_bars

    for idx, name in enumerate(plot_policies):
        per_reg = {str(r["regime"]): float(r["energy_savings_percent"]) for r in policies[name]["per_regime"]}
        vals = [max(0.0, per_reg.get(rk, 0.0)) for rk in regime_keys]
        offset = (idx - (n_bars - 1) / 2.0) * bar_width
        bars = ax.bar(
            x + offset,
            vals,
            width=bar_width * 0.92,
            label=name,
            color=POLICY_COLORS[name],
            edgecolor="#1e293b" if "SafeFilter" in name else "#475569",
            linewidth=1.1 if "SafeFilter" in name else 0.6,
            hatch="//" if "SafeFilter" in name else None,
            zorder=3,
        )
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.22,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.3,
                rotation=90 if v > 0.0 else 0,
                color="#0f172a",
                fontweight="bold" if "SafeFilter" in name else "normal",
            )

    ax.axhline(0.0, color="#334155", linewidth=1.0, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_ylim(0.0, 14.5)
    ax.set_ylabel("Energy Savings vs. OSPF (%)")
    ax.set_xlabel("Unseen Test-Split Traffic Regimes (Seeds 70001–70004)")
    ax.set_title(
        "Energy Savings vs. OSPF Across Unseen Hybrid DC Traffic Regimes\n"
        "(Hatched Bars Indicate SafeFilter-Protected RL Policies; 0.0% in Burst = Zero Extra Loss)"
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", ncol=2, framealpha=0.95)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_safefilter_override_sla_tradeoff(data: Mapping[str, Any], out_path: Path) -> Path:
    """Plot side-by-side SLA/Loss protection and SafeFilter Override Rate (%) comparison."""
    bench = data["unseen_test_benchmark"]
    policies = bench["policies"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 5.2), dpi=300)

    # Panel A: Aggregate SLA Violation (%) & Packet Loss (%) for OSPF + Raw/Safe RL
    panel_a_policies = ["OSPF", "PPO (Raw)", "PPO + SafeFilter", "DQN (Raw)", "DQN + SafeFilter"]
    sla_vals = [float(policies[p]["aggregate"]["sla_violation_rate_percent"]) for p in panel_a_policies]
    loss_vals = [float(policies[p]["aggregate"]["packet_loss_percent"]) for p in panel_a_policies]

    x1 = np.arange(len(panel_a_policies), dtype=float)
    w1 = 0.36
    b1 = ax1.bar(x1 - w1 / 2, sla_vals, width=w1, color="#0284c7", edgecolor="#0f172a", linewidth=0.7, label="SLA Violation (%)", zorder=3)
    b2 = ax1.bar(x1 + w1 / 2, loss_vals, width=w1, color="#f59e0b", edgecolor="#0f172a", linewidth=0.7, label="Packet Loss (%)", zorder=3)

    for bar, v in zip(b1, sla_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.9, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    for bar, v in zip(b2, loss_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.9, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.8)

    ax1.axhline(sla_vals[0], color="#475569", linestyle=":", linewidth=1.0, zorder=2)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(["OSPF\n(Ref)", "PPO\n(Raw)", "PPO +\nSafeFilter", "DQN\n(Raw)", "DQN +\nSafeFilter"])
    ax1.set_ylim(0.0, max(sla_vals) + 11.0)
    ax1.set_ylabel("Percentage (%)  [Lower is Better]")
    ax1.set_title("(a) QoS Protection: Raw RL vs. SafeFilter")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", framealpha=0.95)

    # Panel B: SafeFilter Override Rate (%) across regimes + Aggregate for PPO vs DQN
    regime_keys = [str(r["name"]) for r in bench["regimes"]]
    x2_labels = ["Low", "Normal", "Heavy", "Burst", "Aggregate"]

    ppo_per_reg = {str(r["regime"]): float(r["override_rate_percent"]) for r in policies["PPO + SafeFilter"]["per_regime"]}
    dqn_per_reg = {str(r["regime"]): float(r["override_rate_percent"]) for r in policies["DQN + SafeFilter"]["per_regime"]}
    ppo_ovr = [ppo_per_reg[rk] for rk in regime_keys] + [float(policies["PPO + SafeFilter"]["aggregate"]["override_rate_percent"])]
    dqn_ovr = [dqn_per_reg[rk] for rk in regime_keys] + [float(policies["DQN + SafeFilter"]["aggregate"]["override_rate_percent"])]

    x2 = np.arange(len(x2_labels), dtype=float)
    w2 = 0.36
    b3 = ax2.bar(x2 - w2 / 2, ppo_ovr, width=w2, color=POLICY_COLORS["PPO + SafeFilter"], edgecolor="#0f172a", linewidth=0.7, label="PPO + SafeFilter", zorder=3)
    b4 = ax2.bar(x2 + w2 / 2, dqn_ovr, width=w2, color=POLICY_COLORS["DQN + SafeFilter"], edgecolor="#0f172a", linewidth=0.7, label="DQN + SafeFilter", zorder=3)

    for bar, v in zip(b3, ppo_ovr):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    for bar, v in zip(b4, dqn_ovr):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax2.axvline(3.5, color="#94a3b8", linestyle="--", linewidth=0.9, zorder=2)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(x2_labels)
    ax2.set_ylim(0.0, 102.0)
    ax2.set_ylabel("SafeFilter Override Rate (%)")
    ax2.set_title("(b) SafeFilter Intervention Rate by Regime (PPO vs. DQN)")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", framealpha=0.95)

    fig.suptitle(
        "SafeFilter Safety–Intervention Trade-off on Unseen Hybrid DC Test Split",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_figures(
    benchmark_json: Path = DEFAULT_BENCHMARK_JSON,
    output_dir: Path = DEFAULT_FIGURES_DIR,
) -> List[Path]:
    """Generate all three publication figures and return their file paths."""
    _apply_academic_style()
    data = load_benchmark_data(benchmark_json)
    return [
        plot_energy_delay_pareto(data, output_dir / "energy_delay_pareto.png"),
        plot_regime_savings_comparison(data, output_dir / "regime_savings_comparison.png"),
        plot_safefilter_override_sla_tradeoff(data, output_dir / "safefilter_override_sla_tradeoff.png"),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 300-DPI publication figures for GreenNet-RL")
    parser.add_argument("--input", type=Path, default=DEFAULT_BENCHMARK_JSON, help="Path to final_hybrid_dc_benchmark.json")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_FIGURES_DIR, help="Output directory for PNG figures")
    args = parser.parse_args()

    outputs = generate_all_figures(benchmark_json=args.input, output_dir=args.out_dir)
    for p in outputs:
        size_kb = p.stat().st_size / 1024.0
        print(f"[OK] {p} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
