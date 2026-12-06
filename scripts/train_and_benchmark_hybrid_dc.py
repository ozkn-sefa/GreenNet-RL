"""
CLI Entrypoint for GreenNet-RL Step 2:
Fresh Hybrid Datacenter RL Training (PPO & DQN), Verified Bundle Publication,
Unseen Test Split Benchmark, and PolicyBridge Compatibility Check.

Writes strictly into a dedicated output directory (default: ``artifacts/hybrid_dc_step2``)
so existing historical artifacts in ``models/`` and ``results/`` are never modified.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import Any, Dict

if sys.platform.startswith("win"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.agents.hybrid_dc_pipeline import (
    DEFAULT_CLUSTER_ROOT,
    DEFAULT_EMPIRICAL_ROOT,
    benchmark_hybrid_dc_test_split,
    load_hybrid_dc_splits,
    save_json_report,
    train_hybrid_dc_agent,
    verify_policy_bridge_compatibility,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train PPO/DQN on hybrid_dc train split, select on val, benchmark on unseen test."
    )
    parser.add_argument("--algos", nargs="+", default=["PPO", "DQN"], choices=["PPO", "DQN", "ppo", "dqn"])
    parser.add_argument("--ppo-timesteps", type=int, default=30_000)
    parser.add_argument("--dqn-timesteps", type=int, default=20_000)
    parser.add_argument("--eval-freq", type=int, default=5_000)
    parser.add_argument("--episode-steps", type=int, default=80)
    parser.add_argument("--eval-steps", type=int, default=60)
    parser.add_argument("--topology", type=str, default="fattree_k4")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--trace-kind", type=str, default="pai_jobs", choices=["pai_jobs", "genai_qps", "lora_requests"])
    parser.add_argument("--cdf-profile", type=str, default="dctcp_web_search")
    parser.add_argument("--empirical-root", type=str, default=str(DEFAULT_EMPIRICAL_ROOT))
    parser.add_argument("--cluster-root", type=str, default=str(DEFAULT_CLUSTER_ROOT))
    parser.add_argument("--output-dir", type=str, default="artifacts/hybrid_dc_step2")
    parser.add_argument("--train-seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--embargo-steps", type=int, default=4)
    return parser.parse_args()


def _print_benchmark_table(benchmark: Dict[str, Any]) -> None:
    print("\n" + "=" * 118)
    print(f"UNSEEN TEST SPLIT BENCHMARK (Seeds {benchmark['test_seed_range']}, Global Bins {benchmark['test_window_global_indices']})")
    print("=" * 118)
    header = (
        f"{'Policy':<22} | {'Power(W)':>8} | {'Save%':>7} | {'Delay(ms)':>9} | {'P95(ms)':>8} | "
        f"{'Loss%':>7} | {'SLA%':>6} | {'Ovr%':>6} | {'Toggles':>7} | {'Reward':>9}"
    )
    print(header)
    print("-" * 118)
    for name, pdata in benchmark["policies"].items():
        agg = pdata["aggregate"]
        print(
            f"{name:<22} | {agg['mean_power_w']:>8.2f} | {agg['energy_savings_percent']:>7.2f} | "
            f"{agg['mean_delay_ms']:>9.3f} | {agg['p95_delay_ms']:>8.3f} | "
            f"{agg['packet_loss_percent']:>7.4f} | {agg['sla_violation_rate_percent']:>6.2f} | "
            f"{agg['override_rate_percent']:>6.2f} | {agg['switch_toggles']:>7d} | {agg['mean_cumulative_reward']:>9.2f}"
        )
    print("=" * 118)


def main() -> int:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[*] Loading empirical CDF ({args.cdf_profile}) and cluster trace ({args.trace_kind})...")
    cdf, trace, splits = load_hybrid_dc_splits(
        empirical_root=args.empirical_root,
        cluster_root=args.cluster_root,
        trace_kind=args.trace_kind,
        cdf_profile=args.cdf_profile,
        embargo_steps=args.embargo_steps,
        allow_cdf_fallback=False,
    )
    print(
        f"[+] Loaded trace '{trace.trace_kind}' ({trace.length} bins, bucket={trace.bucket_seconds}s) | "
        f"Splits: train={splits['train'].length}, val={splits['val'].length}, test={splits['test'].length} "
        f"(embargo={args.embargo_steps})"
    )

    training_summaries: Dict[str, Any] = {}
    rl_bundles: Dict[str, Path] = {}
    bridge_checks: Dict[str, Any] = {}

    for idx, raw_algo in enumerate(args.algos):
        algo = raw_algo.upper()
        steps = args.ppo_timesteps if algo == "PPO" else args.dqn_timesteps
        seed = int(args.train_seed) + idx * 100
        print(f"\n[*] Training fresh {algo} for {steps} timesteps on 'train' split (seed={seed}, device={args.device})...")
        summary = train_hybrid_dc_agent(
            algo=algo,
            splits=splits,
            empirical_cdf=cdf,
            output_dir=out_dir,
            total_timesteps=steps,
            eval_freq=args.eval_freq,
            episode_steps=args.episode_steps,
            eval_steps=args.eval_steps,
            topology_type=args.topology,
            k=args.k,
            train_seed=seed,
            device=args.device,
            empirical_root=args.empirical_root,
            cleanup_candidates=True,
        )
        training_summaries[algo] = summary
        rl_bundles[algo] = Path(summary["bundle_path"])
        print(
            f"[+] {algo} complete in {summary['training_wall_seconds']}s | "
            f"actual={summary['actual_timesteps']} steps | selected_ckpt={summary['selected_checkpoint_step']} | "
            f"bundle_id={summary['bundle_id'][:12]}... -> {summary['bundle_path']}"
        )

        bridge_checks[algo] = verify_policy_bridge_compatibility(
            summary["bundle_path"],
            algo=algo,
            topology_type=args.topology,
            k=args.k,
        )
        print(
            f"[+] PolicyBridge compatibility ({algo}): all_plans_verified={bridge_checks[algo]['all_plans_verified']} "
            f"(low={bridge_checks[algo]['low_load_decision']['applied']}, "
            f"high={bridge_checks[algo]['high_load_decision']['applied']})"
        )

    print("\n[*] Running fair benchmark on UNSEEN 'test' split...")
    benchmark = benchmark_hybrid_dc_test_split(
        rl_bundles=rl_bundles,
        test_split=splits["test"],
        empirical_cdf=cdf,
        topology_type=args.topology,
        k=args.k,
        eval_steps=args.eval_steps,
        empirical_root=args.empirical_root,
    )
    _print_benchmark_table(benchmark)

    report = {
        "data_provenance": {
            "empirical_cdf": cdf.name,
            "empirical_source_kind": cdf.source_kind,
            "empirical_source_path": cdf.source_path,
            "cluster_trace_kind": trace.trace_kind,
            "cluster_trace_source_path": trace.source_path,
            "cluster_trace_bins": trace.length,
            "bucket_seconds": trace.bucket_seconds,
            "embargo_steps": args.embargo_steps,
            "split_lengths": {k_s: v_s.length for k_s, v_s in splits.items()},
        },
        "training": training_summaries,
        "policy_bridge_verification": bridge_checks,
        "unseen_test_benchmark": benchmark,
    }
    report_path = save_json_report(report, out_dir / "step2_hybrid_dc_report.json")
    print(f"\n[+] Full Step 2 report saved to: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
