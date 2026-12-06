#!/usr/bin/env python3
"""
Continuous Dynamic 24-Hour Data Center Workload + Flash Crowd + Live Link Failover
Validation on Real Mininet + Open vSwitch (Fat-Tree k=6, 45 Switches, 54 Hosts, 1:1 1000 Mbps).

Exercises the trained PPO model (use_shield=False) under continuously changing real network
traffic (night lull -> morning ramp -> sudden flash crowd 3.4 Gbps -> afternoon dip + live
physical core link failure/recovery -> evening surge -> night calm), recording real-time
OpenFlow 1.3 telemetry, ping RTT/loss, and generating a 3-panel PNG report comparing live
PPO vs OSPF (9/9 always-on).

Usage:
    # Terminal 1 (Controller at 1:1 1000 Mbps):
    .venv/bin/python -u mininet_scripts/ryu_green_controller.py --topo fattree_k6 --bw 1000 --poll 2 --dwell 4

    # Terminal 2 (Dynamic 24h live test, ~2.5 min):
    sudo mn -c && sudo .venv/bin/python mininet_scripts/validate_dynamic_day_mininet.py
"""

import argparse
import json
import os
import re
import sys
import time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from mininet.link import Link
from mininet.log import info, setLogLevel
from mininet.net import Mininet
from mininet.node import OVSSwitch, RemoteController

from mininet_scripts.fattree_topo import FatTreeTopo


INTER_POD_PAIRS_K6 = [
    ("h_0_0_0", "h_3_0_0"),
    ("h_1_0_0", "h_4_0_0"),
    ("h_2_0_0", "h_5_0_0"),
    ("h_3_0_1", "h_0_0_1"),
    ("h_4_0_1", "h_1_0_1"),
    ("h_5_0_1", "h_2_0_1"),
    ("h_0_1_0", "h_3_1_0"),
    ("h_1_1_0", "h_4_1_0"),
    ("h_2_1_0", "h_5_1_0"),
    ("h_3_1_1", "h_0_1_1"),
    ("h_4_1_1", "h_1_1_1"),
    ("h_5_1_1", "h_2_1_1"),
]

# Continuous 24-hour compressed data center profile (18 phases x 8s ~= 144s)
# Includes diurnal wave, sudden flash crowd (3.36 Gbps), sudden drop, physical link failure/recovery, evening surge
DYNAMIC_SCHEDULE = [
    {"hour": "00:00", "label": "Night_Idle",      "target_mbps": 0,    "dur_s": 8},
    {"hour": "02:00", "label": "Night_Low",       "target_mbps": 48,   "dur_s": 8},
    {"hour": "04:00", "label": "PreDawn_Wake",    "target_mbps": 120,  "dur_s": 8},
    {"hour": "06:00", "label": "Morning_Ramp1",   "target_mbps": 264,  "dur_s": 8},
    {"hour": "08:00", "label": "Morning_Ramp2",   "target_mbps": 600,  "dur_s": 8},
    {"hour": "09:30", "label": "Workday_Start",   "target_mbps": 1080, "dur_s": 8},
    {"hour": "11:00", "label": "Midday_High",     "target_mbps": 1800, "dur_s": 8},
    {"hour": "12:00", "label": "FLASH_CROWD!",    "target_mbps": 3360, "dur_s": 10},
    {"hour": "13:00", "label": "PostBurst_Drop",  "target_mbps": 960,  "dur_s": 8},
    {"hour": "14:00", "label": "LINK_FAIL_a0_c0", "target_mbps": 540,  "dur_s": 10, "event": "link_down"},
    {"hour": "15:00", "label": "LINK_RECOVER",    "target_mbps": 540,  "dur_s": 8,  "event": "link_up"},
    {"hour": "16:30", "label": "Afternoon_Rise",  "target_mbps": 1560, "dur_s": 8},
    {"hour": "18:00", "label": "Evening_Peak1",   "target_mbps": 2400, "dur_s": 8},
    {"hour": "19:00", "label": "Evening_Peak2",   "target_mbps": 3240, "dur_s": 10},
    {"hour": "20:30", "label": "Evening_Cool1",   "target_mbps": 1200, "dur_s": 8},
    {"hour": "21:30", "label": "Evening_Cool2",   "target_mbps": 360,  "dur_s": 8},
    {"hour": "22:30", "label": "LateNight_Low",   "target_mbps": 108,  "dur_s": 8},
    {"hour": "23:30", "label": "Midnight_Calm",   "target_mbps": 0,    "dur_s": 10},
]


def _read_telemetry(path):
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _parse_ping(raw):
    loss_m = re.search(r"(\d+(?:\.\d+)?)%\s+packet loss", raw)
    rtt_m = re.search(r"rtt min/avg/max/mdev = [\d.]+/([\d.]+)/", raw)
    return (float(loss_m.group(1)) if loss_m else 100.0), (float(rtt_m.group(1)) if rtt_m else None)


def _wait_controller(telemetry_path, expected_switches, timeout_s=40.0):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        snap = _read_telemetry(telemetry_path)
        if snap and snap.get("switches_connected", 0) >= expected_switches and snap.get("step", 0) >= 1:
            return snap
        time.sleep(1.0)
    return _read_telemetry(telemetry_path)


def _save_plot(trace, summary, png_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ts = [p["elapsed_s"] for p in trace]
    demand = [p["measured_ovs_mbps"] for p in trace]
    cores = [p["active_cores"] for p in trace]
    power_ppo = [p["power_w"] for p in trace]
    power_ospf = [p["ospf_baseline_w"] for p in trace]

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    fig.suptitle(
        f"GreenNet-RL Fat-Tree k=6 (45 OVS Switches, 54 Hosts) — Continuous Dynamic Live OpenFlow 1.3 Test\n"
        f"Mean Savings vs OSPF (EEE-aware): {summary['mean_savings_vs_ospf_eee_pct']:.1f}% | "
        f"vs Max Chassis: {summary['mean_savings_vs_max_pct']:.1f}% | "
        f"Mean Ping Loss: {summary['mean_ping_loss_pct']:.2f}% | "
        f"Overrides: {summary['safety_overrides']}/{summary['total_samples']}",
        fontsize=11,
        fontweight="bold",
    )

    # Panel 1: Real OVS Traffic
    axes[0].plot(ts, demand, color="#0284c7", linewidth=2.0, label="Real OVS Traffic (Mbps)")
    axes[0].fill_between(ts, demand, alpha=0.18, color="#0284c7")
    axes[0].set_ylabel("Traffic (Mbps)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper left")

    # Panel 2: Active Core Switches
    axes[1].step(ts, cores, where="post", color="#16a34a", linewidth=2.2, label="PPO Active Cores (Live OpenFlow)")
    axes[1].axhline(9, color="#dc2626", linestyle="--", linewidth=1.4, label="OSPF Baseline (9/9 Always On)")
    axes[1].set_ylim(0, 10)
    axes[1].set_yticks([1, 2, 3, 4, 6, 7, 8, 9])
    axes[1].set_ylabel("Active Cores")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper left")

    # Panel 3: Analytical [SIMULATED_ENERGY] Power Comparison
    axes[2].plot(ts, power_ospf, color="#dc2626", linestyle="--", linewidth=1.6, label="OSPF All-Cores Active (W) [SIMULATED_ENERGY]")
    axes[2].plot(ts, power_ppo, color="#16a34a", linewidth=2.0, label="PPO Dynamic Sleep (W) [SIMULATED_ENERGY]")
    axes[2].fill_between(ts, power_ppo, power_ospf, alpha=0.2, color="#22c55e", label="Power Saved")
    axes[2].set_ylabel("Power (Watts)")
    axes[2].set_xlabel("Elapsed Real Time (seconds)")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper left")

    # Mark failover / recovery vertical lines if present
    for ev_t, ev_lbl, ev_col in summary.get("event_markers", []):
        for ax in axes:
            ax.axvline(ev_t, color=ev_col, linestyle=":", linewidth=1.4, alpha=0.85)
        axes[0].text(ev_t + 0.8, max(demand) * 0.88, ev_lbl, color=ev_col, fontsize=8, fontweight="bold")

    plt.tight_layout()
    os.makedirs(os.path.dirname(png_path), exist_ok=True)
    plt.savefig(png_path, dpi=150)
    plt.close(fig)


def run_dynamic_day(
    controller_ip="127.0.0.1",
    controller_port=6653,
    telemetry_path="results/live_sdn_telemetry.json",
    output_json="results/mininet_dynamic_day.json",
    output_png="results/mininet_dynamic_day_curve.png",
):
    info("[*] Starting Fat-Tree k=6 (45 OVS switches, 54 hosts, 1:1 1000 Mbps) for continuous dynamic test...\n")
    topo = FatTreeTopo(k=6, bw=1000.0, use_tc=False)
    net = Mininet(topo=topo, link=Link, switch=OVSSwitch, controller=None)
    net.addController("c0", controller=RemoteController, ip=controller_ip, port=controller_port)
    net.start()

    probe_src = net.get("h_0_2_0")
    probe_dst = net.get("h_3_2_0")
    pairs = [(net.get(s), net.get(d), 5200 + i) for i, (s, d) in enumerate(INTER_POD_PAIRS_K6)]

    trace = []
    phase_summaries = []
    event_markers = []

    try:
        info("[*] Waiting for all 45 OVS switches to connect to OpenFlow 1.3 PPO controller...\n")
        ready = _wait_controller(telemetry_path, len(net.switches), timeout_s=40.0)
        if not ready:
            raise RuntimeError("Controller telemetry not detected. Ensure ryu_green_controller.py is running.")

        for _, dst_h, port in pairs:
            dst_h.cmd(f"iperf -s -u -p {port} >/dev/null 2>&1 &")
        time.sleep(1.0)

        for src_h, dst_h, _ in pairs:
            src_h.cmd(f"ping -c 1 -W 1 {dst_h.IP()} >/dev/null 2>&1")
        probe_src.cmd(f"ping -c 1 -W 1 {probe_dst.IP()} >/dev/null 2>&1")

        # Precompute OSPF 9-core-always-on EEE baseline helper using NetworkPowerModel
        from src.env.green_network_env import GreenNetworkEnv
        ref_env = GreenNetworkEnv(k=6, topology_type="fattree_k6")
        all_sw_on = {sw: True for sw in ref_env.topology.switches}
        all_links_on = {l: True for l in ref_env.links}

        def _ospf_eee_power_w(demand_mbps):
            # Approximate link utilizations with all 9 cores active (same traffic load, zero chassis sleep)
            avg_u = min(1.0, (demand_mbps / 1000.0) / 36.0)
            utils = {l: (avg_u if demand_mbps > 0.5 else 0.0) for l in ref_env.links}
            return ref_env.power_model.calculate_total_power(
                switch_states=all_sw_on,
                link_states=all_links_on,
                switch_port_counts=ref_env.switch_ports,
                link_utilizations=utils,
            )["total_power_w"]

        t0_global = time.time()
        header = (
            f"\n{'SimHr':<6} | {'Phase':<16} | {'Target':>7} | {'OVS Real':>8} | "
            f"{'PPO':>3} | {'App':>3} | {'Reason':<10} | {'Loss%':>6} | {'RTT ms':>6} | {'PPO W':>7} | {'OSPF W':>7} | {'Sav%':>5}"
        )
        print(header)
        print("-" * len(header))

        for phase in DYNAMIC_SCHEDULE:
            hour = phase["hour"]
            label = phase["label"]
            target = phase["target_mbps"]
            dur = phase["dur_s"]
            event = phase.get("event")

            # Execute physical link event if scheduled
            if event == "link_down":
                net.configLinkStatus("a_0_0", "c_0_0", "down")
                event_markers.append((round(time.time() - t0_global, 1), "LINK DOWN", "#dc2626"))
            elif event == "link_up":
                net.configLinkStatus("a_0_0", "c_0_0", "up")
                event_markers.append((round(time.time() - t0_global, 1), "LINK UP", "#2563eb"))

            # Smoothly switch traffic to new phase rate
            for src_h, _, _ in pairs:
                src_h.cmd("pkill -9 -f 'iperf -c' >/dev/null 2>&1 || true")
            if target > 0:
                per_flow = target / len(pairs)
                for src_h, dst_h, port in pairs:
                    src_h.cmd(
                        f"iperf -c {dst_h.IP()} -u -p {port} -b {per_flow:.2f}M -l 1400 -t {dur + 2} "
                        f">/dev/null 2>&1 &"
                    )

            t_phase = time.time()
            phase_snaps = []
            ping_out = ""
            while time.time() - t_phase < dur:
                elapsed_p = time.time() - t_phase
                if not ping_out and elapsed_p >= dur * 0.45:
                    ping_out = probe_src.cmd(f"ping -c 4 -i 0.25 -W 1 {probe_dst.IP()}")
                snap = _read_telemetry(telemetry_path)
                if snap:
                    real_d = float(snap.get("real_demand_mbps", 0.0))
                    power_w = float(snap.get("simulated_energy", {}).get("total_power_w", 0.0))
                    ospf_w = _ospf_eee_power_w(real_d)
                    rec = {
                        "elapsed_s": round(time.time() - t0_global, 1),
                        "hour": hour,
                        "phase": label,
                        "target_mbps": target,
                        "measured_ovs_mbps": round(real_d, 2),
                        "ppo_raw_action": int(snap.get("ppo_raw_action", 0)),
                        "applied_action": int(snap.get("applied_action", 0)),
                        "active_cores": int(snap.get("active_core_count", 0)),
                        "overridden": bool(snap.get("overridden", False)),
                        "reason": str(snap.get("reason", "")),
                        "max_link_util": float(snap.get("max_link_util", 0.0)),
                        "power_w": round(power_w, 2),
                        "ospf_baseline_w": round(ospf_w, 2),
                        "max_chassis_w": float(snap.get("simulated_energy", {}).get("max_power_w", 9540.0)),
                        "cumulative_wakeup_j": float(snap.get("simulated_energy", {}).get("cumulative_wakeup_energy_j", 0.0)),
                    }
                    trace.append(rec)
                    phase_snaps.append(rec)
                time.sleep(1.5)

            loss_pct, rtt_ms = _parse_ping(ping_out)
            last = phase_snaps[-1] if phase_snaps else None
            if last:
                k6_map = [1, 2, 3, 4, 6, 7, 8, 9]
                ppo_c = k6_map[last["ppo_raw_action"]] if 0 <= last["ppo_raw_action"] < 8 else last["active_cores"]
                sav_ospf = (1.0 - last["power_w"] / max(1.0, last["ospf_baseline_w"])) * 100.0
                rtt_s = f"{rtt_ms:5.2f}" if rtt_ms is not None else "  N/A"
                print(
                    f"{hour:<6} | {label:<16} | {target:5.0f} M | {last['measured_ovs_mbps']:6.1f} M | "
                    f"{ppo_c:3d} | {last['active_cores']:3d} | {last['reason']:<10} | "
                    f"{loss_pct:5.1f}% | {rtt_s:>6} | {last['power_w']:6.0f}W | {last['ospf_baseline_w']:6.0f}W | {sav_ospf:4.1f}%"
                )
                phase_summaries.append(
                    {
                        **last,
                        "ppo_raw_cores": ppo_c,
                        "ping_loss_pct": loss_pct,
                        "ping_avg_rtt_ms": rtt_ms,
                        "savings_vs_ospf_eee_pct": round(sav_ospf, 2),
                    }
                )

        for src_h, dst_h, _ in pairs:
            src_h.cmd("killall -9 iperf >/dev/null 2>&1 || true")
            dst_h.cmd("killall -9 iperf >/dev/null 2>&1 || true")

    finally:
        info("\n[*] Stopping Mininet...\n")
        net.stop()

    mean_ppo_w = sum(p["power_w"] for p in trace) / max(1, len(trace))
    mean_ospf_w = sum(p["ospf_baseline_w"] for p in trace) / max(1, len(trace))
    mean_max_w = sum(p["max_chassis_w"] for p in trace) / max(1, len(trace))
    mean_loss = sum(p["ping_loss_pct"] for p in phase_summaries) / max(1, len(phase_summaries))
    rtts = [p["ping_avg_rtt_ms"] for p in phase_summaries if p["ping_avg_rtt_ms"] is not None]
    mean_rtt = sum(rtts) / max(1, len(rtts)) if rtts else None
    overrides = sum(1 for p in trace if p["overridden"])
    unique_cores = sorted(set(p["active_cores"] for p in trace))
    wakeup_j = trace[-1]["cumulative_wakeup_j"] if trace else 0.0

    summary = {
        "total_samples": len(trace),
        "total_phases": len(phase_summaries),
        "unique_core_counts_used": unique_cores,
        "peak_measured_ovs_mbps": round(max((p["measured_ovs_mbps"] for p in trace), default=0.0), 2),
        "mean_ppo_power_w": round(mean_ppo_w, 2),
        "mean_ospf_eee_power_w": round(mean_ospf_w, 2),
        "mean_savings_vs_ospf_eee_pct": round((1.0 - mean_ppo_w / max(1.0, mean_ospf_w)) * 100.0, 2),
        "mean_savings_vs_max_pct": round((1.0 - mean_ppo_w / max(1.0, mean_max_w)) * 100.0, 2),
        "cumulative_wakeup_energy_j": round(wakeup_j, 2),
        "mean_ping_loss_pct": round(mean_loss, 3),
        "mean_ping_rtt_ms": round(mean_rtt, 3) if mean_rtt is not None else None,
        "safety_overrides": overrides,
        "event_markers": event_markers,
    }

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "topology": "fattree_k6",
        "scale_mode": "1:1_REAL_1000Mbps_NO_SCALING",
        "hardware_energy_disclaimer": "Power (8W standby) & wake-up (350J) are analytical [SIMULATED_ENERGY] models.",
        "summary": summary,
        "phases": phase_summaries,
        "trace": trace,
    }

    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    if trace:
        _save_plot(trace, summary, output_png)
        info(f"[+] Dynamic 24h chart saved to {output_png}\n")

    info(f"[+] Dynamic 24h report saved to {output_json}\n")
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Continuous Dynamic 24h + Flash Crowd + Failover Mininet Test")
    parser.add_argument("--controller", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6653)
    parser.add_argument("--telemetry", default="results/live_sdn_telemetry.json")
    parser.add_argument("--out", default="results/mininet_dynamic_day.json")
    parser.add_argument("--plot", default="results/mininet_dynamic_day_curve.png")
    args = parser.parse_args()

    setLogLevel("warning")
    run_dynamic_day(
        controller_ip=args.controller,
        controller_port=args.port,
        telemetry_path=args.telemetry,
        output_json=args.out,
        output_png=args.plot,
    )
