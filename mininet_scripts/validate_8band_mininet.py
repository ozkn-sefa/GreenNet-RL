#!/usr/bin/env python3
"""
1:1 Multi-Gbps 8-Band Digital Twin vs Real Mininet/OVS Validation for GreenNet-RL (Fat-Tree k=6).

NO artificial bandwidth scaling: controller runs at link_capacity = 1000 Mbps (1 Gbps),
matching GreenNetworkEnv 1-to-1. Real UDP/TCP packets are generated across 12 inter-pod
host pairs from 0 Mbps up to 3.4 Gbps (and ramped back down) to validate that the trained
PPO neural network (use_shield=False) smoothly scales core switches across all 8 capacity bands:
    1 -> 2 -> 3 -> 4 -> 6 -> 7 -> 8 -> 9 -> 4 -> 1 cores

Usage:
    # Terminal 1 (Controller at 1:1 1000 Mbps):
    .venv/bin/python -u mininet_scripts/ryu_green_controller.py --topo fattree_k6 --bw 1000 --poll 2 --dwell 4

    # Terminal 2 (Real Mininet 8-band 1:1 validation):
    sudo mn -c && sudo .venv/bin/python mininet_scripts/validate_8band_mininet.py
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


# 12 distinct inter-pod host pairs distributed evenly across all 6 pods & edge switches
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

# All 8 Digital Twin traffic bands + ramp-down verification (1:1 real Mbps, NO scaling)
TRAFFIC_BANDS = [
    {"name": "B0_Idle",         "target_mbps": 0,    "expected_cores": 1, "duration_s": 8},
    {"name": "B1_VeryLow_48M",  "target_mbps": 48,   "expected_cores": 1, "duration_s": 10},
    {"name": "B2_Low_120M",     "target_mbps": 120,  "expected_cores": 2, "duration_s": 10},
    {"name": "B3_Light_240M",   "target_mbps": 240,  "expected_cores": 3, "duration_s": 10},
    {"name": "B4_MedLow_540M",  "target_mbps": 540,  "expected_cores": 4, "duration_s": 10},
    {"name": "B5_Med_960M",     "target_mbps": 960,  "expected_cores": 6, "duration_s": 10},
    {"name": "B6_MedHigh_1.56G","target_mbps": 1560, "expected_cores": 7, "duration_s": 10},
    {"name": "B7_High_2.28G",   "target_mbps": 2280, "expected_cores": 8, "duration_s": 10},
    {"name": "B8_Peak_3.36G",   "target_mbps": 3360, "expected_cores": 9, "duration_s": 12},
    {"name": "R1_RampDown_540M","target_mbps": 540,  "expected_cores": 4, "duration_s": 12},
    {"name": "R2_RampDown_Idle","target_mbps": 0,    "expected_cores": 1, "duration_s": 10},
]


def _read_telemetry(path):
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _parse_ping_stats(raw):
    loss_m = re.search(r"(\d+(?:\.\d+)?)%\s+packet loss", raw)
    rtt_m = re.search(r"rtt min/avg/max/mdev = [\d.]+/([\d.]+)/", raw)
    loss_pct = float(loss_m.group(1)) if loss_m else 100.0
    avg_rtt_ms = float(rtt_m.group(1)) if rtt_m else None
    return loss_pct, avg_rtt_ms


def _wait_controller(telemetry_path, expected_switches, timeout_s=40.0):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        snap = _read_telemetry(telemetry_path)
        if snap and snap.get("switches_connected", 0) >= expected_switches and snap.get("step", 0) >= 1:
            return snap
        time.sleep(1.0)
    return _read_telemetry(telemetry_path)


def run_8band_validation(
    controller_ip="127.0.0.1",
    controller_port=6653,
    telemetry_path="results/live_sdn_telemetry.json",
    output_json="results/mininet_8band_validation.json",
):
    info("[*] Starting Fat-Tree k=6 (45 OVS switches, 54 hosts, native 1 Gbps kernel links)...\n")
    topo = FatTreeTopo(k=6, bw=1000.0, use_tc=False)
    net = Mininet(topo=topo, link=Link, switch=OVSSwitch, controller=None)
    net.addController("c0", controller=RemoteController, ip=controller_ip, port=controller_port)
    net.start()

    probe_src = net.get("h_0_2_0")
    probe_dst = net.get("h_3_2_0")

    results = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "topology": "fattree_k6",
        "scale_mode": "1:1_REAL_1000Mbps_NO_SCALING",
        "switches": len(net.switches),
        "hosts": len(net.hosts),
        "hardware_energy_disclaimer": "Power (8W standby) & wake-up (350J) are analytical [SIMULATED_ENERGY] models.",
        "bands": [],
    }

    try:
        info("[*] Waiting for all 45 OVS switches to sync with OpenFlow 1.3 PPO controller...\n")
        ready = _wait_controller(telemetry_path, len(net.switches), timeout_s=40.0)
        if not ready:
            raise RuntimeError("Controller telemetry not detected. Ensure ryu_green_controller.py is running.")
        info(f"[+] Controller ready (step={ready.get('step')}, bw={ready.get('link_bw_mbps')} Mbps)\n")

        # Start persistent UDP iperf servers on all 12 destination hosts
        pairs = [(net.get(s), net.get(d), 5100 + i) for i, (s, d) in enumerate(INTER_POD_PAIRS_K6)]
        for _, dst_h, port in pairs:
            dst_h.cmd(f"iperf -s -u -p {port} >/dev/null 2>&1 &")
        time.sleep(1.0)

        # Warm ARP on all flow & probe hosts so first packets go straight through OVS kernel fast path
        info("[*] Warming OpenFlow ARP Proxy for all active host pairs...\n")
        for src_h, dst_h, _ in pairs:
            src_h.cmd(f"ping -c 1 -W 1 {dst_h.IP()} >/dev/null 2>&1")
        probe_src.cmd(f"ping -c 1 -W 1 {probe_dst.IP()} >/dev/null 2>&1")

        header = (
            f"\n{'Band':<18} | {'Target':>8} | {'OVS Real':>9} | {'Exp':>3} | "
            f"{'PPO':>3} | {'App':>3} | {'Reason':<10} | {'PingLoss':>8} | {'RTT ms':>7} | {'Power W':>8} | {'Save%':>6}"
        )
        print(header)
        print("-" * len(header))

        for band in TRAFFIC_BANDS:
            name = band["name"]
            target = band["target_mbps"]
            exp_cores = band["expected_cores"]
            dur = band["duration_s"]

            # Kill any leftover iperf client streams from prior band
            for src_h, _, _ in pairs:
                src_h.cmd("pkill -9 -f 'iperf -c' >/dev/null 2>&1 || true")
            time.sleep(0.3)

            if target > 0:
                per_flow_mbps = target / len(pairs)
                # Send rate-controlled real UDP packets (1400-byte datagrams) across all 12 inter-pod pairs
                for src_h, dst_h, port in pairs:
                    src_h.cmd(
                        f"iperf -c {dst_h.IP()} -u -p {port} -b {per_flow_mbps:.2f}M -l 1400 -t {dur} "
                        f">/dev/null 2>&1 &"
                    )

            # Collect telemetry samples across the band window; focus on settled tail samples
            samples = []
            t_start = time.time()
            ping_out = ""
            while time.time() - t_start < dur:
                elapsed = time.time() - t_start
                if not ping_out and elapsed >= dur * 0.45:
                    ping_out = probe_src.cmd(f"ping -c 5 -i 0.25 -W 1 {probe_dst.IP()}")
                snap = _read_telemetry(telemetry_path)
                if snap:
                    samples.append(snap)
                time.sleep(1.5)

            # Use settled samples (last 3 telemetry snapshots)
            settled = samples[-3:] if len(samples) >= 3 else samples
            if not settled:
                continue

            # Pick the last settled sample for representative state, and max demand observed in settled window
            last = settled[-1]
            measured_mbps = max(float(s.get("real_demand_mbps", 0.0)) for s in settled)
            # Representative core count = last settled decision (after dwell/adaptation)
            ppo_raw_act = int(last.get("ppo_raw_action", 0))
            applied_act = int(last.get("applied_action", 0))
            active_cores = int(last.get("active_core_count", 0))
            reason = str(last.get("reason", ""))
            max_util = float(last.get("max_link_util", 0.0))
            energy = last.get("simulated_energy", {})
            power_w = float(energy.get("total_power_w", 0.0))
            save_pct = float(energy.get("energy_savings_percent", 0.0))
            ping_loss, rtt_ms = _parse_ping_stats(ping_out)

            # Map raw action to raw core count for k=6
            k6_cores_for_act = [1, 2, 3, 4, 6, 7, 8, 9]
            ppo_raw_cores = k6_cores_for_act[ppo_raw_act] if 0 <= ppo_raw_act < 8 else active_cores

            rtt_str = f"{rtt_ms:6.2f}" if rtt_ms is not None else "   N/A"
            print(
                f"{name:<18} | {target:6.0f} M | {measured_mbps:7.1f} M | {exp_cores:3d} | "
                f"{ppo_raw_cores:3d} | {active_cores:3d} | {reason:<10} | {ping_loss:7.1f}% | {rtt_str:>7} | "
                f"{power_w:7.1f}W | {save_pct:5.1f}%"
            )

            results["bands"].append(
                {
                    "band": name,
                    "target_mbps": target,
                    "measured_ovs_mbps": round(measured_mbps, 2),
                    "expected_digital_twin_cores": exp_cores,
                    "ppo_raw_action": ppo_raw_act,
                    "ppo_raw_cores": ppo_raw_cores,
                    "applied_action": applied_act,
                    "applied_cores": active_cores,
                    "reason": reason,
                    "max_link_util": round(max_util, 4),
                    "ping_loss_percent": ping_loss,
                    "ping_avg_rtt_ms": rtt_ms,
                    "simulated_power_w": power_w,
                    "simulated_savings_pct": save_pct,
                }
            )

        # Clean up iperf processes
        for src_h, dst_h, _ in pairs:
            src_h.cmd("killall -9 iperf >/dev/null 2>&1 || true")
            dst_h.cmd("killall -9 iperf >/dev/null 2>&1 || true")

    finally:
        info("\n[*] Stopping Mininet...\n")
        net.stop()

    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    info(f"[+] 8-band 1:1 validation saved to {output_json}\n")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="1:1 Multi-Gbps 8-Band Digital Twin vs Mininet Validation")
    parser.add_argument("--controller", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6653)
    parser.add_argument("--telemetry", default="results/live_sdn_telemetry.json")
    parser.add_argument("--out", default="results/mininet_8band_validation.json")
    args = parser.parse_args()

    setLogLevel("warning")
    run_8band_validation(
        controller_ip=args.controller,
        controller_port=args.port,
        telemetry_path=args.telemetry,
        output_json=args.out,
    )
