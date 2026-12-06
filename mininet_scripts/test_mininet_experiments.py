#!/usr/bin/env python3
"""
Automated Mininet Validation & Live PPO OpenFlow Benchmark Suite for GreenNet-RL.
Runs:
  1. Connectivity & Full/Sampled Reachability Test (real OpenFlow 1.3 + ARP Proxy)
  2. RTT Latency Test (inter-pod ping)
  3. Dynamic Traffic Scaling Test (Idle -> Light iperf -> Heavy multi-flow iperf -> Idle)
     verifying live PPO core switch sleep/wake decisions via real OpenFlow telemetry
  4. Core Link Failure Injection & OpenFlow Failover / Recovery Test

ACADEMIC & HARDWARE NOTE:
Switch sleep states (8W Low-Power Standby) and IEEE 802.3az EEE power transitions are
analytical SIMULATION models. Mininet testbeds execute true packet forwarding (OVS),
true queuing delay, and real OpenFlow 1.3 flow-mods & port down/up operations.
Hardware power measurements are tagged as [SIMULATED_ENERGY].

Usage (Linux with Mininet + running os-ken/Ryu controller):
    sudo .venv/bin/python mininet_scripts/test_mininet_experiments.py --k 6 --bw 10
"""

import argparse
import json
import os
import sys
import time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Check if mininet is available in current environment
try:
    from mininet.link import TCLink
    from mininet.log import info, setLogLevel
    from mininet.net import Mininet
    from mininet.node import OVSSwitch, RemoteController
    from mininet_scripts.fattree_topo import FatTreeTopo

    MININET_AVAILABLE = True
except ImportError:
    MININET_AVAILABLE = False


def _read_telemetry(telemetry_path):
    if not telemetry_path or not os.path.exists(telemetry_path):
        return None
    try:
        with open(telemetry_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _wait_for_controller_ready(telemetry_path, expected_switches, timeout_s=30.0):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        snap = _read_telemetry(telemetry_path)
        if snap and snap.get("switches_connected", 0) >= expected_switches and snap.get("step", 0) >= 1:
            return snap
        time.sleep(1.0)
    return _read_telemetry(telemetry_path)


def run_mininet_suite(
    controller_ip="127.0.0.1",
    controller_port=6653,
    output_json="results/mininet_test_results.json",
    k=6,
    bw=10.0,
    telemetry_path="results/live_sdn_telemetry.json",
):
    if not MININET_AVAILABLE:
        print("[!] Mininet is not installed in this environment (e.g. Windows host).")
        print("[*] To execute hardware testbed: Run this script inside Linux / WSL2 with Open vSwitch and Mininet.")
        return {"status": "skipped", "reason": "Mininet library not available on host OS"}

    info(f"[*] Starting Fat-Tree k={k} Mininet topology (bw={bw} Mbps) for live PPO validation...\n")
    topo = FatTreeTopo(k=k, bw=bw, delay="1ms")
    net = Mininet(topo=topo, link=TCLink, switch=OVSSwitch, controller=None)
    net.addController("c0", controller=RemoteController, ip=controller_ip, port=controller_port)
    net.start()

    results = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "topology": f"fattree_k{k}",
        "link_bw_mbps": bw,
        "switches": len(net.switches),
        "hosts": len(net.hosts),
        "hardware_energy_disclaimer": "Power (8W standby) and EEE LPI metrics are analytical SIMULATION models.",
        "tests": {},
    }

    try:
        info("[*] Waiting for all OVS switches to register with controller & install OpenFlow 1.3 tables...\n")
        ready_snap = _wait_for_controller_ready(telemetry_path, len(net.switches), timeout_s=35.0)
        if ready_snap:
            info(
                f"[+] Controller synchronized: {ready_snap.get('switches_connected')}/{len(net.switches)} switches, "
                f"step={ready_snap.get('step')}, active_cores={ready_snap.get('active_core_count')}\n"
            )
        else:
            info("[!] Telemetry file not yet updated; proceeding after short settle wait...\n")
            time.sleep(5)

        # Select representative inter-pod host pairs
        if k == 6:
            pair_names = [
                ("h_0_0_0", "h_3_0_0"),
                ("h_1_0_0", "h_4_0_0"),
                ("h_2_0_0", "h_5_0_0"),
                ("h_0_1_0", "h_3_1_0"),
                ("h_1_1_0", "h_4_1_0"),
                ("h_2_1_0", "h_5_1_0"),
            ]
            ping_hosts = [net.get(f"h_{p}_0_0") for p in range(6)] + [net.get(f"h_{p}_2_2") for p in range(6)]
        else:
            pair_names = [
                ("h_0_0_0", "h_2_0_0"),
                ("h_1_0_0", "h_3_0_0"),
                ("h_0_1_0", "h_2_1_0"),
                ("h_1_1_0", "h_3_1_0"),
            ]
            ping_hosts = list(net.hosts)

        # Test 1: Connectivity & Reachability
        info(f"[*] Test 1: Reachability check across {len(ping_hosts)} hosts (all pods)...\n")
        loss = net.ping(ping_hosts, timeout=1)
        results["tests"]["reachability"] = {
            "hosts_tested": len(ping_hosts),
            "loss_percent": loss,
            "passed": (loss < 1.0),
        }

        # Test 2: Inter-Pod RTT Latency
        h1 = net.get(pair_names[0][0])
        h2 = net.get(pair_names[0][1])
        info(f"[*] Test 2: Inter-pod ping latency ({h1.name} -> {h2.name})...\n")
        ping_out = h1.cmd(f"ping -c 10 -i 0.2 {h2.IP()}")
        results["tests"]["ping_latency"] = {
            "src": h1.name,
            "dst": h2.name,
            "raw_output": ping_out.strip(),
            "passed": "0% packet loss" in ping_out,
        }

        # Test 3: Dynamic PPO Scaling under Real OpenFlow Traffic (Idle -> Heavy -> Idle)
        info("[*] Test 3a: Idle phase (waiting for PPO to put redundant core switches to sleep)...\n")
        time.sleep(14)
        idle_snap = _read_telemetry(telemetry_path)
        info(f"    Idle telemetry: {idle_snap.get('active_core_count') if idle_snap else 'N/A'} active cores\n")

        info(f"[*] Test 3b: Heavy multi-flow iperf load ({len(pair_names)} inter-pod TCP streams)...\n")
        servers = []
        clients = []
        for idx, (src_name, dst_name) in enumerate(pair_names):
            src_h = net.get(src_name)
            dst_h = net.get(dst_name)
            port = 5001 + idx
            dst_h.cmd(f"iperf -s -p {port} >/dev/null 2>&1 &")
            servers.append(dst_h)
            clients.append((src_h, dst_h, port))
        time.sleep(1)

        # Launch parallel sustained flows for 14 seconds
        for src_h, dst_h, port in clients:
            src_h.cmd(f"iperf -c {dst_h.IP()} -p {port} -t 14 >/tmp/iperf_{src_h.name}.log 2>&1 &")

        peak_cores = 0
        peak_demand = 0.0
        heavy_snaps = []
        for _ in range(7):
            time.sleep(2)
            snap = _read_telemetry(telemetry_path)
            if snap:
                heavy_snaps.append(
                    {
                        "step": snap.get("step"),
                        "ppo_raw_action": snap.get("ppo_raw_action"),
                        "applied_action": snap.get("applied_action"),
                        "active_core_count": snap.get("active_core_count"),
                        "real_demand_mbps": snap.get("real_demand_mbps"),
                        "env_scaled_demand_mbps": snap.get("env_scaled_demand_mbps"),
                        "max_link_util": snap.get("max_link_util"),
                        "power_w": snap.get("simulated_energy", {}).get("total_power_w"),
                        "savings_pct": snap.get("simulated_energy", {}).get("energy_savings_percent"),
                    }
                )
                peak_cores = max(peak_cores, int(snap.get("active_core_count", 0)))
                peak_demand = max(peak_demand, float(snap.get("real_demand_mbps", 0.0)))

        # Collect iperf throughput outputs
        iperf_logs = {}
        for src_h, _, _ in clients:
            out = src_h.cmd(f"cat /tmp/iperf_{src_h.name}.log")
            iperf_logs[src_h.name] = out.strip()
        for dst_h in servers:
            dst_h.cmd("killall -9 iperf >/dev/null 2>&1 || true")

        info(f"    Heavy load peak: {peak_demand:.2f} Mbps real -> {peak_cores} active cores\n")

        info("[*] Test 3c: Cool-down to idle (verifying PPO scales cores back down)...\n")
        time.sleep(16)
        cooldown_snap = _read_telemetry(telemetry_path)
        info(
            f"    Post-load idle: {cooldown_snap.get('active_core_count') if cooldown_snap else 'N/A'} active cores\n"
        )

        idle_cores = int(idle_snap.get("active_core_count", 99)) if idle_snap else None
        cooldown_cores = int(cooldown_snap.get("active_core_count", 99)) if cooldown_snap else None
        scaling_passed = (
            idle_cores is not None
            and cooldown_cores is not None
            and peak_cores > idle_cores
            and cooldown_cores < peak_cores
        )
        results["tests"]["dynamic_ppo_scaling"] = {
            "idle_active_cores": idle_cores,
            "idle_power_w": idle_snap.get("simulated_energy", {}).get("total_power_w") if idle_snap else None,
            "idle_savings_pct": idle_snap.get("simulated_energy", {}).get("energy_savings_percent") if idle_snap else None,
            "heavy_peak_active_cores": peak_cores,
            "heavy_peak_real_demand_mbps": round(peak_demand, 2),
            "heavy_trace": heavy_snaps,
            "cooldown_active_cores": cooldown_cores,
            "cooldown_savings_pct": cooldown_snap.get("simulated_energy", {}).get("energy_savings_percent") if cooldown_snap else None,
            "iperf_logs": iperf_logs,
            "passed": scaling_passed,
        }

        # Test 4: Link Failure Injection & OpenFlow Failover / Recovery
        info("[*] Test 4: Link Failure (Disconnecting active core link a_0_0 <-> c_0_0)...\n")
        net.configLinkStatus("a_0_0", "c_0_0", "down")
        time.sleep(4)
        failover_loss = net.ping([h1, h2], timeout=1)
        results["tests"]["link_failure_failover"] = {
            "loss_percent": failover_loss,
            "passed": (failover_loss == 0.0),
        }

        info("[*] Recovering link (Bringing a_0_0 <-> c_0_0 back UP)...\n")
        net.configLinkStatus("a_0_0", "c_0_0", "up")
        time.sleep(4)
        recovery_loss = net.ping([h1, h2], timeout=1)
        results["tests"]["link_recovery"] = {
            "loss_percent": recovery_loss,
            "passed": (recovery_loss == 0.0),
        }

    finally:
        info("[*] Stopping Mininet...\n")
        net.stop()

    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    info(f"[+] Mininet experiment results saved to {output_json}\n")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Automated Mininet + PPO OpenFlow Benchmark")
    parser.add_argument("--k", type=int, default=6, choices=[4, 6], help="Fat-Tree arity k (4 or 6)")
    parser.add_argument("--bw", type=float, default=10.0, help="Link bandwidth in Mbps")
    parser.add_argument("--controller", default="127.0.0.1", help="Controller IP")
    parser.add_argument("--port", type=int, default=6653, help="Controller OpenFlow port")
    parser.add_argument("--telemetry", default="results/live_sdn_telemetry.json", help="Live telemetry JSON path")
    parser.add_argument("--out", default="results/mininet_test_results.json", help="Output JSON path")
    args = parser.parse_args()

    if MININET_AVAILABLE:
        setLogLevel("info")
    run_mininet_suite(
        controller_ip=args.controller,
        controller_port=args.port,
        output_json=args.out,
        k=args.k,
        bw=args.bw,
        telemetry_path=args.telemetry,
    )
