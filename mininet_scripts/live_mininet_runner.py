#!/usr/bin/env python3
"""
Interactive Live Mininet Data Center Runner driven by the GreenNet-RL Web UI.

Starts Fat-Tree k=6 (45 real OVS switches, 54 hosts, 1:1 1000 Mbps) connected to the
OpenFlow 1.3 PPO controller, then listens to `results/live_mininet_cmd.json` written by
`src/web/server.py` whenever the user moves the Traffic Slider, clicks Night/Normal/Peak
presets, toggles Burst Mode, or toggles RL vs OSPF in the browser!

Continuously measures real inter-pod ICMP RTT (ms) & packet loss (%) and writes
`results/live_mininet_probe.json` for live display in the browser HUD.

Usage:
    sudo mn -c && sudo .venv/bin/python mininet_scripts/live_mininet_runner.py
    (Press Ctrl+C to cleanly stop Mininet.)
"""

import argparse
import json
import os
import re
import signal
import sys
import tempfile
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


def intensity_to_target_mbps(intensity: float, burst: bool) -> float:
    """Map Web UI slider intensity (0.25..2.50) + burst flag to real 1:1 Mbps across all 8 bands."""
    if burst:
        return 3360.0
    x = float(intensity)
    if x <= 0.25:
        return 0.0
    if x <= 0.35:
        return 48.0
    # Smooth piecewise curve covering all 8 Fat-Tree k=6 bands (48 Mbps -> 3360 Mbps)
    knots = [
        (0.35, 48.0),
        (0.50, 130.0),
        (0.65, 270.0),
        (0.85, 580.0),
        (1.15, 1050.0),
        (1.45, 1680.0),
        (1.85, 2460.0),
        (2.30, 3360.0),
        (2.50, 3480.0),
    ]
    for (x0, y0), (x1, y1) in zip(knots[:-1], knots[1:]):
        if x <= x1:
            t = (x - x0) / max(1e-6, (x1 - x0))
            return round(y0 + t * (y1 - y0), 1)
    return 3480.0


def _read_cmd(cmd_path: str):
    if not os.path.exists(cmd_path):
        return {"intensity": 0.85, "burst": False, "mode": "RL"}
    try:
        with open(cmd_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {"intensity": 0.85, "burst": False, "mode": "RL"}


def _write_json_atomic(path: str, data: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def _parse_ping(raw: str):
    loss_m = re.search(r"(\d+(?:\.\d+)?)%\s+packet loss", raw)
    rtt_m = re.search(r"rtt min/avg/max/mdev = [\d.]+/([\d.]+)/", raw)
    return (float(loss_m.group(1)) if loss_m else 0.0), (float(rtt_m.group(1)) if rtt_m else 0.25)


def run_interactive(
    controller_ip="127.0.0.1",
    controller_port=6653,
    cmd_path="results/live_mininet_cmd.json",
    probe_path="results/live_mininet_probe.json",
):
    stop_flag = False

    def _on_signal(_sig, _frame):
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    info("[*] Starting interactive Fat-Tree k=6 (45 OVS switches, 54 hosts, 1:1 1000 Mbps)...\n")
    topo = FatTreeTopo(k=6, bw=1000.0, use_tc=False)
    net = Mininet(topo=topo, link=Link, switch=OVSSwitch, controller=None)
    net.addController("c0", controller=RemoteController, ip=controller_ip, port=controller_port)
    net.start()

    probe_src = net.get("h_0_2_0")
    probe_dst = net.get("h_3_2_0")
    pairs = [(net.get(s), net.get(d), 5300 + i) for i, (s, d) in enumerate(INTER_POD_PAIRS_K6)]

    try:
        info("[*] Starting UDP receivers on 12 inter-pod destination hosts...\n")
        for _, dst_h, port in pairs:
            dst_h.cmd(f"iperf -s -u -p {port} >/dev/null 2>&1 &")
        time.sleep(2.0)

        info("[*] Warming OpenFlow 1.3 ARP Proxy across host pairs...\n")
        for src_h, dst_h, _ in pairs:
            src_h.cmd(f"ping -c 1 -W 1 {dst_h.IP()} >/dev/null 2>&1")
        probe_src.cmd(f"ping -c 1 -W 1 {probe_dst.IP()} >/dev/null 2>&1")

        print(
            "\n=======================================================================\n"
            "  CANLI MININET (45 OVS Switch, 54 Host, 1:1 1000 Mbps) HAZIR!\n"
            "  Tarayicida http://127.0.0.1:8000 adresini acip 'Canli Mininet' secin.\n"
            "  Slider / Gece / Normal / Yogun / Burst / OSPF butonlari gercek\n"
            "  OpenFlow 1.3 trafigini anlik degistirecektir. (Cikis: Ctrl+C)\n"
            "=======================================================================\n",
            flush=True,
        )

        active_target_mbps = -1.0
        last_refresh = 0.0
        last_probe = 0.0

        while not stop_flag:
            now = time.time()
            cmd = _read_cmd(cmd_path)
            target_mbps = intensity_to_target_mbps(
                float(cmd.get("intensity", 0.85)),
                bool(cmd.get("burst", False)),
            )

            # Restart iperf streams when target changes or every 45s (so long-running streams never expire)
            if abs(target_mbps - active_target_mbps) >= 1.0 or (target_mbps > 0 and now - last_refresh > 45.0):
                for src_h, _, _ in pairs:
                    src_h.cmd("pkill -9 -f 'iperf -c' >/dev/null 2>&1 || true")
                if target_mbps > 0:
                    per_flow = target_mbps / len(pairs)
                    for src_h, dst_h, port in pairs:
                        src_h.cmd(
                            f"iperf -c {dst_h.IP()} -u -p {port} -b {per_flow:.2f}M -l 1400 -t 60 "
                            f">/dev/null 2>&1 &"
                        )
                if abs(target_mbps - active_target_mbps) >= 1.0:
                    print(
                        f"[{time.strftime('%H:%M:%S')}] Web UI -> Real Mininet Traffic = {target_mbps:.0f} Mbps "
                        f"(intensity={cmd.get('intensity')}, burst={cmd.get('burst')}, mode={cmd.get('mode', 'RL')})",
                        flush=True,
                    )
                active_target_mbps = target_mbps
                last_refresh = now

            # Measure real ICMP RTT & packet loss every 2.5s for the Web UI HUD
            if now - last_probe >= 2.5:
                ping_out = probe_src.cmd(f"ping -c 3 -i 0.2 -W 1 {probe_dst.IP()}")
                loss_pct, rtt_ms = _parse_ping(ping_out)
                _write_json_atomic(
                    probe_path,
                    {
                        "timestamp": now,
                        "target_mbps": target_mbps,
                        "ping_loss_pct": loss_pct,
                        "ping_rtt_ms": rtt_ms,
                        "active_flows": len(pairs) if target_mbps > 0 else 0,
                    },
                )
                last_probe = now

            time.sleep(0.5)

    finally:
        info("\n[*] Cleaning up iperf and stopping Mininet...\n")
        for src_h, dst_h, _ in pairs:
            src_h.cmd("killall -9 iperf >/dev/null 2>&1 || true")
            dst_h.cmd("killall -9 iperf >/dev/null 2>&1 || true")
        if os.path.exists(probe_path):
            try:
                os.remove(probe_path)
            except OSError:
                pass
        net.stop()
        info("[+] Mininet stopped cleanly.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Interactive Live Mininet Runner controlled by Web UI")
    parser.add_argument("--controller", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6653)
    parser.add_argument("--cmd", default=os.path.join(PROJECT_ROOT, "results", "live_mininet_cmd.json"))
    parser.add_argument("--probe", default=os.path.join(PROJECT_ROOT, "results", "live_mininet_probe.json"))
    args = parser.parse_args()

    setLogLevel("warning")
    run_interactive(
        controller_ip=args.controller,
        controller_port=args.port,
        cmd_path=args.cmd,
        probe_path=args.probe,
    )
