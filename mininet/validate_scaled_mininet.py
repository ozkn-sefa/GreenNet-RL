#!/usr/bin/env python3
"""
GreenNet-RL Final — 1:6.75 Scaled Real Mininet + Open vSwitch Validation & Plotter.

Builds Fat-Tree k=6 (45 real OVS switches, 54 hosts) with deterministic DPIDs/ports/MACs/IPs
matching `GreenNet-RL-Final/src/sdn/policy_bridge.py`.

Bandwidth Scaling (default):
  - Twin (training) : 1000 Mbps links | 1.5 -> 27.0 Gbps traffic (50% of 54 Gbps bisection)
  - Mininet (VM)    : 148.15 Mbps links (~1:6.75) | 222 Mbps -> 4.0 Gbps real packets (same % utilization!)

Outputs saved to `results/mininet_final/`:
  - mininet_final_verification.png  (4-panel publication chart)
  - mininet_final_results.json      (summary metrics + full trace + phase table)
  - mininet_final_trace.csv         (flat table for Excel / LaTeX)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
from mininet.link import Link, TCLink
from mininet.log import info, setLogLevel
from mininet.net import Mininet
from mininet.node import OVSSwitch, RemoteController
from mininet.topo import Topo

from src.network.topology import FatTreeTopology
from src.sdn.policy_bridge import build_dpid_map, build_port_map, host_ip, host_mac

SCALE_REF_GBPS = 27.0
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


class ScaledFatTreeK6Topo(Topo):
    """Deterministic Fat-Tree k=6 (45 switches, 54 hosts) aligned 1:1 with PolicyBridge."""

    def build(self, bw_mbps: float = 148.15, use_tc: bool = False, delay: str = "0.1ms"):
        topo = FatTreeTopology(k=6)
        dpid_map = build_dpid_map(topo)
        port_map = build_port_map(topo)
        mac_map = host_mac(topo)
        ip_map = host_ip(topo)

        for sw in topo.switches:
            self.addSwitch(
                sw,
                dpid=f"{dpid_map[sw]:016x}",
                protocols="OpenFlow13",
                failMode="secure",
            )
        for h in topo.hosts:
            self.addHost(h, mac=mac_map[h], ip=f"{ip_map[h]}/16")

        link_opts = {"bw": float(bw_mbps), "delay": str(delay), "loss": 0} if use_tc else {}
        for u, v in topo.get_links():
            p1 = port_map[u][v] if u in dpid_map else None
            p2 = port_map[v][u] if v in dpid_map else None
            self.addLink(u, v, port1=p1, port2=p2, **link_opts)


def build_diurnal_schedule(max_gbps: float = 4.0, phase_dur_s: int = 8) -> List[dict]:
    """18-phase diurnal curve covering 1.5 -> 27.0 Gbps scaled to max_gbps (e.g. 0.22 -> 4.0 Gbps)."""
    scale = max_gbps / SCALE_REF_GBPS
    twin_gbps = [
        ("00:00", "Night_Min", 1.5),
        ("02:00", "Night_Low", 2.8),
        ("04:00", "PreDawn", 4.5),
        ("06:00", "Morning_1", 7.0),
        ("08:00", "Morning_2", 10.5),
        ("09:30", "Workday", 14.5),
        ("11:00", "Midday", 19.0),
        ("12:00", "Peak_High", 24.0),
        ("13:00", "Peak_Max", 27.0),
        ("14:00", "Flash_Drop", 10.0),
        ("15:00", "Burst_Jump", 25.0),
        ("16:30", "Afternoon", 18.0),
        ("18:00", "Evening_1", 13.5),
        ("19:00", "Evening_2", 9.0),
        ("20:30", "Cool_1", 6.0),
        ("21:30", "Cool_2", 4.0),
        ("22:30", "LateNight", 2.5),
        ("23:30", "Midnight", 1.5),
    ]
    return [
        {
            "label": f"{hr} {lbl}",
            "twin_gbps": g,
            "target_mbps": round(g * 1000.0 * scale, 1),
            "dur_s": phase_dur_s,
        }
        for hr, lbl, g in twin_gbps
    ]


def build_alibaba_schedule(max_gbps: float = 4.0, phase_dur_s: int = 8, num_phases: int = 24) -> List[dict]:
    """Sample unseen last-15% test slice of real Alibaba PAI 2020 scaled to max_gbps."""
    pai_csv = Path(PROJECT_ROOT) / "data" / "alibaba" / "pai_job_no_estimate_100K.csv"
    if not pai_csv.exists():
        raise FileNotFoundError(f"Alibaba CSV not found: {pai_csv}")

    buckets: Dict[int, float] = {}
    with pai_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                t = float(row["submit_time"])
                inst = max(1.0, float(row.get("num_inst") or 1.0))
                cpu = max(0.5, float(row.get("num_cpu") or 1.0))
                gpu = max(0.0, float(row.get("num_gpu") or 0.0))
                dur = max(1.0, min(3600.0, float(row.get("duration") or 10.0)))
            except (ValueError, TypeError):
                continue
            b = int(t // 600)
            buckets[b] = buckets.get(b, 0.0) + inst * (1.0 + 4.0 * gpu + 0.15 * cpu) * np.log1p(dur / 30.0)

    b_min, b_max = min(buckets), max(buckets)
    raw = np.array([buckets.get(b, 0.0) for b in range(b_min, b_max + 1)], dtype=np.float64)
    n = len(raw)
    train_end = int(n * 0.70)
    test_start = int(n * 0.85) + 4
    smooth = np.zeros_like(raw)
    smooth[0] = raw[0]
    for i in range(1, n):
        smooth[i] = 0.65 * raw[i] + 0.35 * smooth[i - 1]
    train_p98 = max(1e-6, float(np.percentile(smooth[:train_end], 98)))
    norm = np.clip(smooth / train_p98, 0.0, 1.0)
    test_twin = 1.5 + (27.0 - 1.5) * np.power(norm[test_start:], 1.05)

    idxs = np.linspace(0, len(test_twin) - 1, num_phases).astype(int)
    scale = max_gbps / SCALE_REF_GBPS
    return [
        {
            "label": f"PAI #{int(idx)}",
            "twin_gbps": round(float(test_twin[idx]), 2),
            "target_mbps": round(float(test_twin[idx]) * 1000.0 * scale, 1),
            "dur_s": phase_dur_s,
        }
        for idx in idxs
    ]


def _read_telemetry(path: str) -> Optional[dict]:
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _parse_ping(raw: str) -> Tuple[float, Optional[float]]:
    loss_m = re.search(r"(\d+(?:\.\d+)?)%\s+packet loss", raw)
    rtt_m = re.search(r"rtt min/avg/max/mdev = [\d.]+/([\d.]+)/", raw)
    return (float(loss_m.group(1)) if loss_m else 100.0), (float(rtt_m.group(1)) if rtt_m else None)


def _stop_iperf_clients(active_procs: List[subprocess.Popen]) -> None:
    for proc in active_procs:
        try:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=0.5)
        except (OSError, subprocess.TimeoutExpired):
            pass
    active_procs.clear()
    subprocess.run(
        ["pkill", "-9", "-f", "iperf -c"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )


def _wait_controller(telemetry_path: str, expected_switches: int, timeout_s: float = 50.0) -> Optional[dict]:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        snap = _read_telemetry(telemetry_path)
        if snap and snap.get("switches_connected", 0) >= expected_switches and snap.get("step", 0) >= 1:
            return snap
        time.sleep(1.0)
    return _read_telemetry(telemetry_path)


def save_csv(trace: List[dict], csv_path: str) -> None:
    if not trace:
        return
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    fields = list(trace[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(trace)


def save_plot(trace: List[dict], summary: dict, png_path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ts = np.array([p["elapsed_s"] for p in trace])
    ovs_gbps = np.array([p["measured_ovs_mbps"] / 1000.0 for p in trace])
    twin_gbps = np.array([p["env_scaled_demand_gbps"] for p in trace])
    cores = np.array([p["active_cores"] for p in trace])
    pwr_ppo = np.array([p["power_w"] for p in trace])
    pwr_ospf = np.array([p["ospf_eee_power_w"] for p in trace])
    rtts = [p["ping_avg_rtt_ms"] if p["ping_avg_rtt_ms"] is not None else np.nan for p in trace]
    losses = [p["ping_loss_pct"] if p["ping_loss_pct"] is not None else np.nan for p in trace]

    fig, axes = plt.subplots(4, 1, figsize=(12.8, 10.2), dpi=160, sharex=True)
    fig.suptitle(
        f"GreenNet-RL Final — Gerçek Mininet + OVS (Fat-Tree k=6, 45 Switch, 54 Host, 1:{summary['scale_factor']:.2f} Ölçek)\n"
        f"Profil: {summary['profile']} | Tasarruf (vs OSPF+EEE): %{summary['savings_vs_ospf_eee_pct']:.2f} | "
        f"vs Max Şasi: %{summary['savings_vs_max_chassis_pct']:.2f} | "
        f"Korelasyon r = {summary['corr_r']:.3f} | Ort. Ping RTT: {summary['mean_ping_rtt_ms']} ms | "
        f"Kayıp: %{summary['mean_ping_loss_pct']:.2f}",
        fontsize=10.8,
        fontweight="bold",
    )

    # Panel 1: Real OVS traffic (and right axis: 27 Gbps digital-twin equivalent)
    axes[0].fill_between(ts, 0, ovs_gbps, color="#bae6fd", alpha=0.5)
    axes[0].plot(ts, ovs_gbps, color="#0284c7", lw=1.9, label="Gerçek OVS Trafiği (Gbps)")
    axes[0].set_ylabel("Gerçek Trafik (Gbps)")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(loc="upper left", fontsize=8.5)
    ax0_r = axes[0].twinx()
    ax0_r.plot(ts, twin_gbps, color="#0369a1", ls=":", lw=1.0, alpha=0.6)
    ax0_r.set_ylabel("27G Eşdeğeri (Gbps)", color="#0369a1", fontsize=9)

    # Panel 2: Active core switches
    axes[1].step(ts, cores, where="post", color="#059669", lw=2.1, label=f"Saf PPO Aktif Core (r={summary['corr_r']:.3f})")
    axes[1].axhline(9, color="#dc2626", ls="--", lw=1.3, label="OSPF (9/9 Her Zaman Açık)")
    axes[1].set_ylim(0.5, 9.6)
    axes[1].set_yticks([1, 2, 3, 4, 6, 7, 8, 9])
    axes[1].set_ylabel("Aktif Core")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(loc="lower right", fontsize=8.5)

    # Panel 3: Analytical power comparison [SIMULATED_ENERGY]
    axes[2].plot(ts, pwr_ospf, color="#dc2626", ls="--", lw=1.4, label=f"OSPF+EEE ({summary['mean_ospf_eee_power_w']:.0f} W) [SIMULATED_ENERGY]")
    axes[2].plot(ts, pwr_ppo, color="#059669", lw=1.9, label=f"PPO Uyku ({summary['mean_ppo_power_w']:.0f} W | %{summary['savings_vs_ospf_eee_pct']:.2f} net)")
    axes[2].fill_between(ts, pwr_ppo, pwr_ospf, where=pwr_ospf >= pwr_ppo, color="#10b981", alpha=0.22)
    axes[2].set_ylabel("Güç (W)")
    axes[2].grid(True, alpha=0.25)
    axes[2].legend(loc="lower right", fontsize=8.5)

    # Panel 4: Real Mininet Ping RTT & Packet Loss
    axes[3].plot(ts, rtts, color="#7c3aed", lw=1.7, marker="o", markersize=3.2, label="Gerçek Ping RTT (ms)")
    axes[3].set_ylabel("Ping RTT (ms)", color="#7c3aed")
    axes[3].set_xlabel("Geçen Gerçek Zaman (saniye)")
    axes[3].grid(True, alpha=0.25)
    ax3_r = axes[3].twinx()
    ax3_r.bar(ts, np.nan_to_num(losses, nan=0.0), width=1.4, color="#ef4444", alpha=0.28, label="Paket Kaybı (%)")
    ax3_r.set_ylabel("Kayıp (%)", color="#dc2626")
    ax3_r.set_ylim(0, max(5.0, float(np.nanmax(losses) if np.any(np.isfinite(losses)) else 5.0) * 1.3))
    lines1, labels1 = axes[3].get_legend_handles_labels()
    lines2, labels2 = ax3_r.get_legend_handles_labels()
    axes[3].legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.5)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    os.makedirs(os.path.dirname(png_path), exist_ok=True)
    plt.savefig(png_path, dpi=160)
    plt.close(fig)


def run_validation(
    profile: str = "diurnal",
    max_gbps: float = 4.0,
    bw_mbps: Optional[float] = None,
    use_tc: bool = False,
    phase_dur_s: int = 8,
    controller_ip: str = "127.0.0.1",
    controller_port: int = 6653,
    telemetry_path: str = "results/mininet_final/live_telemetry.json",
    out_dir: str = "results/mininet_final",
) -> dict:
    scale_factor = SCALE_REF_GBPS / max_gbps
    eff_bw = float(bw_mbps) if bw_mbps is not None else round(1000.0 / scale_factor, 2)

    if profile == "alibaba":
        schedule = build_alibaba_schedule(max_gbps=max_gbps, phase_dur_s=phase_dur_s)
    else:
        schedule = build_diurnal_schedule(max_gbps=max_gbps, phase_dur_s=phase_dur_s)

    info(
        f"[*] Starting Fat-Tree k=6 (45 OVS switches, 54 hosts) | bw={eff_bw:.2f} Mbps "
        f"(scale 1:{scale_factor:.2f}) | max={max_gbps:.2f} Gbps | use_tc={use_tc}\n"
    )
    topo = ScaledFatTreeK6Topo(bw_mbps=eff_bw, use_tc=use_tc)
    link_cls = TCLink if use_tc else Link
    net = Mininet(topo=topo, link=link_cls, switch=OVSSwitch, controller=None)
    net.addController("c0", controller=RemoteController, ip=controller_ip, port=controller_port)
    net.start()

    probe_src = net.get("h_0_2_0")
    probe_dst = net.get("h_3_2_0")
    pairs = [(net.get(s), net.get(d), 5200 + i) for i, (s, d) in enumerate(INTER_POD_PAIRS_K6)]

    trace: List[dict] = []
    phase_summaries: List[dict] = []
    server_procs: List[subprocess.Popen] = []
    client_procs: List[subprocess.Popen] = []

    try:
        info("[*] Waiting for all 45 OVS switches + OpenFlow 1.3 controller...\n")
        ready = _wait_controller(telemetry_path, len(net.switches), timeout_s=50.0)
        if not ready:
            raise RuntimeError("Controller telemetry not found. Start ryu_final_controller.py first.")

        for _, dst_h, port in pairs:
            server_procs.append(
                dst_h.popen(
                    ["iperf", "-s", "-u", "-p", str(port)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            )
        time.sleep(1.0)
        for src_h, dst_h, _ in pairs:
            src_h.cmd(f"ping -c 1 -W 1 {dst_h.IP()} >/dev/null 2>&1")
        init_ping = probe_src.cmd(f"ping -c 2 -i 0.2 -W 1 {probe_dst.IP()}")
        init_loss, init_rtt = _parse_ping(init_ping)
        print(f"[*] Initial OpenFlow connectivity check (h_0_2_0 -> h_3_2_0): loss={init_loss:.1f}%, rtt={init_rtt} ms")

        t0 = time.time()
        hdr = (
            f"\n{'Phase':<15} | {'Target':>8} | {'OVS Real':>8} | {'27G Eq':>6} | "
            f"{'PPO':>3} | {'App':>3} | {'Reason':<9} | {'Loss%':>6} | {'RTT ms':>6} | {'PPO W':>6} | {'OSPF W':>6} | {'Sav%':>5}"
        )
        print(hdr)
        print("-" * len(hdr))

        for phase in schedule:
            label = phase["label"]
            target_mbps = float(phase["target_mbps"])
            dur = int(phase["dur_s"])

            _stop_iperf_clients(client_procs)
            if target_mbps > 0:
                per_flow = target_mbps / len(pairs)
                for src_h, dst_h, port in pairs:
                    client_procs.append(
                        src_h.popen(
                            [
                                "iperf",
                                "-c",
                                dst_h.IP(),
                                "-u",
                                "-p",
                                str(port),
                                "-b",
                                f"{per_flow:.2f}M",
                                "-l",
                                "1400",
                                "-t",
                                str(dur + 2),
                            ],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                        )
                    )

            t_phase = time.time()
            last_loss: Optional[float] = None
            last_rtt: Optional[float] = None
            ping_done = False

            while time.time() - t_phase < dur:
                if not ping_done and (time.time() - t_phase) >= dur * 0.45:
                    ping_raw = probe_src.cmd(f"ping -c 4 -i 0.25 -W 1 {probe_dst.IP()}")
                    last_loss, last_rtt = _parse_ping(ping_raw)
                    ping_done = True

                snap = _read_telemetry(telemetry_path)
                if snap:
                    en = snap.get("simulated_energy", {})
                    rec = {
                        "elapsed_s": round(time.time() - t0, 1),
                        "phase": label,
                        "target_mbps": target_mbps,
                        "measured_ovs_mbps": float(snap.get("real_demand_mbps", 0.0)),
                        "env_scaled_demand_gbps": float(snap.get("env_scaled_demand_gbps", 0.0)),
                        "ppo_raw_cores": int(snap.get("ppo_raw_cores", snap.get("active_core_count", 9))),
                        "active_cores": int(snap.get("active_core_count", 9)),
                        "reason": str(snap.get("reason", "")),
                        "max_link_util": float(snap.get("max_link_util", 0.0)),
                        "power_w": float(en.get("total_power_w", 0.0)),
                        "ospf_eee_power_w": float(en.get("ospf_eee_power_w", 0.0)),
                        "max_power_w": float(en.get("max_power_w", 9540.0)),
                        "wakeup_j": float(en.get("cumulative_wakeup_energy_j", 0.0)),
                        "ping_loss_pct": last_loss,
                        "ping_avg_rtt_ms": last_rtt,
                    }
                    trace.append(rec)
                time.sleep(1.5)

            last = trace[-1] if trace else None
            if last:
                sav = (1.0 - last["power_w"] / max(1.0, last["ospf_eee_power_w"])) * 100.0
                rtt_s = f"{last_rtt:5.2f}" if last_rtt is not None else "  N/A"
                loss_s = f"{last_loss:5.1f}%" if last_loss is not None else "  N/A "
                print(
                    f"{label:<15} | {target_mbps:6.0f} M | {last['measured_ovs_mbps']:6.0f} M | "
                    f"{last['env_scaled_demand_gbps']:5.1f}G | {last['ppo_raw_cores']:3d} | "
                    f"{last['active_cores']:3d} | {last['reason']:<9} | {loss_s} | {rtt_s:>6} | "
                    f"{last['power_w']:5.0f}W | {last['ospf_eee_power_w']:5.0f}W | {sav:4.1f}%"
                )
                phase_summaries.append({**last, "savings_vs_ospf_eee_pct": round(sav, 2)})

        _stop_iperf_clients(client_procs)
        for proc in server_procs:
            try:
                if proc.poll() is None:
                    proc.kill()
            except OSError:
                pass
        subprocess.run(
            ["pkill", "-9", "-f", "iperf -s"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    finally:
        _stop_iperf_clients(client_procs)
        info("\n[*] Stopping Mininet...\n")
        net.stop()

    os.makedirs(out_dir, exist_ok=True)
    dem_arr = np.array([p["measured_ovs_mbps"] for p in trace], dtype=np.float64)
    cor_arr = np.array([p["active_cores"] for p in trace], dtype=np.float64)
    corr_r = float(np.corrcoef(dem_arr, cor_arr)[0, 1]) if len(trace) > 2 and np.std(dem_arr) > 1e-6 and np.std(cor_arr) > 1e-6 else 0.0
    mean_ppo_w = float(np.mean([p["power_w"] for p in trace])) if trace else 0.0
    mean_ospf_w = float(np.mean([p["ospf_eee_power_w"] for p in trace])) if trace else 0.0
    mean_max_w = float(np.mean([p["max_power_w"] for p in trace])) if trace else 9540.0
    losses = [p["ping_loss_pct"] for p in phase_summaries if p["ping_loss_pct"] is not None]
    rtts = [p["ping_avg_rtt_ms"] for p in phase_summaries if p["ping_avg_rtt_ms"] is not None]

    summary = {
        "profile": profile,
        "link_bw_mbps": eff_bw,
        "max_gbps": max_gbps,
        "scale_factor": round(scale_factor, 3),
        "use_tc": use_tc,
        "samples": len(trace),
        "phases": len(phase_summaries),
        "unique_cores": sorted(set(p["active_cores"] for p in trace)),
        "corr_r": round(corr_r, 3),
        "peak_ovs_mbps": round(float(np.max(dem_arr)) if len(dem_arr) else 0.0, 1),
        "mean_ppo_power_w": round(mean_ppo_w, 1),
        "mean_ospf_eee_power_w": round(mean_ospf_w, 1),
        "savings_vs_ospf_eee_pct": round((1.0 - mean_ppo_w / max(1.0, mean_ospf_w)) * 100.0, 2),
        "savings_vs_max_chassis_pct": round((1.0 - mean_ppo_w / max(1.0, mean_max_w)) * 100.0, 2),
        "mean_ping_loss_pct": round(float(np.mean(losses)) if losses else 0.0, 3),
        "mean_ping_rtt_ms": round(float(np.mean(rtts)), 3) if rtts else None,
        "cooldown_holds": sum(1 for p in trace if p["reason"] == "cooldown"),
        "energy_disclaimer": "Watt/kWh/wakeup values are analytical [SIMULATED_ENERGY]; RTT & loss are real Mininet measurements.",
    }

    json_path = os.path.join(out_dir, "mininet_final_results.json")
    csv_path = os.path.join(out_dir, "mininet_final_trace.csv")
    png_path = os.path.join(out_dir, "mininet_final_verification.png")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "phases": phase_summaries, "trace": trace}, f, indent=2, ensure_ascii=False)
    save_csv(trace, csv_path)
    if trace:
        save_plot(trace, summary, png_path)

    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[+] Grafik: {png_path}")
    print(f"[+] JSON  : {json_path}")
    print(f"[+] CSV   : {csv_path}")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="1:6.75 Scaled Fat-Tree k=6 Mininet Validation for GreenNet-RL Final")
    p.add_argument("--profile", default="diurnal", choices=["diurnal", "alibaba"])
    p.add_argument("--max-gbps", type=float, default=4.0, help="Max real traffic in VM (default 4.0 Gbps -> 1:6.75)")
    p.add_argument("--bw", type=float, default=None, help="Override link BW in Mbps (default: 1000/(27/max_gbps))")
    p.add_argument("--use-tc", action="store_true", help="Enable TCLink bandwidth shaping (slower CPU)")
    p.add_argument("--phase-dur", type=int, default=8, help="Duration per phase in seconds")
    p.add_argument("--controller", default="127.0.0.1")
    p.add_argument("--port", type=int, default=6653)
    p.add_argument("--telemetry", default="results/mininet_final/live_telemetry.json")
    p.add_argument("--out-dir", default="results/mininet_final")
    args = p.parse_args()

    setLogLevel("warning")
    run_validation(
        profile=args.profile,
        max_gbps=args.max_gbps,
        bw_mbps=args.bw,
        use_tc=args.use_tc,
        phase_dur_s=args.phase_dur,
        controller_ip=args.controller,
        controller_port=args.port,
        telemetry_path=args.telemetry,
        out_dir=args.out_dir,
    )

