#!/usr/bin/env python3
"""
Deterministic Fat-Tree (k=4 or k=6) Data Center Topology for Mininet.
Compatible with Open vSwitch (OpenFlow 1.3) and GreenNet-RL SDN Controller (os-ken / Ryu).

Every switch DPID, switch port number, host MAC, and host IP is derived directly from
`src.network.topology.FatTreeTopology` and `src.sdn.policy_bridge` so Mininet matches
`PolicyBridge` 1-to-1 without topology discovery drift.

Usage:
    # Fat-Tree k=6 (45 switches, 54 hosts, 162 links)
    sudo .venv/bin/python mininet_scripts/fattree_topo.py --k 6 --bw 10

    # Fat-Tree k=4 (20 switches, 16 hosts, 48 links)
    sudo .venv/bin/python mininet_scripts/fattree_topo.py --k 4 --bw 10

    # Or via mn CLI:
    sudo mn --custom mininet_scripts/fattree_topo.py --topo fattree6 \
        --controller=remote,ip=127.0.0.1,port=6653 --switch ovsk,protocols=OpenFlow13 --link tc
"""

import argparse
import os
import sys

# Ensure project root is importable regardless of working directory
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from mininet.cli import CLI
from mininet.link import Link, TCLink
from mininet.log import info, setLogLevel
from mininet.net import Mininet
from mininet.node import OVSSwitch, RemoteController
from mininet.topo import Topo

from src.network.topology import FatTreeTopology
from src.sdn.policy_bridge import build_dpid_map, build_port_map, host_ip, host_mac


class FatTreeTopo(Topo):
    """
    Deterministic Fat-Tree (k=4 or k=6) topology aligned with PolicyBridge:
      - k=4: 4 Core, 8 Agg, 8 Edge (20 switches), 16 hosts, 48 links
      - k=6: 9 Core, 18 Agg, 18 Edge (45 switches), 54 hosts, 162 links
    """

    def build(self, k=4, bw=1000.0, delay="1ms", use_tc=True):
        self.k = int(k)
        self.bw = float(bw)
        self.delay = str(delay)
        self.use_tc = bool(use_tc)

        logical_topo = FatTreeTopology(k=self.k)
        dpid_map = build_dpid_map(logical_topo)
        port_map = build_port_map(logical_topo)
        mac_map = host_mac(logical_topo)
        ip_map = host_ip(logical_topo)

        # 1. Create all switches with deterministic 16-hex OpenFlow 1.3 DPIDs
        for sw in logical_topo.switches:
            self.addSwitch(
                sw,
                dpid=f"{dpid_map[sw]:016x}",
                protocols="OpenFlow13",
                failMode="secure",
            )

        # 2. Create all hosts in a single /16 L2 domain with deterministic MAC & IP
        for h in logical_topo.hosts:
            self.addHost(
                h,
                mac=mac_map[h],
                ip=f"{ip_map[h]}/16",
            )

        # 3. Create links with exact switch-side OpenFlow port numbers matching build_port_map()
        link_opts = {"bw": self.bw, "delay": self.delay, "loss": 0} if self.use_tc else {}
        for u, v in logical_topo.get_links():
            p1 = port_map[u][v] if u in dpid_map else None
            p2 = port_map[v][u] if v in dpid_map else None
            self.addLink(
                u,
                v,
                port1=p1,
                port2=p2,
                **link_opts,
            )


topos = {
    "fattree": (lambda: FatTreeTopo(k=4)),
    "fattree4": (lambda: FatTreeTopo(k=4)),
    "fattree6": (lambda: FatTreeTopo(k=6)),
}


def run_experiment(k=6, bw=1000.0, delay="1ms", use_tc=False, controller_ip="127.0.0.1", controller_port=6653):
    info(f"[*] Building Fat-Tree k={k} topology (bw={bw} Mbps, use_tc={use_tc})...\n")
    topo = FatTreeTopo(k=k, bw=bw, delay=delay, use_tc=use_tc)
    link_cls = TCLink if use_tc else Link
    net = Mininet(topo=topo, link=link_cls, switch=OVSSwitch, controller=None)
    net.addController("c0", controller=RemoteController, ip=controller_ip, port=controller_port)
    net.start()
    info(
        f"[*] Fat-Tree k={k} started ({len(net.switches)} switches, {len(net.hosts)} hosts). "
        f"Controller: {controller_ip}:{controller_port}\n"
    )
    info("[*] Entering Mininet CLI (try: pingall, h_0_0_0 ping -c 3 h_3_0_0, iperf ...)\n")
    try:
        CLI(net)
    finally:
        net.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run deterministic Fat-Tree topology in Mininet")
    parser.add_argument("--k", type=int, default=6, choices=[4, 6], help="Fat-Tree arity k (4 or 6)")
    parser.add_argument("--bw", type=float, default=1000.0, help="Link bandwidth in Mbps (1000 = 1:1 Digital Twin)")
    parser.add_argument("--delay", default="1ms", help="Per-link propagation delay when --use-tc is set")
    parser.add_argument("--use-tc", action="store_true", help="Enable TCLink software shaping (slower in VMs)")
    parser.add_argument("--controller", default="127.0.0.1", help="SDN controller IP")
    parser.add_argument("--port", type=int, default=6653, help="SDN controller OpenFlow port")
    args = parser.parse_args()

    setLogLevel("info")
    run_experiment(
        k=args.k,
        bw=args.bw,
        delay=args.delay,
        use_tc=args.use_tc,
        controller_ip=args.controller,
        controller_port=args.port,
    )
