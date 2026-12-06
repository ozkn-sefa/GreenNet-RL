#!/usr/bin/env python3
"""
Green SDN Controller Application for os-ken / Ryu (OpenFlow 1.3).
Integrates energy-aware traffic routing and dynamic core switch sleep scheduling
via PolicyBridge (real OpenFlow port telemetry -> observation -> trained PPO inference
-> make-before-break OpenFlow 1.3 flow/port execution).

NOTE ON HARDWARE ENERGY (ACADEMIC VALIDITY):
Real Open vSwitch / Mininet virtual switches do not support physical chassis deep sleep
or IEEE 802.3az EEE PHY-level power state transitions in software.
In this controller:
  - Port statistics polling, ARP proxy, flow installation/deletion (OFPFlowMod),
    port down/up masking (OFPPortMod), and link-failure detection (OFPPortStatus)
    are REAL OpenFlow 1.3 operations on Open vSwitch.
  - Switch deep sleep (8W Low-Power Standby), fast wake-up (2.5s / 350 J), EEE LPI,
    and power consumption (Watts / % savings) are calculated via the analytical
    SIMULATION model (`src.network.power_model`).
Every energy metric is explicitly logged and tagged as [SIMULATED_ENERGY].

Run (Ubuntu 24.04 / Python 3.12 with os-ken):
    GREENNET_TOPOLOGY=fattree_k6 GREENNET_LINK_BW_MBPS=10 \
        PYTHONPATH=. .venv/bin/os-ken-manager mininet_scripts/ryu_green_controller.py

Run (Legacy Ryu):
    PYTHONPATH=. ryu-manager mininet_scripts/ryu_green_controller.py
"""

import json
import os
import sys
import tempfile
import time

# Ensure project root is in path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    from os_ken import cfg as osken_cfg
    from os_ken.base import app_manager
    from os_ken.controller import ofp_event
    from os_ken.controller.handler import (
        CONFIG_DISPATCHER,
        DEAD_DISPATCHER,
        MAIN_DISPATCHER,
        set_ev_cls,
    )
    from os_ken.lib import hub
    from os_ken.lib.packet import arp, ether_types, ethernet, packet
    from os_ken.ofproto import ofproto_v1_3

    SDN_BACKEND = "os-ken"
except ImportError:
    osken_cfg = None
    from ryu.base import app_manager
    from ryu.controller import ofp_event
    from ryu.controller.handler import (
        CONFIG_DISPATCHER,
        DEAD_DISPATCHER,
        MAIN_DISPATCHER,
        set_ev_cls,
    )
    from ryu.lib import hub
    from ryu.lib.packet import arp, ether_types, ethernet, packet
    from ryu.ofproto import ofproto_v1_3

    SDN_BACKEND = "ryu"

BaseSDNApp = getattr(app_manager, "OSKenApp", None) or getattr(app_manager, "RyuApp")

from src.agents.rl_agent import GreenRLAgent
from src.agents.safety import TelemetrySafetyFilter
from src.env.green_network_env import GreenNetworkEnv
from src.sdn.policy_bridge import (
    PolicyBridge,
    TelemetryCollector,
    build_dpid_map,
    build_port_map,
    host_ip,
    host_mac,
)


class _PassthroughSafetyFilter:
    """No-op safety filter used when GREENNET_USE_SAFETY_FILTER=0 to observe raw PPO output."""

    def filter(self, observation, action):
        return int(action), False


class GreenSDNRyuApp(BaseSDNApp):
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]

    def __init__(self, *args, **kwargs):
        super(GreenSDNRyuApp, self).__init__(*args, **kwargs)
        self.datapaths = {}
        self.port_hw_addr = {}  # (dpid, port_no) -> hw_addr str for OpenFlow 1.3 OFPPortMod
        self._managed_down_ports = set()  # Ports intentionally put down by controller (before commit)
        self._initial_plan_applied = False
        self._prev_switch_states = None
        self._prev_link_states = None
        self._cumulative_wakeup_j = 0.0
        self._decision_count = 0

        # Runtime configuration via env vars (os-ken-manager owns sys.argv)
        self.topology_type = os.environ.get("GREENNET_TOPOLOGY", "fattree_k6").strip().lower()
        k = 6 if "k6" in self.topology_type else 4
        self.link_bw_mbps = float(os.environ.get("GREENNET_LINK_BW_MBPS", "1000.0"))
        self.poll_interval_s = float(os.environ.get("GREENNET_POLL_INTERVAL_S", "2.0"))
        self.min_dwell_s = float(os.environ.get("GREENNET_MIN_DWELL_S", "6.0"))
        self.use_safety_filter = os.environ.get("GREENNET_USE_SAFETY_FILTER", "1").strip() not in {
            "0",
            "false",
            "False",
            "no",
        }
        self.telemetry_file = os.environ.get(
            "GREENNET_TELEMETRY_FILE",
            os.path.join(PROJECT_ROOT, "results", "live_sdn_telemetry.json"),
        )
        self.cmd_file = os.environ.get(
            "GREENNET_CMD_FILE",
            os.path.join(PROJECT_ROOT, "results", "live_mininet_cmd.json"),
        )
        self._all_sw_on = None
        self._all_links_on = None

        self.env = GreenNetworkEnv(
            k=k,
            topology_type=self.topology_type,
            max_steps_per_episode=1000,
        )

        # Resolve trained PPO model checkpoint
        default_model = os.path.join(PROJECT_ROOT, "models", f"ppo_green_agent_{self.topology_type}.zip")
        if not os.path.exists(default_model):
            default_model = os.path.join(PROJECT_ROOT, "models", "ppo_green_agent.zip")
        model_path = os.environ.get("GREENNET_MODEL", default_model)
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Trained PPO model not found: {model_path}")

        self.agent = GreenRLAgent(
            env=self.env,
            algo="PPO",
            model_path=model_path,
            use_shield=False,  # Pure neural network PPO inference
            device="cpu",
        )

        self.dpid_map = build_dpid_map(self.env.topology)
        self.name_of = {d: n for n, d in self.dpid_map.items()}
        self.port_map = build_port_map(self.env.topology)
        self.mac_map = host_mac(self.env.topology)
        self.ip_map = host_ip(self.env.topology)
        self.ip_to_mac = {self.ip_map[h]: self.mac_map[h] for h in self.env.topology.hosts}

        self.collector = TelemetryCollector(
            self.env.topology,
            link_capacity_mbps=self.link_bw_mbps,
            env_capacity_mbps=float(self.env.link_capacity_mbps),
            stale_after_s=max(15.0, self.poll_interval_s * 5.0),
        )
        if self.use_safety_filter:
            self.safety = TelemetrySafetyFilter(self.env, safe_util_limit=0.85, headroom=1.25)
        else:
            self.safety = _PassthroughSafetyFilter()

        self.bridge = PolicyBridge(
            self.env,
            self.agent,
            self.collector,
            min_dwell_s=self.min_dwell_s,
            safety=self.safety,
        )

        self.monitor_thread = hub.spawn(self._telemetry_loop)
        self.logger.info(
            f"[*] Green SDN Controller ({SDN_BACKEND}) ready | topo={self.topology_type} "
            f"({len(self.env.topology.switches)} switches, {len(self.env.topology.hosts)} hosts) | "
            f"model={os.path.basename(model_path)} | policy={self.agent.active_policy_type} | "
            f"bw={self.link_bw_mbps} Mbps | safety_filter={self.use_safety_filter}"
        )
        self.logger.info(
            "[!] [SIMULATED_ENERGY] Switch sleep (8W standby) & wake-up (350J) are analytical models."
        )

    # ------------------------------------------------------------------ OpenFlow Connection Lifecycle
    @set_ev_cls(ofp_event.EventOFPStateChange, [MAIN_DISPATCHER, DEAD_DISPATCHER])
    def state_change_handler(self, ev):
        datapath = ev.datapath
        if ev.state == MAIN_DISPATCHER:
            if datapath.id not in self.datapaths:
                self.datapaths[datapath.id] = datapath
                sw_name = self.name_of.get(datapath.id, f"unknown-{datapath.id}")
                self.logger.info(
                    f"[+] Switch connected: {sw_name} (DPID {datapath.id}) "
                    f"[{len(self.datapaths)}/{len(self.env.topology.switches)}]"
                )
        elif ev.state == DEAD_DISPATCHER:
            if datapath.id in self.datapaths:
                sw_name = self.name_of.get(datapath.id, f"unknown-{datapath.id}")
                del self.datapaths[datapath.id]
                self.logger.info(f"[-] Switch disconnected: {sw_name} (DPID {datapath.id})")
                if len(self.datapaths) == 0:
                    # Clean full session reset so a new Mininet run starts with fresh tables/counters
                    self._initial_plan_applied = False
                    self._managed_down_ports.clear()
                    self.port_hw_addr.clear()
                    self.bridge.applied_tables.clear()
                    self.bridge.down_ports.clear()
                    self.bridge.current_action = int(self.env.full_action)
                    self.bridge.last_change_t = None
                    self.collector._prev.clear()
                    self.collector._rate.clear()
                    self.collector._rx_rate.clear()
                    self.collector.port_up.clear()
                    self.collector.last_update = None
                    self._prev_switch_states = None
                    self._prev_link_states = None
                    self._cumulative_wakeup_j = 0.0
                    self._decision_count = 0
                    self.logger.info("[*] All switches disconnected; controller state reset for next session.")

    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
    def switch_features_handler(self, ev):
        datapath = ev.msg.datapath
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        self.datapaths[datapath.id] = datapath

        # Table-miss rule: send unmatched packets (e.g., ARP requests) to controller
        match = parser.OFPMatch()
        actions = [parser.OFPActionOutput(ofproto.OFPP_CONTROLLER, ofproto.OFPCML_NO_BUFFER)]
        self.add_flow(datapath, 0, match, actions, idle_timeout=0)

        # Request port descriptions so we have exact hw_addr for OpenFlow 1.3 OFPPortMod
        req = parser.OFPPortDescStatsRequest(datapath, 0)
        datapath.send_msg(req)

    @set_ev_cls(ofp_event.EventOFPPortDescStatsReply, MAIN_DISPATCHER)
    def port_desc_stats_reply_handler(self, ev):
        dpid = ev.msg.datapath.id
        for port in ev.msg.body:
            if port.port_no <= ofproto_v1_3.OFPP_MAX:
                self.port_hw_addr[(dpid, port.port_no)] = port.hw_addr

    @set_ev_cls(ofp_event.EventOFPPortStatus, MAIN_DISPATCHER)
    def port_status_handler(self, ev):
        """Detect unexpected external link down/up events (ignoring controller-slept ports)."""
        msg = ev.msg
        dpid = msg.datapath.id
        ofproto = msg.datapath.ofproto
        desc = msg.desc
        port_no = desc.port_no
        if port_no > ofproto_v1_3.OFPP_MAX:
            return
        self.port_hw_addr[(dpid, port_no)] = desc.hw_addr

        # Ignore ports that PolicyBridge intentionally put into sleep state
        if (dpid, port_no) in self._managed_down_ports or (dpid, port_no) in self.bridge.down_ports:
            return

        link_down = bool(desc.state & ofproto.OFPPS_LINK_DOWN) or bool(desc.config & ofproto.OFPPC_PORT_DOWN)
        prev_up = self.collector.port_up.get((dpid, port_no), True)
        if link_down and prev_up:
            self.collector.set_port_state(dpid, port_no, up=False)
            sw_name = self.name_of.get(dpid, str(dpid))
            self.logger.warning(f"[FAILOVER] External link DOWN detected: {sw_name} port {port_no}")
        elif not link_down and not prev_up:
            self.collector.set_port_state(dpid, port_no, up=True)
            sw_name = self.name_of.get(dpid, str(dpid))
            self.logger.info(f"[RECOVERY] External link UP detected: {sw_name} port {port_no}")

    # ------------------------------------------------------------------ ARP Proxy (Zero Broadcast Loops)
    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def packet_in_handler(self, ev):
        msg = ev.msg
        datapath = msg.datapath
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        in_port = msg.match["in_port"]

        pkt = packet.Packet(msg.data)
        eth = pkt.get_protocol(ethernet.ethernet)
        if eth is None or eth.ethertype != ether_types.ETH_TYPE_ARP:
            return

        arp_pkt = pkt.get_protocol(arp.arp)
        if arp_pkt is None or arp_pkt.opcode != arp.ARP_REQUEST:
            return

        target_mac = self.ip_to_mac.get(arp_pkt.dst_ip)
        if target_mac is None:
            return

        # Synthesize ARP Reply directly back to requesting port
        reply = packet.Packet()
        reply.add_protocol(
            ethernet.ethernet(
                ethertype=ether_types.ETH_TYPE_ARP,
                dst=eth.src,
                src=target_mac,
            )
        )
        reply.add_protocol(
            arp.arp(
                opcode=arp.ARP_REPLY,
                src_mac=target_mac,
                src_ip=arp_pkt.dst_ip,
                dst_mac=arp_pkt.src_mac,
                dst_ip=arp_pkt.src_ip,
            )
        )
        reply.serialize()

        actions = [parser.OFPActionOutput(in_port)]
        out = parser.OFPPacketOut(
            datapath=datapath,
            buffer_id=ofproto.OFP_NO_BUFFER,
            in_port=ofproto.OFPP_CONTROLLER,
            actions=actions,
            data=reply.data,
        )
        datapath.send_msg(out)

    # ------------------------------------------------------------------ OpenFlow 1.3 Actuation
    def add_flow(self, datapath, priority, match, actions, idle_timeout=0):
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        inst = [parser.OFPInstructionActions(ofproto.OFPIT_APPLY_ACTIONS, actions)]
        mod = parser.OFPFlowMod(
            datapath=datapath,
            priority=priority,
            match=match,
            instructions=inst,
            idle_timeout=idle_timeout,
        )
        datapath.send_msg(mod)

    def delete_flow(self, datapath, match):
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        mod = parser.OFPFlowMod(
            datapath=datapath,
            command=ofproto.OFPFC_DELETE,
            out_port=ofproto.OFPP_ANY,
            out_group=ofproto.OFPG_ANY,
            match=match,
        )
        datapath.send_msg(mod)

    def set_port_state(self, datapath, port_no, port_down=True):
        """Send OpenFlow 1.3 OFPPortMod with port's real hw_addr."""
        hw_addr = self.port_hw_addr.get((datapath.id, port_no))
        if hw_addr is None:
            self.logger.warning(f"[!] Missing hw_addr for DPID {datapath.id} port {port_no}; skipping OFPPortMod")
            return
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        config = ofproto.OFPPC_PORT_DOWN if port_down else 0
        mask = ofproto.OFPPC_PORT_DOWN
        req = parser.OFPPortMod(
            datapath=datapath,
            port_no=port_no,
            hw_addr=hw_addr,
            config=config,
            mask=mask,
            advertise=0,
        )
        datapath.send_msg(req)

    def _apply_plan(self, plan, now):
        """Safe Make-Before-Break plan execution on live OVS datapaths."""
        # 1. Bring required ports UP first
        for dpid, port_no in plan.ports_up:
            self._managed_down_ports.discard((dpid, port_no))
            if dpid in self.datapaths:
                self.set_port_state(self.datapaths[dpid], port_no, port_down=False)

        # 2. Add / Update Flow rules (reroute traffic before turning anything down)
        for dpid, eth_dst, out_port in plan.flow_add:
            if dpid in self.datapaths:
                dp = self.datapaths[dpid]
                parser = dp.ofproto_parser
                match = parser.OFPMatch(eth_dst=eth_dst)
                actions = [parser.OFPActionOutput(out_port)]
                self.add_flow(dp, priority=100, match=match, actions=actions)

        # 3. Remove deprecated Flow rules
        for dpid, eth_dst in plan.flow_del:
            if dpid in self.datapaths:
                dp = self.datapaths[dpid]
                parser = dp.ofproto_parser
                match = parser.OFPMatch(eth_dst=eth_dst)
                self.delete_flow(dp, match)

        # 4. Turn ports DOWN on sleeping core switches (do NOT mark as failed in collector!)
        for dpid, port_no in plan.ports_down:
            self._managed_down_ports.add((dpid, port_no))
            if dpid in self.datapaths:
                self.set_port_state(self.datapaths[dpid], port_no, port_down=True)

        self.bridge.commit(plan, now=now)

    # ------------------------------------------------------------------ Telemetry & PPO Control Loop
    def _telemetry_loop(self):
        """Periodic loop: poll OpenFlow port stats -> PPO inference -> safe plan execution."""
        expected_switches = len(self.env.topology.switches)
        while True:
            hub.sleep(self.poll_interval_s)
            now = time.time()

            for dp in list(self.datapaths.values()):
                self._request_stats(dp)

            if len(self.datapaths) < expected_switches:
                continue

            # Bootstrap full-capacity unicast forwarding immediately once all switches join
            if not self._initial_plan_applied:
                init_plan = self.bridge.make_plan(self.env.full_action)
                if self.bridge.verify_plan(init_plan):
                    self._apply_plan(init_plan, now=now)
                    self._initial_plan_applied = True
                    self.logger.info(
                        f"[+] Initial full-capacity OpenFlow tables installed "
                        f"({len(init_plan.flow_add)} rules across {expected_switches} switches)."
                    )
                continue

            # Optional live mode override from Web UI command file (RL vs OSPF)
            web_mode = self._read_web_mode()
            if web_mode == "OSPF":
                from src.sdn.policy_bridge import Decision
                decision = Decision(
                    action=int(self.env.full_action),
                    requested=int(self.env.full_action),
                    overridden=False,
                    reason="ospf-mode",
                )
            else:
                decision = self.bridge.decide(now=now)
            plan = self.bridge.make_plan(decision.action)

            if not self.bridge.verify_plan(plan):
                self.logger.warning(f"[!] Plan rejected by safety verifier for action {plan.action}")
                continue

            self._apply_plan(plan, now=now)
            self._decision_count += 1

            # Analytical [SIMULATED_ENERGY] calculation via NetworkPowerModel
            active_set = set(plan.active_cores)
            sleeping_cores = sorted(set(self.env.topology.core_switches) - active_set)
            switch_states = {
                sw: (sw in active_set if sw in self.env.topology.core_switches else True)
                for sw in self.env.topology.switches
            }
            failed = self.collector.failed_links()
            link_rates = self.collector.link_rates_mbps()
            link_states = {}
            link_utils = {}
            for link in self.env.links:
                u, v = link
                is_up = (
                    link not in failed
                    and switch_states.get(u, True)
                    and switch_states.get(v, True)
                )
                link_states[link] = is_up
                link_utils[link] = min(1.0, link_rates.get(link, 0.0) / max(1e-6, self.link_bw_mbps)) if is_up else 0.0

            power_info = self.env.power_model.calculate_total_power(
                switch_states=switch_states,
                link_states=link_states,
                switch_port_counts=self.env.switch_ports,
                link_utilizations=link_utils,
            )
            if self._all_sw_on is None:
                self._all_sw_on = {sw: True for sw in self.env.topology.switches}
                self._all_links_on = {l: True for l in self.env.links}
            ospf_power_info = self.env.power_model.calculate_total_power(
                switch_states=self._all_sw_on,
                link_states=self._all_links_on,
                switch_port_counts=self.env.switch_ports,
                link_utilizations=link_utils,
            )
            trans_info = self.env.power_model.transition_energy_j(
                self._prev_switch_states,
                switch_states,
                self._prev_link_states,
                link_states,
            )
            self._cumulative_wakeup_j += float(trans_info.get("transition_energy_j", 0.0))
            self._prev_switch_states = dict(switch_states)
            self._prev_link_states = dict(link_states)

            real_demand = self.collector.demand_mbps()
            env_demand = real_demand * (float(self.env.link_capacity_mbps) / self.link_bw_mbps)
            max_util = max(link_utils.values()) if link_utils else 0.0

            self.logger.info(
                f"[CONTROL #{self._decision_count}] "
                f"PPO_raw={decision.requested} -> Applied={plan.action} ({decision.reason}) | "
                f"Cores={len(plan.active_cores)}/{len(self.env.topology.core_switches)} "
                f"({plan.active_cores}) | "
                f"Demand={real_demand:.2f} Mbps (env={env_demand:.0f} Mbps) | "
                f"MaxUtil={max_util*100:.1f}% | "
                f"OF_ops=+{len(plan.flow_add)}f/-{len(plan.flow_del)}f/"
                f"up:{len(plan.ports_up)}/dn:{len(plan.ports_down)} | "
                f"[SIMULATED_ENERGY] {power_info['total_power_w']:.1f}W / "
                f"{ospf_power_info['total_power_w']:.1f}W OSPF"
            )

            self._write_live_telemetry(
                now=now,
                decision=decision,
                plan=plan,
                sleeping_cores=sleeping_cores,
                real_demand_mbps=real_demand,
                env_demand_mbps=env_demand,
                max_util=max_util,
                power_info=power_info,
                ospf_power_w=ospf_power_info["total_power_w"],
                trans_info=trans_info,
                link_utils=link_utils,
                link_rates=link_rates,
                control_mode=web_mode,
            )

    def _read_web_mode(self):
        if not self.cmd_file or not os.path.exists(self.cmd_file):
            return "RL"
        try:
            with open(self.cmd_file, "r", encoding="utf-8") as f:
                cmd = json.load(f)
            mode = str(cmd.get("mode", "RL")).upper()
            return mode if mode in {"RL", "OSPF"} else "RL"
        except (OSError, json.JSONDecodeError, ValueError):
            return "RL"

    def _write_live_telemetry(
        self,
        *,
        now,
        decision,
        plan,
        sleeping_cores,
        real_demand_mbps,
        env_demand_mbps,
        max_util,
        power_info,
        ospf_power_w,
        trans_info,
        link_utils,
        link_rates,
        control_mode="RL",
    ):
        if not self.telemetry_file:
            return
        net_savings_w = max(0.0, float(ospf_power_w) - float(power_info["total_power_w"]))
        net_savings_pct = (net_savings_w / float(ospf_power_w) * 100.0) if ospf_power_w > 0 else 0.0
        payload = {
            "timestamp": now,
            "step": self._decision_count,
            "sdn_backend": SDN_BACKEND,
            "control_mode": control_mode,
            "topology": self.topology_type,
            "policy_type": "PPO" if control_mode == "RL" else "OSPF",
            "switches_connected": len(self.datapaths),
            "switches_expected": len(self.env.topology.switches),
            "ppo_raw_action": int(decision.requested),
            "applied_action": int(plan.action),
            "overridden": bool(decision.overridden),
            "reason": str(decision.reason),
            "active_cores": list(plan.active_cores),
            "sleeping_cores": list(sleeping_cores),
            "active_core_count": len(plan.active_cores),
            "total_core_count": len(self.env.topology.core_switches),
            "real_demand_mbps": round(real_demand_mbps, 3),
            "env_scaled_demand_mbps": round(env_demand_mbps, 1),
            "link_bw_mbps": self.link_bw_mbps,
            "max_link_util": round(max_util, 4),
            "openflow_ops": {
                "flow_add": len(plan.flow_add),
                "flow_del": len(plan.flow_del),
                "ports_up": len(plan.ports_up),
                "ports_down": len(plan.ports_down),
            },
            "simulated_energy": {
                "tag": "SIMULATED_ENERGY",
                "total_power_w": power_info["total_power_w"],
                "ospf_power_w": round(float(ospf_power_w), 2),
                "max_power_w": power_info["max_power_w"],
                "net_sleep_savings_w": round(net_savings_w, 2),
                "net_sleep_savings_percent": round(net_savings_pct, 2),
                "energy_savings_percent": power_info["energy_savings_percent"],
                "step_transition_energy_j": round(float(trans_info.get("transition_energy_j", 0.0)), 2),
                "cumulative_wakeup_energy_j": round(self._cumulative_wakeup_j, 2),
            },
            "link_utilizations": {f"{u}->{v}": round(val, 4) for (u, v), val in link_utils.items()},
            "link_loads": {f"{u}->{v}": round(float(link_rates.get((u, v), 0.0)), 2) for (u, v) in link_utils},
            "top_links": sorted(
                (
                    {"u": u, "v": v, "util": round(u_val, 4)}
                    for (u, v), u_val in link_utils.items()
                    if u_val > 0.005
                ),
                key=lambda x: x["util"],
                reverse=True,
            )[:12],
        }
        try:
            os.makedirs(os.path.dirname(self.telemetry_file), exist_ok=True)
            fd, tmp_path = tempfile.mkstemp(dir=os.path.dirname(self.telemetry_file), suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            os.replace(tmp_path, self.telemetry_file)
        except OSError as exc:
            self.logger.warning(f"[!] Could not write telemetry snapshot: {exc}")

    def _request_stats(self, datapath):
        parser = datapath.ofproto_parser
        req = parser.OFPPortStatsRequest(datapath, 0, ofproto_v1_3.OFPP_ANY)
        datapath.send_msg(req)

    @set_ev_cls(ofp_event.EventOFPPortStatsReply, MAIN_DISPATCHER)
    def port_stats_reply_handler(self, ev):
        body = ev.msg.body
        dpid = ev.msg.datapath.id
        stats_dict = {}
        UINT64_MAX = (1 << 64) - 1
        for stat in body:
            if stat.port_no <= ofproto_v1_3.OFPP_MAX:
                # OpenFlow 1.3 reports UINT64_MAX when a counter is unavailable/tearing down
                if stat.rx_bytes == UINT64_MAX or stat.tx_bytes == UINT64_MAX:
                    continue
                stats_dict[stat.port_no] = (stat.rx_bytes, stat.tx_bytes)
        if stats_dict:
            self.collector.ingest_port_stats(dpid, stats_dict, time.time())


def main():
    import argparse
    import logging

    parser = argparse.ArgumentParser(description="GreenNet-RL OpenFlow 1.3 SDN Controller (os-ken / Ryu)")
    parser.add_argument("--topo", default=os.environ.get("GREENNET_TOPOLOGY", "fattree_k6"),
                        choices=["fattree_k4", "fattree_k6"], help="Topology type")
    parser.add_argument("--model", default=os.environ.get("GREENNET_MODEL", ""),
                        help="Path to trained PPO checkpoint (.zip)")
    parser.add_argument("--bw", type=float, default=float(os.environ.get("GREENNET_LINK_BW_MBPS", "1000.0")),
                        help="Mininet link bandwidth in Mbps (1000.0 = 1:1 parity with Digital Twin)")
    parser.add_argument("--poll", type=float, default=float(os.environ.get("GREENNET_POLL_INTERVAL_S", "2.0")),
                        help="OpenFlow port stats poll interval (s)")
    parser.add_argument("--dwell", type=float, default=float(os.environ.get("GREENNET_MIN_DWELL_S", "6.0")),
                        help="Minimum dwell time before scaling down (s)")
    parser.add_argument("--port", type=int, default=6653, help="OpenFlow 1.3 TCP listen port")
    parser.add_argument("--no-safety", action="store_true",
                        help="Disable TelemetrySafetyFilter to observe 100%% unfiltered raw PPO actions")
    parser.add_argument("--telemetry-file",
                        default=os.environ.get(
                            "GREENNET_TELEMETRY_FILE",
                            os.path.join(PROJECT_ROOT, "results", "live_sdn_telemetry.json"),
                        ),
                        help="Output JSON file for live telemetry")
    args = parser.parse_args()

    os.environ["GREENNET_TOPOLOGY"] = args.topo
    if args.model:
        os.environ["GREENNET_MODEL"] = args.model
    os.environ["GREENNET_LINK_BW_MBPS"] = str(args.bw)
    os.environ["GREENNET_POLL_INTERVAL_S"] = str(args.poll)
    os.environ["GREENNET_MIN_DWELL_S"] = str(args.dwell)
    os.environ["GREENNET_USE_SAFETY_FILTER"] = "0" if args.no_safety else "1"
    os.environ["GREENNET_TELEMETRY_FILE"] = args.telemetry_file

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    if osken_cfg is not None:
        osken_cfg.CONF.set_override("ofp_tcp_listen_port", args.port)

    app_manager.AppManager.run_apps(["mininet_scripts.ryu_green_controller"])


if __name__ == "__main__":
    main()
