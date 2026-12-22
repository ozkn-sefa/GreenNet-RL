#!/usr/bin/env python3
"""
GreenNet-RL Final — OpenFlow 1.3 Controller (os-ken / Ryu) for Pure PPO.

Runs the trained PPO model from `GreenNet-RL-Final/models/` with:
  - ZERO lookup table
  - ZERO forced safety filter / shield
  - Optional light downscale cooldown (GREENNET_COOLDOWN_S, default 0.0 = pure PPO)
  - Exact 1:6.75 bandwidth scaling support (e.g. 148.15 Mbps link == 1000 Mbps twin -> 4 Gbps == 27 Gbps)

NOTE (Academic Validity):
  - Port statistics, ARP proxy, OpenFlow 1.3 flow-mods, and port down/up (OFPPortMod) are REAL on OVS.
  - Switch deep sleep (8W), active chassis (140W), EEE/LPI, and wakeup energy (350J) are analytical
    [SIMULATED_ENERGY] values computed by `src.network.power_model`.

Environment variables:
  GREENNET_MODEL          : path to .zip model (default: models/cont27g_lowlat/ppo_cont27g_lowlat.zip)
  GREENNET_MODE           : "RL" or "OSPF" (default: RL)
  GREENNET_LINK_BW_MBPS   : physical/Mininet link bandwidth in Mbps (default: 148.15)
  GREENNET_POLL_INTERVAL_S: OpenFlow port stats poll period in seconds (default: 2.0)
  GREENNET_COOLDOWN_S     : optional downscale-only hysteresis in seconds (default: 0.0 = pure PPO)
  GREENNET_TELEMETRY_FILE : output JSON path (default: results/mininet_final/live_telemetry.json)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
import time
from typing import Dict, List, Optional, Set, Tuple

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

import numpy as np
from stable_baselines3 import PPO

from src.env.green_network_env import GreenNetworkEnv
from src.network.power_model import NetworkPowerModel, SwitchPowerProfile
from src.sdn.policy_bridge import (
    Plan,
    TelemetryCollector,
    build_dpid_map,
    build_port_map,
    compute_forwarding,
    host_ip,
    host_mac,
)


class _PurePPOAdapter:
    """Thin adapter around SB3 PPO checkpoint (zero lookup table, zero shield)."""

    def __init__(self, model_path: str, mode: str, full_action: int):
        self.mode = mode.upper().strip()
        self.full_action = int(full_action)
        self.model = None
        if self.mode != "OSPF":
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"PPO model not found: {model_path}")
            self.model = PPO.load(model_path, device="cpu")

    def predict(self, obs: np.ndarray) -> int:
        if self.mode == "OSPF" or self.model is None:
            return self.full_action
        action, _ = self.model.predict(obs, deterministic=True)
        return int(action)


class GreenNetFinalController(BaseSDNApp):
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.datapaths: Dict[int, object] = {}
        self.port_hw_addr: Dict[Tuple[int, int], str] = {}
        self._managed_down_ports: Set[Tuple[int, int]] = set()
        self.applied_tables: Dict[int, Dict[str, int]] = {}
        self.down_ports: Set[Tuple[int, int]] = set()
        self._initial_plan_applied = False
        self._prev_switch_states: Optional[Dict[str, bool]] = None
        self._prev_link_states: Optional[Dict[Tuple[str, str], bool]] = None
        self._cumulative_wakeup_j = 0.0
        self._decision_count = 0
        self._last_change_t: Optional[float] = None
        self._prev_demand_mbps: Optional[float] = None

        # Runtime settings
        self.mode = os.environ.get("GREENNET_MODE", "RL").strip().upper()
        self.link_bw_mbps = float(os.environ.get("GREENNET_LINK_BW_MBPS", "148.15"))
        self.poll_interval_s = float(os.environ.get("GREENNET_POLL_INTERVAL_S", "2.0"))
        self.cooldown_s = float(os.environ.get("GREENNET_COOLDOWN_S", "0.0"))
        default_model = os.path.join(
            PROJECT_ROOT, "models", "cont27g_lowlat", "ppo_cont27g_lowlat.zip"
        )
        self.model_path = os.environ.get("GREENNET_MODEL", default_model)
        self.telemetry_file = os.environ.get(
            "GREENNET_TELEMETRY_FILE",
            os.path.join(PROJECT_ROOT, "results", "mininet_final", "live_telemetry.json"),
        )

        # Match GreenNet-RL-Final training env 1:1
        self.env = GreenNetworkEnv(
            k=6,
            topology_type="fattree_k6",
            link_capacity_mbps=1000.0,
            green_mode="switch_sleep",
            max_steps_per_episode=1000,
            training_mode=False,
            use_safety_filter=False,
            reward_mode="physics_util",
            full_duplex=True,
            ecmp_mode="equal_split",
        )
        self.env.power_model = NetworkPowerModel(profile=SwitchPowerProfile())
        self.current_action = int(self.env.full_action)

        self.agent = _PurePPOAdapter(
            model_path=self.model_path,
            mode=self.mode,
            full_action=int(self.env.full_action),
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
            env_capacity_mbps=1000.0,
            stale_after_s=max(15.0, self.poll_interval_s * 5.0),
        )

        self._all_sw_on = {sw: True for sw in self.env.topology.switches}
        self._all_links_on = {l: True for l in self.env.links}

        self.monitor_thread = hub.spawn(self._telemetry_loop)
        self.logger.info(
            f"[*] GreenNet-RL Final Controller ({SDN_BACKEND}) ready | mode={self.mode} | "
            f"model={os.path.basename(self.model_path)} | bw={self.link_bw_mbps:.2f} Mbps | "
            f"poll={self.poll_interval_s:.1f}s | cooldown={self.cooldown_s:.1f}s | shield=OFF"
        )

    # ------------------------------------------------------------- OpenFlow lifecycle
    @set_ev_cls(ofp_event.EventOFPStateChange, [MAIN_DISPATCHER, DEAD_DISPATCHER])
    def state_change_handler(self, ev):
        datapath = ev.datapath
        if ev.state == MAIN_DISPATCHER:
            if datapath.id not in self.datapaths:
                self.datapaths[datapath.id] = datapath
                sw_name = self.name_of.get(datapath.id, f"dpid-{datapath.id}")
                self.logger.info(
                    f"[+] Connected: {sw_name} ({len(self.datapaths)}/{len(self.env.topology.switches)})"
                )
        elif ev.state == DEAD_DISPATCHER:
            if datapath.id in self.datapaths:
                del self.datapaths[datapath.id]
                self.applied_tables.pop(datapath.id, None)
                self._initial_plan_applied = False
                if len(self.datapaths) == 0:
                    self._reset_session()

    def _reset_session(self) -> None:
        self._initial_plan_applied = False
        self._managed_down_ports.clear()
        self.port_hw_addr.clear()
        self.applied_tables.clear()
        self.down_ports.clear()
        self.current_action = int(self.env.full_action)
        self._last_change_t = None
        self._prev_switch_states = None
        self._prev_link_states = None
        self._prev_demand_mbps = None
        self._cumulative_wakeup_j = 0.0
        self._decision_count = 0
        self.collector._prev.clear()
        self.collector._rate.clear()
        self.collector._rx_rate.clear()
        self.collector.port_up.clear()
        self.collector.last_update = None
        self.logger.info("[*] All switches disconnected; session state reset.")

    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
    def switch_features_handler(self, ev):
        dp = ev.msg.datapath
        ofproto = dp.ofproto
        parser = dp.ofproto_parser
        self.datapaths[dp.id] = dp
        # Clear any stale cached state for this DPID (critical if OVS restarted)
        self.applied_tables.pop(dp.id, None)
        self.down_ports = {p for p in self.down_ports if p[0] != dp.id}
        self._managed_down_ports = {p for p in self._managed_down_ports if p[0] != dp.id}
        self._initial_plan_applied = False

        # Priority 1: punt ONLY ARP packets to controller (ARP proxy) so high-rate UDP/IP
        # traffic can never flood the Python controller via table-miss PacketIn.
        arp_match = parser.OFPMatch(eth_type=ether_types.ETH_TYPE_ARP)
        arp_actions = [parser.OFPActionOutput(ofproto.OFPP_CONTROLLER, ofproto.OFPCML_NO_BUFFER)]
        self._add_flow(dp, 1, arp_match, arp_actions)

        # Priority 0: drop any unmatched non-ARP packets silently at OVS
        drop_mod = parser.OFPFlowMod(
            datapath=dp,
            priority=0,
            match=parser.OFPMatch(),
            instructions=[],
            idle_timeout=0,
            hard_timeout=0,
        )
        dp.send_msg(drop_mod)
        dp.send_msg(parser.OFPPortDescStatsRequest(dp, 0))

    @set_ev_cls(ofp_event.EventOFPPortDescStatsReply, MAIN_DISPATCHER)
    def port_desc_stats_reply_handler(self, ev):
        dpid = ev.msg.datapath.id
        for port in ev.msg.body:
            if port.port_no <= ofproto_v1_3.OFPP_MAX:
                self.port_hw_addr[(dpid, port.port_no)] = port.hw_addr

    @set_ev_cls(ofp_event.EventOFPPortStatus, MAIN_DISPATCHER)
    def port_status_handler(self, ev):
        dpid = ev.msg.datapath.id
        port_no = ev.msg.desc.port_no
        if port_no > ofproto_v1_3.OFPP_MAX:
            return
        self.port_hw_addr[(dpid, port_no)] = ev.msg.desc.hw_addr
        if (dpid, port_no) in self._managed_down_ports or (dpid, port_no) in self.down_ports:
            return
        is_up = not bool(ev.msg.desc.state & ofproto_v1_3.OFPPS_LINK_DOWN)
        self.collector.set_port_state(dpid, port_no, is_up)

    # ------------------------------------------------------------- ARP proxy
    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def packet_in_handler(self, ev):
        msg = ev.msg
        dp = msg.datapath
        in_port = msg.match["in_port"]
        pkt = packet.Packet(msg.data)
        eth = pkt.get_protocols(ethernet.ethernet)[0]
        if eth.ethertype != ether_types.ETH_TYPE_ARP:
            return
        arp_pkt = pkt.get_protocol(arp.arp)
        if not arp_pkt or arp_pkt.opcode != arp.ARP_REQUEST:
            return
        dst_mac = self.ip_to_mac.get(arp_pkt.dst_ip)
        if not dst_mac:
            return
        reply = packet.Packet()
        reply.add_protocol(
            ethernet.ethernet(
                ethertype=ether_types.ETH_TYPE_ARP,
                dst=eth.src,
                src=dst_mac,
            )
        )
        reply.add_protocol(
            arp.arp(
                opcode=arp.ARP_REPLY,
                src_mac=dst_mac,
                src_ip=arp_pkt.dst_ip,
                dst_mac=arp_pkt.src_mac,
                dst_ip=arp_pkt.src_ip,
            )
        )
        reply.serialize()
        ofp = dp.ofproto
        parser = dp.ofproto_parser
        out = parser.OFPPacketOut(
            datapath=dp,
            buffer_id=ofp.OFP_NO_BUFFER,
            in_port=ofp.OFPP_CONTROLLER,
            actions=[parser.OFPActionOutput(in_port)],
            data=reply.data,
        )
        dp.send_msg(out)

    # ------------------------------------------------------------- Flow & port helpers
    def _add_flow(self, dp, priority: int, match, actions):
        ofp = dp.ofproto
        parser = dp.ofproto_parser
        inst = [parser.OFPInstructionActions(ofp.OFPIT_APPLY_ACTIONS, actions)]
        mod = parser.OFPFlowMod(
            datapath=dp,
            priority=priority,
            match=match,
            instructions=inst,
            idle_timeout=0,
            hard_timeout=0,
        )
        dp.send_msg(mod)

    def _del_flow(self, dp, eth_dst: str):
        ofp = dp.ofproto
        parser = dp.ofproto_parser
        match = parser.OFPMatch(eth_dst=eth_dst)
        mod = parser.OFPFlowMod(
            datapath=dp,
            command=ofp.OFPFC_DELETE,
            out_port=ofp.OFPP_ANY,
            out_group=ofp.OFPG_ANY,
            match=match,
        )
        dp.send_msg(mod)

    def _set_port_admin(self, dp, port_no: int, up: bool):
        hw = self.port_hw_addr.get((dp.id, port_no))
        if not hw:
            return
        ofp = dp.ofproto
        parser = dp.ofproto_parser
        config = 0 if up else ofp.OFPPC_PORT_DOWN
        mask = ofp.OFPPC_PORT_DOWN
        mod = parser.OFPPortMod(
            datapath=dp,
            port_no=port_no,
            hw_addr=hw,
            config=config,
            mask=mask,
            advertise=0,
        )
        dp.send_msg(mod)

    # ------------------------------------------------------------- Make-before-break plan
    def _build_plan(self, target_action: int) -> Plan:
        active_cores = set(self.env.core_actions[target_action])
        failed_links = self.collector.failed_links()
        new_tables, reachable = compute_forwarding(self.env.topology, active_cores, failed_links)

        target_down: Set[Tuple[int, int]] = set()
        for c in self.env.core_switches:
            if c not in active_cores:
                cdpid = self.dpid_map[c]
                for nb, pno in self.port_map[c].items():
                    target_down.add((cdpid, pno))
                    if nb in self.dpid_map:
                        target_down.add((self.dpid_map[nb], self.port_map[nb][c]))

        ports_up = sorted(self.down_ports - target_down)
        ports_down = sorted(target_down - self.down_ports)

        flow_add: List[Tuple[int, str, int]] = []
        flow_del: List[Tuple[int, str]] = []
        for dpid, tbl in new_tables.items():
            old_tbl = self.applied_tables.get(dpid, {})
            for mac, out_p in tbl.items():
                if old_tbl.get(mac) != out_p:
                    flow_add.append((dpid, mac, out_p))
            for mac in old_tbl:
                if mac not in tbl:
                    flow_del.append((dpid, mac))

        return Plan(
            action=target_action,
            active_cores=sorted(active_cores),
            ports_up=ports_up,
            flow_add=flow_add,
            flow_del=flow_del,
            ports_down=ports_down,
            reachable=reachable,
        )

    def _apply_plan(self, plan: Plan) -> None:
        # Phase 1: Wake target ports before moving traffic
        for dpid, port_no in plan.ports_up:
            dp = self.datapaths.get(dpid)
            if dp:
                self._managed_down_ports.discard((dpid, port_no))
                self._set_port_admin(dp, port_no, up=True)
        if plan.ports_up:
            hub.sleep(0.08)

        # Phase 2: Add/update forwarding entries, then remove stale ones
        for dpid, eth_dst, out_port in plan.flow_add:
            dp = self.datapaths.get(dpid)
            if dp:
                parser = dp.ofproto_parser
                self._add_flow(
                    dp,
                    100,
                    parser.OFPMatch(eth_dst=eth_dst),
                    [parser.OFPActionOutput(out_port)],
                )
        for dpid, eth_dst in plan.flow_del:
            dp = self.datapaths.get(dpid)
            if dp:
                self._del_flow(dp, eth_dst)

        if plan.ports_down:
            hub.sleep(0.08)
        # Phase 3: Sleep unused core ports after traffic has drained
        for dpid, port_no in plan.ports_down:
            dp = self.datapaths.get(dpid)
            if dp:
                self._managed_down_ports.add((dpid, port_no))
                self._set_port_admin(dp, port_no, up=False)

        # Commit local state
        for dpid, eth_dst, out_port in plan.flow_add:
            self.applied_tables.setdefault(dpid, {})[eth_dst] = out_port
        for dpid, eth_dst in plan.flow_del:
            if dpid in self.applied_tables:
                self.applied_tables[dpid].pop(eth_dst, None)
        self.down_ports -= set(plan.ports_up)
        self.down_ports |= set(plan.ports_down)
        self.current_action = int(plan.action)

    # ------------------------------------------------------------- Observation (matches GreenNetworkEnv)
    def _build_obs(self, active_cores: Set[str]) -> Tuple[np.ndarray, float, float]:
        rates = self.collector.link_rates_mbps()
        utils = [float(np.clip(rates[l] / self.link_bw_mbps, 0.0, 2.0)) for l in self.env.links]
        real_demand = self.collector.demand_mbps()
        scale_ratio = 1000.0 / max(1e-6, self.link_bw_mbps)
        demand_env = real_demand * scale_ratio

        growth = 0.0
        if self._prev_demand_mbps is not None and self._prev_demand_mbps > 5.0:
            growth = float(np.clip((real_demand - self._prev_demand_mbps) / self._prev_demand_mbps, -0.5, 1.5))
        self._prev_demand_mbps = real_demand

        core_set = set(self.env.core_switches)
        core_load = sum(rates[l] for l in self.env.links if l[0] in core_set or l[1] in core_set)
        inter_share = (core_load / 2.0) / real_demand if real_demand > 1e-6 else 0.0
        diurnal = float(np.clip(demand_env / 10000.0, 0.25, 2.5))
        proactive_diurnal = float(np.clip(diurnal * (1.0 + 0.5 * max(0.0, growth)), 0.0, 5.0))

        feats: List[float] = [1.0 if c in active_cores else 0.0 for c in self.env.core_switches]
        feats.extend(utils)
        feats.append(proactive_diurnal)
        feats.append(float(np.clip(demand_env / 10000.0, 0.0, 5.0)))
        feats.append(float(np.clip(inter_share + 0.35 * max(0.0, growth), 0.0, 2.0)))
        obs = np.array(feats, dtype=np.float32)
        return obs, real_demand, demand_env

    # ------------------------------------------------------------- Port stats handlers
    @set_ev_cls(ofp_event.EventOFPPortStatsReply, MAIN_DISPATCHER)
    def port_stats_reply_handler(self, ev):
        dpid = ev.msg.datapath.id
        stats = {
            p.port_no: (p.rx_bytes, p.tx_bytes)
            for p in ev.msg.body
            if p.port_no <= ofproto_v1_3.OFPP_MAX
        }
        self.collector.ingest_port_stats(dpid, stats, time.time())

    def _poll_all_switches(self):
        for dp in list(self.datapaths.values()):
            parser = dp.ofproto_parser
            ofp = dp.ofproto
            dp.send_msg(parser.OFPPortStatsRequest(dp, 0, ofp.OFPP_ANY))

    def _write_telemetry(self, payload: dict):
        os.makedirs(os.path.dirname(self.telemetry_file), exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(self.telemetry_file), suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        os.chmod(tmp, 0o644)
        os.replace(tmp, self.telemetry_file)

    # ------------------------------------------------------------- Main loop
    def _telemetry_loop(self):
        while True:
            hub.sleep(self.poll_interval_s)
            expected = len(self.env.topology.switches)
            if len(self.datapaths) < expected:
                continue

            self._poll_all_switches()
            if not self._initial_plan_applied:
                init_plan = self._build_plan(int(self.env.full_action))
                self._apply_plan(init_plan)
                self._initial_plan_applied = True
                self._last_change_t = time.time()
                self.logger.info(f"[*] Initial 9/9 OSPF plan installed across {expected} switches.")
                continue

            now = time.time()
            active_cores = set(self.env.core_actions[self.current_action])
            obs, real_demand_mbps, env_demand_mbps = self._build_obs(active_cores)

            requested = int(self.agent.predict(obs))
            req_cores = len(self.env.core_actions[requested])
            cur_cores = len(self.env.core_actions[self.current_action])
            reason = "pure_ppo" if self.mode != "OSPF" else "ospf_fixed"
            applied = requested

            # Optional light cooldown ONLY for downscaling (scale-up is always instant!)
            if (
                self.mode != "OSPF"
                and self.cooldown_s > 0.0
                and req_cores < cur_cores
                and self._last_change_t is not None
                and (now - self._last_change_t) < self.cooldown_s
            ):
                applied = self.current_action
                reason = "cooldown"

            if applied != self.current_action:
                plan = self._build_plan(applied)
                if plan.reachable:
                    self._apply_plan(plan)
                    self._last_change_t = now
                else:
                    reason = "unreachable_hold"

            self._decision_count += 1
            active_now = set(self.env.core_actions[self.current_action])
            rates = self.collector.link_rates_mbps()
            utils_dict = {l: min(1.0, rates[l] / self.link_bw_mbps) for l in self.env.links}
            max_util = max(utils_dict.values()) if utils_dict else 0.0

            switch_states = {
                sw: (sw in active_now if sw in self.env.core_switches else True)
                for sw in self.env.topology.switches
            }
            link_states = {
                l: (
                    (l[0] not in self.env.core_switches or l[0] in active_now)
                    and (l[1] not in self.env.core_switches or l[1] in active_now)
                )
                for l in self.env.links
            }

            if self._prev_switch_states is not None:
                trans = self.env.power_model.transition_energy_j(
                    self._prev_switch_states,
                    switch_states,
                    self._prev_link_states,
                    link_states,
                )
                self._cumulative_wakeup_j += float(trans.get("transition_energy_j", 0.0))
            self._prev_switch_states = switch_states
            self._prev_link_states = link_states

            pwr = self.env.power_model.calculate_total_power(
                switch_states=switch_states,
                link_states=link_states,
                switch_port_counts=self.env.switch_ports,
                link_utilizations=utils_dict,
            )
            # Fair EEE-aware OSPF baseline at the same offered traffic
            avg_u_ospf = min(1.0, (env_demand_mbps / 1000.0) / 36.0)
            ospf_utils = {l: (avg_u_ospf if real_demand_mbps > 0.5 else 0.0) for l in self.env.links}
            ospf_pwr = self.env.power_model.calculate_total_power(
                switch_states=self._all_sw_on,
                link_states=self._all_links_on,
                switch_port_counts=self.env.switch_ports,
                link_utilizations=ospf_utils,
            )

            self._write_telemetry({
                "step": self._decision_count,
                "timestamp": now,
                "mode": self.mode,
                "switches_connected": len(self.datapaths),
                "link_bw_mbps": self.link_bw_mbps,
                "real_demand_mbps": round(real_demand_mbps, 2),
                "env_scaled_demand_gbps": round(env_demand_mbps / 1000.0, 2),
                "ppo_raw_action": requested,
                "ppo_raw_cores": req_cores,
                "applied_action": self.current_action,
                "active_core_count": len(active_now),
                "active_cores": sorted(active_now),
                "reason": reason,
                "max_link_util": round(max_util, 3),
                "simulated_energy": {
                    "total_power_w": round(float(pwr["total_power_w"]), 2),
                    "ospf_eee_power_w": round(float(ospf_pwr["total_power_w"]), 2),
                    "max_power_w": round(float(pwr.get("max_power_w", 9540.0)), 2),
                    "cumulative_wakeup_energy_j": round(self._cumulative_wakeup_j, 2),
                },
            })


def main():
    parser = argparse.ArgumentParser(description="GreenNet-RL Final OpenFlow 1.3 Controller (os-ken / Ryu)")
    parser.add_argument("--port", type=int, default=int(os.environ.get("GREENNET_OFP_PORT", "6653")),
                        help="OpenFlow 1.3 TCP listen port")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    script_dir = os.path.dirname(os.path.abspath(__file__))
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)

    if osken_cfg is not None:
        osken_cfg.CONF.set_override("ofp_tcp_listen_port", args.port)

    app_manager.AppManager.run_apps(["ryu_final_controller"])


if __name__ == "__main__":
    main()


