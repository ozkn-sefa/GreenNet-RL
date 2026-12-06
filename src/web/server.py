"""
FastAPI Simulation Server & Multi-Stream WebSocket Telemetry Hub.
Provides:
1. Live Digital Twin Network Simulation (/ws/telemetry)
2. Live Interactive RL Training Studio (/ws/training)
3. Live Head-to-Head Arena (OSPF vs RL) (/ws/arena)

Concurrency & Lifecycle Model (SEC-02):
- Supported deployment scope: single-process local Uvicorn server (no multi-worker
  or crash-recovery guarantees are claimed).
- Import-time side effects are avoided via FastAPI lifespan hooks and lazy PEP 562
  module accessors (``initialize_server_state`` / ``shutdown_server_state``).
- Shared mutable state is synchronized with explicit lock ordering to prevent races
  and deadlocks:
      1. ``sim_engine._lock`` (RLock)
      2. ``_arena_lock`` (RLock)
  Locks are never acquired in reverse order and never held across background training.
"""

from contextlib import asynccontextmanager
import os
import sys
import json
import asyncio
import logging
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, Any, Optional
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, field_validator, model_validator
import uvicorn

logger = logging.getLogger(__name__)

from src.env.green_network_env import GreenNetworkEnv
from src.agents.rl_agent import GreenRLAgent
from src.agents.baselines import OSPFBaselineAgent, StaticHeuristicAgent
from src.agents.live_trainer import (
    DEFAULT_MODELS_DIR,
    LiveTrainingManager,
    LiveHeadToHeadArena,
    resolve_existing_checkpoint,
    validate_algorithm,
    validate_learning_rate,
    validate_timesteps,
    validate_topology,
)
from src.sdn.mininet_exporter import MininetExporter

_lifecycle_lock = threading.RLock()
_arena_lock = threading.RLock()
_server_initialized = False


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    """Explicit FastAPI startup/shutdown lifecycle for shared server components."""
    initialize_server_state()
    try:
        yield
    finally:
        shutdown_server_state()


app = FastAPI(
    title="Green SDN RL Network Simulator & Training Studio",
    version="2.0.0",
    lifespan=_lifespan,
)

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
RESULTS_DIR: Path = (PROJECT_ROOT / "results").resolve()
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def resolve_result_file(filename: str, base_dir: Optional[Path] = None) -> Path:
    """Resolve a result filename strictly inside the trusted results directory.

    Rejects empty names, null bytes, path separators, drive-qualified or absolute
    paths, traversal segments, and symlinks or junctions escaping ``base_dir``.
    """
    if not filename or "\x00" in filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    if (
        "/" in filename
        or "\\" in filename
        or ":" in filename
        or filename in {".", ".."}
        or Path(filename).name != filename
    ):
        raise HTTPException(status_code=400, detail="Invalid filename.")

    trusted_root = (base_dir if base_dir is not None else RESULTS_DIR).resolve()
    try:
        candidate = (trusted_root / filename).resolve(strict=False)
    except (OSError, ValueError):
        raise HTTPException(status_code=400, detail="Invalid filename.") from None

    if not candidate.is_relative_to(trusted_root) or candidate == trusted_root:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    if not candidate.is_file():
        raise HTTPException(status_code=404, detail="File not found.")

    return candidate


class SimulationEngine:
    def __init__(
        self,
        *,
        models_dir: Optional[Path] = None,
        allow_heuristic_fallback: bool = False,
    ):
        # Default directly to Fat-Tree k=6 (9 Core, 36 Pod Switches, 54 Hosts) for DCN Green Routing
        self._lock = threading.RLock()
        self._clients_lock = threading.Lock()
        self.models_dir: Path = (models_dir if models_dir is not None else DEFAULT_MODELS_DIR).resolve()
        self.allow_heuristic_fallback: bool = bool(allow_heuristic_fallback)
        self.env = GreenNetworkEnv(topology_type="fattree_k6", k=6, max_steps_per_episode=1000)
        self.active_mode = "RL"
        self.data_source = "digital_twin"  # "digital_twin" or "live_mininet"
        self.manual_action = 7
        self.step_delay = 1.0
        self.clients = set()
        self.rl_agent: Optional[GreenRLAgent] = None
        self._unloaded_reason: Optional[str] = None
        self._live_telemetry_path: Path = RESULTS_DIR / "live_sdn_telemetry.json"
        self._live_cmd_path: Path = RESULTS_DIR / "live_mininet_cmd.json"
        self._live_probe_path: Path = RESULTS_DIR / "live_mininet_probe.json"

        self.ospf_agent = OSPFBaselineAgent(env=self.env)
        self.heuristic_agent = StaticHeuristicAgent(env=self.env)
        self._load_or_handle_missing_agent()

        self.last_obs, self.last_info = self.env.reset(seed=42)
        self.prev_active_cores = set(self.last_info.get("active_cores", []))

    def add_client(self, websocket: WebSocket) -> None:
        with self._clients_lock:
            self.clients.add(websocket)

    def remove_client(self, websocket: WebSocket) -> None:
        with self._clients_lock:
            self.clients.discard(websocket)

    def clear_clients(self) -> None:
        with self._clients_lock:
            self.clients.clear()

    def _load_or_handle_missing_agent(self) -> None:
        """Attempt strict checkpoint loading; fall back only if explicitly opted in."""
        with self._lock:
            try:
                self.reload_agent(allow_fallback=self.allow_heuristic_fallback)
            except (FileNotFoundError, ValueError, RuntimeError) as exc:
                self.rl_agent = None
                self._unloaded_reason = f"{type(exc).__name__}"

    def reload_agent(
        self,
        model_path: Optional[str] = None,
        *,
        algo: Optional[str] = None,
        allow_fallback: bool = False,
        models_dir: Optional[Path] = None,
    ) -> Optional[GreenRLAgent]:
        """Resolve and load a validated RL checkpoint for the active topology.

        Never silently substitutes an untrained agent or heuristic; fallback activates
        only when ``allow_fallback=True`` is explicitly passed. Avoids partial state
        mutations if loading fails.
        """
        with self._lock:
            target_models_dir = (models_dir if models_dir is not None else self.models_dir).resolve()
            topo = getattr(self.env, "topology_type", "fattree_k4")
            try:
                resolved_path, resolved_algo = resolve_existing_checkpoint(
                    topo,
                    algo=algo,
                    explicit_path=model_path,
                    models_dir=target_models_dir,
                    confine_to_models_dir=True,
                )
                agent = GreenRLAgent(
                    env=self.env,
                    algo=resolved_algo,
                    model_path=str(resolved_path),
                    allow_heuristic_fallback=False,
                )
                self.models_dir = target_models_dir
                self.ospf_agent = OSPFBaselineAgent(env=self.env)
                self.heuristic_agent = StaticHeuristicAgent(env=self.env)
                self.rl_agent = agent
                self._unloaded_reason = None
                return agent
            except (FileNotFoundError, ValueError, RuntimeError) as exc:
                if allow_fallback:
                    fb = GreenRLAgent(
                        env=self.env,
                        algo=algo or "PPO",
                        allow_heuristic_fallback=True,
                        auto_load=False,
                    )
                    fb.fallback_reason = f"missing_or_incompatible_checkpoint:{type(exc).__name__}"
                    self.models_dir = target_models_dir
                    self.ospf_agent = OSPFBaselineAgent(env=self.env)
                    self.heuristic_agent = StaticHeuristicAgent(env=self.env)
                    self.rl_agent = fb
                    self._unloaded_reason = None
                    return fb
                raise

    def set_topology(self, topo_name: str):
        """Switches active simulation network topology (fattree_k4, fattree_k6, nsfnet, abilene)."""
        canonical = validate_topology(topo_name)
        with self._lock:
            if canonical == "abilene":
                new_env = GreenNetworkEnv(
                    topology_type="abilene",
                    green_mode="link_level",
                    traffic_source="real",
                    real_traffic_split="val",
                    real_traffic_loop=True,
                    max_steps_per_episode=1000,
                )
            else:
                new_env = GreenNetworkEnv(topology_type=canonical, max_steps_per_episode=1000)

            new_obs, new_info = new_env.reset(seed=42)
            self.env = new_env
            self.rl_agent = None
            self.ospf_agent = OSPFBaselineAgent(env=self.env)
            self.heuristic_agent = StaticHeuristicAgent(env=self.env)
            self._load_or_handle_missing_agent()

            self.last_obs, self.last_info = new_obs, new_info
            self.prev_active_cores = set(self.last_info.get("active_cores", []))
            self.prev_sleep_links = set(self.last_info.get("sleeping_links", []))

    def set_scenario(self, scenario_name: str):
        """Sets active workload profile: diurnal, datacenter_pareto, flash_crowd."""
        with self._lock:
            if hasattr(self.env, "traffic_gen") and self.env.traffic_gen:
                self.env.traffic_gen.set_workload_profile(scenario_name)

    def set_mode(self, mode: str):
        with self._lock:
            if mode in ["RL", "OSPF", "HEURISTIC", "MANUAL"]:
                self.active_mode = mode
                if self.data_source == "live_mininet":
                    self._write_live_mininet_cmd()

    def set_burst(self, enabled: bool):
        with self._lock:
            if hasattr(self.env, "traffic_gen") and self.env.traffic_gen:
                self.env.traffic_gen.set_burst_mode(enabled)
            if self.data_source == "live_mininet":
                self._write_live_mininet_cmd()

    def set_intensity(self, intensity: float):
        with self._lock:
            if hasattr(self.env, "traffic_gen") and self.env.traffic_gen:
                if float(intensity) < 2.1 and getattr(self.env.traffic_gen, "burst_mode", False):
                    self.env.traffic_gen.set_burst_mode(False)
                self.env.traffic_gen.set_intensity(intensity)
            if self.data_source == "live_mininet":
                self._write_live_mininet_cmd()

    def set_data_source(self, source: str) -> str:
        canonical = str(source).strip().lower()
        if canonical not in {"digital_twin", "live_mininet"}:
            raise ValueError(f"Unsupported data source '{source}'. Expected 'digital_twin' or 'live_mininet'.")
        with self._lock:
            self.data_source = canonical
            if canonical == "live_mininet":
                if getattr(self.env, "topology_type", "") != "fattree_k6":
                    self.set_topology("fattree_k6")
                self._write_live_mininet_cmd()
            return self.data_source

    def _write_live_mininet_cmd(self) -> None:
        intensity = float(getattr(self.env.traffic_gen, "traffic_intensity", 0.85)) if hasattr(self.env, "traffic_gen") else 0.85
        burst = bool(getattr(self.env.traffic_gen, "burst_mode", False)) if hasattr(self.env, "traffic_gen") else False
        cmd = {
            "timestamp": time.time(),
            "intensity": round(intensity, 3),
            "burst": burst,
            "mode": "OSPF" if self.active_mode == "OSPF" else "RL",
        }
        try:
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=str(RESULTS_DIR), suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(cmd, f)
            os.chmod(tmp, 0o644)
            os.replace(tmp, str(self._live_cmd_path))
        except OSError:
            logger.warning("Could not write live Mininet command file.")

    def get_mininet_status(self) -> Dict[str, Any]:
        now = time.time()
        if not self._live_telemetry_path.is_file():
            return {"connected": False, "switches_connected": 0, "switches_expected": 45, "real_demand_mbps": 0.0}
        try:
            snap = json.loads(self._live_telemetry_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"connected": False, "switches_connected": 0, "switches_expected": 45, "real_demand_mbps": 0.0}
        fresh = (now - float(snap.get("timestamp", 0.0))) < 15.0
        sw_conn = int(snap.get("switches_connected", 0))
        sw_exp = int(snap.get("switches_expected", 45))
        return {
            "connected": bool(fresh and sw_conn >= sw_exp and sw_exp > 0),
            "switches_connected": sw_conn if fresh else 0,
            "switches_expected": sw_exp,
            "real_demand_mbps": float(snap.get("real_demand_mbps", 0.0)) if fresh else 0.0,
            "step": int(snap.get("step", 0)),
        }

    def _build_live_mininet_payload(self) -> Dict[str, Any]:
        import datetime

        now = time.time()
        snap = None
        if self._live_telemetry_path.is_file():
            try:
                snap = json.loads(self._live_telemetry_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                snap = None

        probe = {}
        if self._live_probe_path.is_file():
            try:
                cand = json.loads(self._live_probe_path.read_text(encoding="utf-8"))
                if now - float(cand.get("timestamp", 0.0)) < 15.0:
                    probe = cand
            except (OSError, json.JSONDecodeError):
                probe = {}

        fresh = bool(snap and (now - float(snap.get("timestamp", 0.0))) < 15.0)
        sw_conn = int(snap.get("switches_connected", 0)) if (snap and fresh) else 0
        sw_exp = int(snap.get("switches_expected", len(self.env.topology.switches))) if snap else len(self.env.topology.switches)
        connected = bool(fresh and sw_conn >= sw_exp and sw_exp > 0)

        active_cores = list(snap.get("active_cores", self.env.core_switches)) if connected else list(self.env.core_switches)
        active_core_set = set(active_cores)
        demand_mbps = float(snap.get("real_demand_mbps", 0.0)) if connected else 0.0
        max_util = float(snap.get("max_link_util", 0.0)) if connected else 0.0
        energy = snap.get("simulated_energy", {}) if connected else {}
        total_power_w = float(energy.get("total_power_w", 6570.0))
        ospf_power_w = float(energy.get("ospf_power_w", 6570.0))
        max_power_w = float(energy.get("max_power_w", 9540.0))
        net_savings_w = float(energy.get("net_sleep_savings_w", max(0.0, ospf_power_w - total_power_w)))
        net_savings_pct = float(energy.get("net_sleep_savings_percent", (net_savings_w / ospf_power_w * 100.0) if ospf_power_w > 0 else 0.0))
        total_eee_savings_pct = float(energy.get("energy_savings_percent", 0.0))

        # Carbon saved per hour (420 g CO2 / kWh)
        carbon_intensity = 420.0
        saved_co2_g_hr = round((net_savings_w / 1000.0) * carbon_intensity, 1)
        saved_co2_daily_kg = round((saved_co2_g_hr * 24.0) / 1000.0, 2)

        avg_delay_ms = float(probe.get("ping_rtt_ms", 0.25)) if connected else 0.0
        loss_rate = float(probe.get("ping_loss_pct", 0.0)) / 100.0 if connected else 0.0
        active_flows = int(probe.get("active_flows", 12 if demand_mbps > 1.0 else 0)) if connected else 0

        link_utils = snap.get("link_utilizations", {}) if connected else {}
        link_loads = snap.get("link_loads", {}) if connected else {}
        step_num = int(snap.get("step", 0)) if connected else 0
        reason = str(snap.get("reason", "policy")) if connected else "waiting"
        control_mode = str(snap.get("control_mode", self.active_mode)) if connected else self.active_mode
        ppo_raw = int(snap.get("ppo_raw_action", 0)) if connected else 0
        applied_act = int(snap.get("applied_action", 7)) if connected else 7

        now_str = datetime.datetime.now().strftime("%H:%M:%S")
        if not connected:
            ai_speech = {
                "title": "🔌 Canlı Mininet Bekleniyor...",
                "message": (
                    "OpenFlow 1.3 kontrolcüsüne bağlı aktif Mininet ağı henüz algılanmadı. "
                    "Terminalde 'sudo mn -c && sudo .venv/bin/python mininet_scripts/live_mininet_runner.py' "
                    "komutunu başlattığınızda 45 gerçek Open vSwitch switch otomatik bağlanacaktır."
                ),
                "type": "ospf",
                "time": now_str,
                "active_cores": active_cores,
                "demand_mbps": 0,
                "savings_pct": 0.0,
            }
        else:
            prev_cores = getattr(self, "prev_active_cores", active_core_set)
            newly_opened = active_core_set - prev_cores
            newly_closed = prev_cores - active_core_set
            self.prev_active_cores = active_core_set
            readable_active = ", ".join(c.replace("c_", "C") for c in sorted(active_core_set))
            if control_mode == "OSPF":
                title = "⚡ Canlı Mininet — OSPF Modu (9/9 Açık)"
                msg = (
                    f"45 gerçek OVS switch üzerinde tüm 9 omurga açık tutuluyor. "
                    f"Gerçek OpenFlow trafiği: {demand_mbps:.0f} Mbps | Ping RTT: {avg_delay_ms:.2f} ms."
                )
                t_cls = "ospf"
            elif newly_opened:
                opened_str = ", ".join(c.replace("c_", "C") for c in sorted(newly_opened))
                title = f"📈 Canlı OpenFlow: Omurga Uyandırıldı (+{opened_str})"
                msg = (
                    f"Gerçek OVS sayaçlarından {demand_mbps:.0f} Mbps trafik okundu (PPO aksiyon={ppo_raw}, {reason}). "
                    f"{len(active_core_set)}/9 core aktif ({readable_active}), kayıp %{loss_rate*100:.1f}, RTT {avg_delay_ms:.2f} ms."
                )
                t_cls = "scale_up"
            elif newly_closed:
                closed_str = ", ".join(c.replace("c_", "C") for c in sorted(newly_closed))
                title = f"🌙 Canlı OpenFlow: Omurga Uyutuldu (-{closed_str})"
                msg = (
                    f"Gerçek OVS trafiği {demand_mbps:.0f} Mbps'e düştü. PPO portu kapattı (OFPPortMod) ve "
                    f"{len(active_core_set)}/9 core'a indi! OSPF'ye göre -{net_savings_w:.0f} W (%{net_savings_pct:.1f}) tasarruf."
                )
                t_cls = "scale_down"
            else:
                title = f"🔌 Canlı Mininet OpenFlow 1.3 ({len(active_core_set)}/9 Core)"
                msg = (
                    f"45 gerçek Open vSwitch switch'ten anlık {demand_mbps:.0f} Mbps trafik akıyor "
                    f"(PPO={ppo_raw}→{applied_act}, {reason}). Aktif: {readable_active} | "
                    f"OSPF'ye göre -{net_savings_w:.0f} W (%{net_savings_pct:.1f}) tasarruf | Kayıp %{loss_rate*100:.1f}."
                )
                t_cls = "eco" if len(active_core_set) <= 2 else ("peak" if len(active_core_set) >= 9 else "balanced")

            ai_speech = {
                "title": title,
                "message": msg,
                "type": t_cls,
                "time": now_str,
                "active_cores": active_cores,
                "demand_mbps": int(round(demand_mbps)),
                "savings_pct": round(net_savings_pct, 1),
            }

        switch_states = {
            sw: (sw in active_core_set if sw in self.env.core_switches else True)
            for sw in self.env.topology.switches
        }
        nodes = [
            {
                "id": node,
                "label": self.env.topology.graph.nodes[node].get("label", node),
                "type": self.env.topology.graph.nodes[node].get("type", "switch"),
                "x": self.env.topology.graph.nodes[node].get("x", 0),
                "y": self.env.topology.graph.nodes[node].get("y", 0),
                "is_active": switch_states.get(node, True),
                "is_waking": False,
            }
            for node in self.env.topology.graph.nodes
        ]
        links = []
        for (u, v) in self.env.links:
            is_up = bool(switch_states.get(u, True) and switch_states.get(v, True))
            u_val = float(link_utils.get(f"{u}->{v}", link_utils.get(f"{v}->{u}", 0.0))) if is_up else 0.0
            l_val = float(link_loads.get(f"{u}->{v}", link_loads.get(f"{v}->{u}", 0.0))) if is_up else 0.0
            links.append(
                {
                    "source": u,
                    "target": v,
                    "load": l_val,
                    "utilization": u_val,
                    "is_active": is_up,
                    "is_sleeping": not is_up,
                }
            )

        return {
            "step": step_num,
            "data_source": "live_mininet",
            "mininet_connected": connected,
            "switches_connected": sw_conn,
            "switches_expected": sw_exp,
            "mode": control_mode,
            "topology_type": "fattree_k6",
            "is_link_level": False,
            "rl_policy_loaded": True,
            "active_policy_type": "PPO" if control_mode == "RL" else "OSPF",
            "policy_origin": "live_openflow_1.3",
            "fallback_active": False,
            "fallback_reason": None,
            "active_cores": active_cores,
            "waking_cores": [],
            "total_demand_mbps": round(demand_mbps, 1),
            "predicted_next_demand_mbps": round(demand_mbps, 1),
            "traffic_growth_rate": 0.0,
            "max_utilization": round(max_util, 4),
            "total_power_w": round(total_power_w, 1),
            "ospf_power_w": round(ospf_power_w, 1),
            "max_power_w": round(max_power_w, 1),
            "net_sleep_savings_w": round(net_savings_w, 1),
            "net_sleep_savings_percent": round(net_savings_pct, 1),
            "energy_savings_percent": round(total_eee_savings_pct, 1),
            "avg_delay_ms": round(avg_delay_ms, 2),
            "wakeup_delay_ms": 0.0,
            "packet_loss_rate": round(loss_rate, 4),
            "carbon_metrics": {
                "saved_carbon_vs_ospf_g_hr": saved_co2_g_hr,
                "saved_carbon_daily_kg": saved_co2_daily_kg,
                "carbon_intensity_g_kwh": carbon_intensity,
            },
            "burst_mode": bool(getattr(self.env.traffic_gen, "burst_mode", False)) if hasattr(self.env, "traffic_gen") else False,
            "traffic_intensity": float(getattr(self.env.traffic_gen, "traffic_intensity", 0.85)) if hasattr(self.env, "traffic_gen") else 0.85,
            "ai_speech": ai_speech,
            "nodes": nodes,
            "links": links,
            "active_demands": [{"flow_id": f"ovs_{i}", "demand_mbps": round(demand_mbps / max(1, active_flows), 1)} for i in range(active_flows)],
            "openflow_ops": snap.get("openflow_ops", {}) if connected else {},
        }

    def generate_ai_explanation(self, info: Dict[str, Any], action: int) -> Dict[str, Any]:
        import datetime
        active_cores = set(info.get("active_cores", []))
        prev_cores = getattr(self, "prev_active_cores", active_cores)
        self.prev_active_cores = active_cores

        sleeping_links = set(info.get("sleeping_links", []))
        prev_sleep_links = getattr(self, "prev_sleep_links", sleeping_links)
        self.prev_sleep_links = sleeping_links

        demand = int(info.get("total_demand_mbps", 0))
        savings = info.get("energy_savings_percent", 0)
        delay = info.get("avg_delay_ms", 1.0)
        max_util = float(info.get("max_utilization", 0.0))
        util_pct = int(max_util * 100)
        burst = getattr(self.env.traffic_gen, "burst_mode", False) if hasattr(self.env, "traffic_gen") else False
        is_link_level = getattr(self.env, "is_link_level", False)

        now_str = datetime.datetime.now().strftime("%H:%M:%S")

        # Specific intelligence for Link-Level WAN Green Optimization (Abilene)
        if is_link_level:
            sleep_count = len(sleeping_links)
            total_backbone_links = 15
            readable_sleep = ", ".join([l.replace("->", " ⇄ ") for l in sorted(sleeping_links)]) or "Tüm Hatlar Aktif"

            if self.active_mode == "OSPF":
                title = "OSPF Modu (Tüm Hatlar Açık)"
                msg = f"SNDlib Abilene omurgasında tüm 15 fiber hat ve 12 PoP router devrede. Enerji tasarrufu: %0 (İsraf yüksek)."
                type_class = "ospf"
            elif burst:
                title = "⚡ Ani WAN Trafik Dalgası (Burst)"
                msg = f"Ani veri dalgası ({demand} Mbps) tespit edildi! Gecikmeyi {delay:.2f} ms altında tutmak için tüm yedekli hatlar anında tam kapasiteye alındı. 0 paket kaybı sağlandı."
                type_class = "burst"
            elif sleep_count > len(prev_sleep_links):
                title = f"🌙 Hat EEE Uyku Modu ({readable_sleep})"
                msg = f"Gerçek trafik matrisi sakin ({demand} Mbps, max doluluk %{util_pct}). 12 router aktif tutulup {sleep_count} yedek hat LPI uykusuna alındı. Tasarruf: %{savings}!"
                type_class = "scale_down"
            elif sleep_count < len(prev_sleep_links):
                title = "📈 Kapasite Hatları Uyandırıldı"
                msg = f"Trafik {demand} Mbps seviyesine yükseldi (doluluk %{util_pct}). SLA aşımını engellemek için uyuyan hatlar milisaniyeler içinde uyandırıldı."
                type_class = "scale_up"
            else:
                if sleep_count > 0:
                    title = "🌿 Yeşil WAN Optimizasyonu"
                    msg = f"Gerçek SNDlib Abilene trafiği taşınıyor ({demand} Mbps). {sleep_count} yedek fiber link uykuda tutularak %{savings} enerji tasarrufu korunuyor."
                    type_class = "eco"
                else:
                    title = "⚡ Tam Kapasite Omurga"
                    msg = f"Yüksek WAN trafiği ({demand} Mbps). 12 şehir PoP router ve 15 omurga hattının tamamı devrede."
                    type_class = "peak"

            return {
                "title": title,
                "message": msg,
                "type": type_class,
                "time": now_str,
                "active_cores": list(active_cores),
                "sleeping_links": list(sleeping_links),
                "demand_mbps": demand,
                "savings_pct": savings
            }

        # Fat-Tree Data Center Switch Sleep Explanation
        active_count = len(active_cores)
        total_cores = len(self.env.core_switches)
        newly_opened = active_cores - prev_cores
        newly_closed = prev_cores - active_cores

        readable_opened = ", ".join([c.replace("c_", "C") for c in sorted(newly_opened)])
        readable_closed = ", ".join([c.replace("c_", "C") for c in sorted(newly_closed)])
        readable_active = ", ".join([c.replace("c_", "C") for c in sorted(active_cores)])

        net_savings_pct = info.get("net_sleep_savings_percent", 0.0)
        net_savings_w = int(round(info.get("net_sleep_savings_w", 0.0)))
        growth_rate = float(info.get("traffic_growth_rate", 0.0))
        pred_demand = int(round(info.get("predicted_next_demand_mbps", demand)))
        wakeup_delay = float(info.get("wakeup_delay_ms", 0.0))
        carbon_info = info.get("carbon_metrics", {})
        saved_co2 = carbon_info.get("saved_carbon_vs_ospf_g_hr", 0.0)

        if self.active_mode == "OSPF":
            title = "OSPF Modu (Tüm Cihazlar Açık)"
            msg = f"Geleneksel yönlendirme devrede. Tüm {total_cores} omurga anahtarı açık tutuluyor. Switch uyku tasarrufu: %0 (0 W — tüm kasalar aktif)."
            type_class = "ospf"
        elif burst:
            title = "⚡ Ani Trafik Patlaması (Burst)"
            if active_count == total_cores:
                msg = f"Ağa ani trafik dalgası geldi ({demand} Mbps)! Tıkanıklık ve paket kaybını engellemek için tüm omurga anahtarları devrede ({active_count}/{total_cores} Core aktif). Kesinti önlendi."
            else:
                msg = f"Ağa ani trafik dalgası geldi ({demand} Mbps)! Tıkanıklığı dağıtmak için ek kapasiteye geçtim ({active_count}/{total_cores} Core aktif: {readable_active})."
            type_class = "burst"
        elif newly_opened:
            if growth_rate >= 0.08 and max_util < 0.75:
                title = f"🔮 Proaktif Ön-Uyandırma (+{readable_opened})"
                msg = (
                    f"Trafikte yükseliş trendi (+%{int(growth_rate * 100)}, tahmini: {pred_demand} Mbps) tespit ettim! "
                    f"Switch uyanma gecikmesine (2.5 sn hızlı uyanma/sync, +{wakeup_delay:.2f} ms) yakalanmamak için {readable_opened} "
                    f"omurgasını darboğaz oluşmadan ÖNCE uyandırdım ({active_count}/{total_cores} aktif, -{net_savings_w} W tasarruf)."
                )
            else:
                title = f"📈 Kapasite Artırıldı (+{readable_opened})"
                msg = (
                    f"Trafik {demand} Mbps seviyesine yükseldi (en yoğun hat %{util_pct}). "
                    f"Gecikmeyi {delay:.2f} ms altında tutmak için {readable_opened} anahtarını uyandırdım "
                    f"(uyanma senkronizasyon etkisi: +{wakeup_delay:.2f} ms). Net tasarruf: -{net_savings_w} W (%{net_savings_pct})."
                )
            type_class = "scale_up"
        elif newly_closed:
            title = f"🌙 Enerji & Karbon Tasarrufu (-{readable_closed})"
            msg = (
                f"Trafik {demand} Mbps seviyesine geriledi. Boşuna elektrik yakmamak için {readable_closed} anahtarını uykuya aldım. "
                f"OSPF'ye göre net -{net_savings_w} W (%{net_savings_pct}) güç ve {saved_co2} g CO₂/saat emisyon önleniyor!"
            )
            type_class = "scale_down"
        else:
            if active_count <= 1:
                title = "🌿 Maksimum Yeşil Tasarruf"
                msg = f"Trafik sakin ({demand} Mbps). Yalnızca {readable_active} açık tutularak OSPF'ye kıyasla -{net_savings_w} W (%{net_savings_pct}) güç ve {saved_co2} g CO₂/saat tasarruf sağlıyorum."
                type_class = "eco"
            elif active_count < total_cores:
                title = "⛅ Dengeli Proaktif Çalışma"
                msg = f"Trafik {demand} Mbps (Tahmini: {pred_demand} Mbps). Açık olan {active_count} switch ({readable_active}) akışı rahatça taşıyor. Net -{net_savings_w} W (%{net_savings_pct}) tasarruf korunuyor."
                type_class = "balanced"
            else:
                title = "⚡ Tam Kapasite (0 Omurga Uykuda)"
                msg = f"Yoğun trafik ({demand} Mbps) nedeniyle {total_cores}/{total_cores} omurga anahtarı aktif. Uyuyan switch olmadığı için net switch tasarrufu 0 W (%0)."
                type_class = "peak"

        return {
            "title": title,
            "message": msg,
            "type": type_class,
            "time": now_str,
            "active_cores": list(active_cores),
            "demand_mbps": demand,
            "savings_pct": net_savings_pct
        }

    def trigger_step(self) -> Dict[str, Any]:
        with self._lock:
            return self._trigger_step_unlocked()

    def _trigger_step_unlocked(self) -> Dict[str, Any]:
        if self.data_source == "live_mininet":
            return self._build_live_mininet_payload()
        unloaded_rl_mode = False
        if self.active_mode == "RL":
            if self.rl_agent is None:
                unloaded_rl_mode = True
                action = self.env.full_action
            else:
                action = self.rl_agent.predict(self.last_obs, deterministic=True)
        elif self.active_mode == "OSPF":
            action = self.ospf_agent.predict(self.last_obs)
        elif self.active_mode == "HEURISTIC":
            action = self.heuristic_agent.predict(self.last_obs)
        else:
            action = self.manual_action

        self.last_obs, reward, terminated, truncated, self.last_info = self.env.step(action)
        if terminated or truncated:
            self.last_obs, self.last_info = self.env.reset()

        if unloaded_rl_mode:
            ai_speech = {
                "title": "⚠️ RL Modeli Yüklü Değil",
                "message": (
                    "Bu topoloji için doğrulanmış bir RL modeli bulunamadı. Otomatik sezgisel "
                    "yedek devre dışıdır; RL tasarruf metrikleri hesaplanmıyor."
                ),
                "type": "ospf",
                "time": "--:--:--",
                "active_cores": list(self.last_info.get("active_cores", [])),
                "demand_mbps": int(self.last_info.get("total_demand_mbps", 0)),
                "savings_pct": None,
            }
        else:
            ai_speech = self.generate_ai_explanation(self.last_info, action)
            if self.active_mode == "RL" and self.rl_agent is not None and self.rl_agent.fallback_active:
                ai_speech["title"] = f"[Sezgisel Yedek] {ai_speech['title']}"

        payload = dict(self.last_info)
        payload["data_source"] = "digital_twin"
        payload["mode"] = self.active_mode
        payload["reward"] = None if unloaded_rl_mode else round(reward, 2)
        payload["burst_mode"] = getattr(self.env.traffic_gen, "burst_mode", False) if hasattr(self.env, "traffic_gen") else False
        payload["traffic_intensity"] = getattr(self.env.traffic_gen, "traffic_intensity", 1.0) if hasattr(self.env, "traffic_gen") else 1.0
        payload["ai_speech"] = ai_speech
        payload["topology_type"] = getattr(self.env, "topology_type", "fattree_k4")
        payload["is_link_level"] = getattr(self.env, "is_link_level", False)

        policy_info = self.rl_agent.get_policy_info() if self.rl_agent is not None else None
        rl_loaded = bool(policy_info and policy_info["rl_policy_loaded"])
        payload["rl_policy_loaded"] = rl_loaded

        if self.active_mode != "RL":
            payload["active_policy_type"] = self.active_mode
            payload["policy_origin"] = policy_info["policy_origin"] if policy_info else None
            payload["fallback_active"] = False
            payload["fallback_reason"] = None
        elif policy_info is not None:
            payload["active_policy_type"] = policy_info["active_policy_type"]
            payload["policy_origin"] = policy_info["policy_origin"]
            payload["fallback_active"] = policy_info["fallback_active"]
            payload["fallback_reason"] = policy_info["fallback_reason"]
        else:
            payload["active_policy_type"] = "UNLOADED"
            payload["policy_origin"] = None
            payload["fallback_active"] = False
            payload["fallback_reason"] = self._unloaded_reason
            payload["net_sleep_savings_w"] = None
            payload["net_sleep_savings_percent"] = None
            payload["energy_savings_percent"] = None
            if isinstance(payload.get("carbon_metrics"), dict):
                cm = dict(payload["carbon_metrics"])
                cm["saved_carbon_vs_ospf_g_hr"] = None
                cm["saved_carbon_daily_kg"] = None
                payload["carbon_metrics"] = cm

        sleeping_links = set()
        if getattr(self.env, "is_link_level", False):
            sleeping_links = set(self.env.sleeping_links[self.env.current_action])

        waking_cores_set = set(self.last_info.get("waking_cores", []))

        payload["nodes"] = [
            {
                "id": node,
                "label": self.env.topology.graph.nodes[node].get("label", node),
                "type": self.env.topology.graph.nodes[node].get("type", "switch"),
                "x": self.env.topology.graph.nodes[node].get("x", 0),
                "y": self.env.topology.graph.nodes[node].get("y", 0),
                "is_active": self.env.switch_states.get(node, True),
                "is_waking": bool(node in waking_cores_set),
            }
            for node in self.env.topology.graph.nodes
        ]
        payload["links"] = [
            {
                "source": u,
                "target": v,
                "load": self.last_info["link_loads"].get(f"{u}->{v}", 0.0),
                "utilization": self.last_info["link_utilizations"].get(f"{u}->{v}", 0.0),
                "is_active": bool(self.env.switch_states.get(u, True) and self.env.switch_states.get(v, True) and (u, v) not in sleeping_links and (v, u) not in sleeping_links),
                "is_sleeping": bool((u, v) in sleeping_links or (v, u) in sleeping_links)
            }
            for (u, v) in self.env.links
        ]
        payload["active_demands"] = [
            {
                "flow_id": d.flow_id,
                "src": d.src,
                "dst": d.dst,
                "demand_mbps": d.demand_mbps,
                "is_burst": d.is_burst
            }
            for d in self.env.active_demands
        ]
        return payload


# ---------------------------------------------------------------------------
# Explicit Lifecycle & Lazy Module State Accessors (SEC-02: no import-time side effects)
# ---------------------------------------------------------------------------
_LAZY_SINGLETONS = {"sim_engine", "training_manager", "arena"}


def initialize_server_state() -> None:
    """Explicitly initialize shared server components (idempotent, single-process)."""
    global _server_initialized
    mod = sys.modules[__name__]
    with _lifecycle_lock:
        if "sim_engine" not in mod.__dict__:
            mod.__dict__["sim_engine"] = SimulationEngine()
        if "training_manager" not in mod.__dict__:
            mod.__dict__["training_manager"] = LiveTrainingManager()
        if "arena" not in mod.__dict__:
            new_arena = LiveHeadToHeadArena()
            try:
                new_arena.load_rl_agent()
            except (FileNotFoundError, ValueError, RuntimeError) as exc:
                logger.warning(
                    "Default arena checkpoint could not be preloaded (%s); arena remains UNLOADED.",
                    type(exc).__name__,
                )
                new_arena.unload_rl_agent()
            mod.__dict__["arena"] = new_arena
        _server_initialized = True


def shutdown_server_state() -> None:
    """Explicitly stop background training and clear live client references on shutdown."""
    global _server_initialized
    mod = sys.modules[__name__]
    with _lifecycle_lock:
        mgr = mod.__dict__.get("training_manager")
        if mgr is not None:
            try:
                mgr.stop_training()
                worker = getattr(mgr, "active_thread", None)
                if worker is not None and worker.is_alive():
                    worker.join(timeout=5.0)
            except Exception:
                logger.exception("Error while stopping LiveTrainingManager during server shutdown.")
        sim = mod.__dict__.get("sim_engine")
        if sim is not None:
            sim.clear_clients()
        _server_initialized = False


def __getattr__(name: str) -> Any:
    """Lazily initialize module-level singletons on first attribute access (PEP 562)."""
    if name in _LAZY_SINGLETONS:
        initialize_server_state()
        return sys.modules[__name__].__dict__[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _get_sim_engine() -> SimulationEngine:
    return getattr(sys.modules[__name__], "sim_engine")


def _get_training_manager() -> LiveTrainingManager:
    return getattr(sys.modules[__name__], "training_manager")


def _get_arena() -> LiveHeadToHeadArena:
    return getattr(sys.modules[__name__], "arena")


@app.get("/")
def get_dashboard():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return HTMLResponse("<h2>Dashboard is loading...</h2>")


@app.get("/report")
def get_project_report():
    report_path = os.path.join("results", "PROJECT_REPORT.html")
    if os.path.exists(report_path):
        return FileResponse(report_path)
    return HTMLResponse("<h2>Rapor henuz olusturulmadi. Lutfen 'python scripts/generate_report.py' calistirin.</h2>")


@app.get("/results/{filename}")
def get_results_file(filename: str):
    """Serve an existing file strictly from the trusted results directory."""
    file_path = resolve_result_file(filename)
    return FileResponse(file_path)


@app.post("/api/topology/{name}")
def set_topology(name: str):
    try:
        canonical_topology = validate_topology(name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    sim = _get_sim_engine()
    try:
        sim.set_topology(canonical_topology)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        logger.warning("Topology switch to %s failed: %s", canonical_topology, type(exc).__name__)
        raise HTTPException(
            status_code=409,
            detail=f"Topology '{canonical_topology}' could not be initialized ({type(exc).__name__}).",
        ) from None
    return {"status": "ok", "topology": canonical_topology}


@app.post("/api/scenario/{name}")
def set_scenario(name: str):
    sim = _get_sim_engine()
    sim.set_scenario(name)
    return {"status": "ok", "scenario": name}


@app.post("/api/mode/{mode}")
def set_simulation_mode(mode: str):
    sim = _get_sim_engine()
    with sim._lock:
        sim.set_mode(mode)
        telemetry = sim.trigger_step()
        active_mode = sim.active_mode
    return {"status": "ok", "mode": active_mode, "telemetry": telemetry}


@app.post("/api/burst/{state}")
def toggle_burst(state: str):
    enabled = (state.lower() in ["true", "1", "on"])
    sim = _get_sim_engine()
    with sim._lock:
        sim.set_burst(enabled)
        # 1. Yeni trafik agda olusur ve gozlem vektorune (last_obs) yansir
        sim.trigger_step()
        # 2. Yapay zeka modeli olculen yeni trafige bakarak omurga sayisina karar verir
        telemetry = sim.trigger_step()
    return {"status": "ok", "burst_mode": enabled, "telemetry": telemetry}


@app.post("/api/intensity/{intensity}")
@app.post("/api/traffic-intensity/{intensity}")
def set_traffic_intensity(intensity: float):
    sim = _get_sim_engine()
    with sim._lock:
        sim.set_intensity(intensity)
        sim.trigger_step()
        telemetry = sim.trigger_step()
    return {"status": "ok", "intensity": intensity, "telemetry": telemetry}


@app.post("/api/source/{source}")
def set_data_source(source: str):
    sim = _get_sim_engine()
    try:
        active_source = sim.set_data_source(source)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    with sim._lock:
        telemetry = sim.trigger_step()
    return {"status": "ok", "source": active_source, "telemetry": telemetry}


@app.get("/api/mininet/status")
def get_mininet_status():
    sim = _get_sim_engine()
    return sim.get_mininet_status()


@app.post("/api/export-mininet")
def export_mininet_files():
    MininetExporter.export_all()
    return {"status": "ok", "message": "Mininet and Ryu scripts generated in /mininet_scripts"}


class TrainRequest(BaseModel):
    algo: str = "PPO"
    timesteps: int = 5000
    lr: float = 0.0003
    topology: Optional[str] = None

    @field_validator("algo", mode="before")
    @classmethod
    def _validate_algo(cls, value: Any) -> str:
        return validate_algorithm(value)

    @field_validator("timesteps", mode="before")
    @classmethod
    def _validate_timesteps(cls, value: Any) -> int:
        return validate_timesteps(value)

    @field_validator("lr", mode="before")
    @classmethod
    def _validate_lr(cls, value: Any) -> float:
        return validate_learning_rate(value)

    @field_validator("topology", mode="before")
    @classmethod
    def _validate_topology(cls, value: Any) -> Optional[str]:
        if value is None:
            return None
        return validate_topology(value)

    @model_validator(mode="after")
    def _validate_algorithm_timesteps(self) -> "TrainRequest":
        validate_timesteps(self.timesteps, algo=self.algo)
        return self


@app.post("/api/train/start")
def start_live_training(req: TrainRequest):
    sim = _get_sim_engine()
    mgr = _get_training_manager()
    with sim._lock:
        raw_topo = req.topology if req.topology is not None else getattr(sim.env, "topology_type", "fattree_k4")
    try:
        topo = validate_topology(raw_topo)
        return mgr.start_training(
            algo=req.algo,
            timesteps=req.timesteps,
            lr=req.lr,
            topology_type=topo,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@app.post("/api/train/stop")
def stop_live_training():
    mgr = _get_training_manager()
    return mgr.stop_training()


@app.post("/api/train/apply")
def apply_trained_model():
    """Synchronized, rollback-safe publication of a validated checkpoint to sim_engine and arena."""
    sim = _get_sim_engine()
    mgr = _get_training_manager()
    ar = _get_arena()

    if getattr(mgr, "is_training", False):
        return {
            "status": "error",
            "code": "training_in_progress",
            "message": "Eğitim devam ederken model uygulanamaz; lütfen eğitimin tamamlanmasını veya durdurulmasını bekleyin.",
        }

    # Strict global lock order: sim._lock -> _arena_lock (never reversed).
    with sim._lock:
        with _arena_lock:
            prev_models_dir = sim.models_dir
            prev_rl_agent = sim.rl_agent
            prev_unloaded_reason = sim._unloaded_reason
            prev_ospf_agent = sim.ospf_agent
            prev_heuristic_agent = sim.heuristic_agent
            sim_updated = False
            try:
                topo = validate_topology(getattr(sim.env, "topology_type", "fattree_k4"))
                models_dir = mgr.models_dir
                preferred_path: Optional[Path] = None
                preferred_algo: Optional[str] = None
                if (
                    mgr.last_published_path is not None
                    and mgr.last_published_topology == topo
                    and mgr.last_published_path.is_file()
                ):
                    preferred_path = mgr.last_published_path
                    preferred_algo = mgr.last_published_algo

                ckpt_path, resolved_algo = resolve_existing_checkpoint(
                    topo,
                    algo=preferred_algo,
                    explicit_path=preferred_path,
                    models_dir=models_dir,
                    confine_to_models_dir=True,
                )
                sim.reload_agent(
                    model_path=str(ckpt_path),
                    algo=resolved_algo,
                    allow_fallback=False,
                    models_dir=models_dir,
                )
                sim_updated = True
                assert sim.rl_agent is not None

                ar.models_dir = models_dir
                if topo != "abilene" and ar.topology_type != topo:
                    ar.set_topology(topo)
                if ar.topology_type == topo:
                    ar.load_rl_agent(model_path=str(ckpt_path), algo=resolved_algo)

                policy_type = sim.rl_agent.active_policy_type
                return {
                    "status": "ok",
                    "algo": resolved_algo,
                    "active_policy_type": policy_type,
                    "policy_origin": sim.rl_agent.policy_origin,
                    "rl_policy_loaded": True,
                    "topology": topo,
                    "model": ckpt_path.name,
                    "message": f"Eğitilen {policy_type} modeli ({topo}) simülatöre ve test arenasına başarıyla yüklendi!",
                }
            except Exception as exc:
                if sim_updated:
                    # Roll back SimulationEngine to avoid partial state divergence if arena load failed.
                    sim.models_dir = prev_models_dir
                    sim.rl_agent = prev_rl_agent
                    sim._unloaded_reason = prev_unloaded_reason
                    sim.ospf_agent = prev_ospf_agent
                    sim.heuristic_agent = prev_heuristic_agent
                logger.exception("Model application failed (%s).", type(exc).__name__)
                return {
                    "status": "error",
                    "code": type(exc).__name__,
                    "message": f"Model yüklenirken hata oluştu ({type(exc).__name__}).",
                }


@app.websocket("/ws/telemetry")
async def websocket_telemetry(websocket: WebSocket):
    await websocket.accept()
    sim = _get_sim_engine()
    sim.add_client(websocket)
    try:
        while True:
            data = sim.trigger_step()
            await websocket.send_text(json.dumps(data))
            await asyncio.sleep(sim.step_delay)
    except WebSocketDisconnect:
        sim.remove_client(websocket)
    except Exception:
        sim.remove_client(websocket)


@app.websocket("/ws/training")
async def websocket_training(websocket: WebSocket):
    await websocket.accept()
    mgr = _get_training_manager()
    try:
        while True:
            # Poll training queue
            while not mgr.telemetry_queue.empty():
                item = mgr.telemetry_queue.get_nowait()
                await websocket.send_text(json.dumps(item))
            await asyncio.sleep(0.1)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass


@app.websocket("/ws/arena")
async def websocket_arena(websocket: WebSocket):
    await websocket.accept()
    ar = _get_arena()
    try:
        while True:
            with _arena_lock:
                data = ar.step()
            await websocket.send_text(json.dumps(data))
            await asyncio.sleep(1.0)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass


def start_server(host: str = "127.0.0.1", port: int = 8000):
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    start_server()
