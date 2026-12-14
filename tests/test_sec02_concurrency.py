"""Targeted concurrency, lifecycle, rollback, and error-sanitization tests for SEC-02.

Separates:
- Fresh-process import-time side-effect verification.
- In-process ASGI lifespan startup/shutdown and HTTP route tests (no live server).
- Real multithreaded race-condition tests using threading.Barrier.
- Fault-injection tests for rollback on partial apply failure and error sanitization.
"""

import asyncio
import json
from pathlib import Path
import subprocess
import sys
import threading
from typing import Any, Dict, List

import pytest

from src.agents.live_trainer import LiveHeadToHeadArena, LiveTrainingManager
from src.web import server


def _asgi_http_request(method: str, path: str) -> tuple[int, bytes]:
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "root_path": "",
        "headers": [],
        "client": ("127.0.0.1", 0),
        "server": ("testserver", 80),
    }

    async def _run() -> tuple[int, bytes]:
        sent = False
        done = asyncio.Event()
        status = 500
        chunks: List[bytes] = []

        async def receive() -> Dict[str, Any]:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": b"", "more_body": False}
            await done.wait()
            return {"type": "http.disconnect"}

        async def send(msg: Dict[str, Any]) -> None:
            nonlocal status
            if msg["type"] == "http.response.start":
                status = int(msg["status"])
            elif msg["type"] == "http.response.body":
                chunks.append(msg.get("body", b""))
                if not msg.get("more_body", False):
                    done.set()

        await server.app(scope, receive, send)
        return status, b"".join(chunks)

    return asyncio.run(_run())


def test_import_has_no_eager_singleton_side_effects():
    """Importing src.web.server must not eagerly construct SimulationEngine, arena, or load models."""
    code = (
        "import src.web.server as s; "
        "loaded = [k for k in ('sim_engine', 'training_manager', 'arena') if k in s.__dict__]; "
        "assert loaded == [], f'Eagerly initialized: {loaded}'; "
        "assert s._server_initialized is False; "
        "print('IMPORT_CLEAN')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "IMPORT_CLEAN" in proc.stdout


def test_asgi_lifespan_initializes_and_cleans_up_state(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """ASGI lifespan startup/shutdown explicitly manages initialization, client clearing, and training stop."""
    sim = server.SimulationEngine(models_dir=tmp_path, allow_heuristic_fallback=False)
    sim.add_client(object())  # type: ignore[arg-type]

    stop_called = threading.Event()

    class StubManager:
        def __init__(self) -> None:
            self.active_thread = None

        def stop_training(self) -> Dict[str, Any]:
            stop_called.set()
            return {"status": "ok"}

    monkeypatch.setattr(server, "sim_engine", sim)
    monkeypatch.setattr(server, "training_manager", StubManager())

    async def _run_lifespan() -> List[str]:
        events = iter([{"type": "lifespan.startup"}, {"type": "lifespan.shutdown"}])
        sent_types: List[str] = []

        async def receive() -> Dict[str, Any]:
            return next(events)

        async def send(msg: Dict[str, Any]) -> None:
            sent_types.append(msg["type"])

        await server.app({"type": "lifespan", "asgi": {"version": "3.0"}}, receive, send)
        return sent_types

    sent = asyncio.run(_run_lifespan())
    assert sent == ["lifespan.startup.complete", "lifespan.shutdown.complete"]
    assert stop_called.is_set()
    assert len(sim.clients) == 0
    assert server._server_initialized is False


def test_concurrent_step_and_topology_switch_no_race_or_shape_error(tmp_path: Path):
    """Real threads stepping and switching topologies concurrently must not raise shape or state races."""
    sim = server.SimulationEngine(models_dir=tmp_path, allow_heuristic_fallback=True)
    barrier = threading.Barrier(3)
    errors: List[BaseException] = []

    def stepper() -> None:
        try:
            barrier.wait(timeout=5.0)
            for _ in range(15):
                payload = sim.trigger_step()
                assert payload["topology_type"] in {"fattree_k4", "fattree_k6"}
                assert len(payload["nodes"]) > 0
        except BaseException as exc:
            errors.append(exc)

    def switcher_k4() -> None:
        try:
            barrier.wait(timeout=5.0)
            for _ in range(4):
                sim.set_topology("fattree_k4")
        except BaseException as exc:
            errors.append(exc)

    def switcher_k6() -> None:
        try:
            barrier.wait(timeout=5.0)
            for _ in range(4):
                sim.set_topology("fattree_k6")
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=fn) for fn in (stepper, switcher_k4, switcher_k6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30.0)
        assert not t.is_alive()

    assert errors == [], f"Concurrent simulation errors: {errors!r}"


def test_apply_rejects_while_training_in_progress_without_mutating_state(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """POST /api/train/apply must reject while training is active without touching sim_engine or arena."""
    sim = server.SimulationEngine(models_dir=tmp_path, allow_heuristic_fallback=False)
    ar = LiveHeadToHeadArena(topology_type="fattree_k4", models_dir=tmp_path)

    class BusyManager:
        is_training = True
        models_dir = tmp_path
        last_published_path = None
        last_published_topology = None
        last_published_algo = None

    monkeypatch.setattr(server, "sim_engine", sim)
    monkeypatch.setattr(server, "training_manager", BusyManager())
    monkeypatch.setattr(server, "arena", ar)

    status, body = _asgi_http_request("POST", "/api/train/apply")
    assert status == 200
    data = json.loads(body.decode("utf-8"))
    assert data["status"] == "error"
    assert data["code"] == "training_in_progress"
    assert sim.rl_agent is None
    assert ar.rl_agent is None


def test_apply_rollback_on_arena_failure_prevents_partial_state_and_path_leakage(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """Fault injection: if arena load fails after sim_engine reload, sim_engine rolls back and errors stay sanitized."""
    sim = server.SimulationEngine(models_dir=tmp_path, allow_heuristic_fallback=False)
    sim.set_topology("fattree_k4")
    prev_models_dir = sim.models_dir
    prev_agent = sim.rl_agent
    prev_reason = sim._unloaded_reason

    fake_ckpt = tmp_path / "ppo_green_agent_fattree_k4.zip"
    fake_ckpt.write_bytes(b"placeholder")

    class StubManager:
        is_training = False
        models_dir = tmp_path
        last_published_path = fake_ckpt
        last_published_topology = "fattree_k4"
        last_published_algo = "PPO"

    class StubAgent:
        active_policy_type = "PPO"
        policy_origin = "pure_rl"

    def fake_resolve(*args, **kwargs):
        return fake_ckpt, "PPO"

    def fake_reload(model_path=None, *, algo=None, allow_fallback=False, models_dir=None):
        sim.models_dir = Path(models_dir) if models_dir else sim.models_dir
        sim.rl_agent = StubAgent()  # type: ignore[assignment]
        sim._unloaded_reason = None
        return sim.rl_agent

    ar = LiveHeadToHeadArena(topology_type="fattree_k4", models_dir=tmp_path)

    def failing_arena_load(*args, **kwargs):
        raise RuntimeError(r"C:\Users\secret_user\private_dir\boom.pkl")

    monkeypatch.setattr(server, "sim_engine", sim)
    monkeypatch.setattr(server, "training_manager", StubManager())
    monkeypatch.setattr(server, "arena", ar)
    monkeypatch.setattr(server, "resolve_existing_checkpoint", fake_resolve)
    monkeypatch.setattr(sim, "reload_agent", fake_reload)
    monkeypatch.setattr(ar, "load_rl_agent", failing_arena_load)

    status, body = _asgi_http_request("POST", "/api/train/apply")
    assert status == 200
    data = json.loads(body.decode("utf-8"))
    assert data["status"] == "error"
    assert data["code"] == "RuntimeError"
    assert "secret_user" not in data["message"]
    assert "private_dir" not in data["message"]

    # Partial state must have been rolled back
    assert sim.models_dir == prev_models_dir
    assert sim.rl_agent is prev_agent
    assert sim._unloaded_reason == prev_reason


def test_concurrent_arena_step_and_apply_no_deadlock_or_race(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """Concurrent arena.step() under _arena_lock and apply_trained_model() must not deadlock or race."""
    sim = server.SimulationEngine(models_dir=tmp_path, allow_heuristic_fallback=False)
    sim.set_topology("fattree_k4")
    ar = LiveHeadToHeadArena(topology_type="fattree_k4", models_dir=tmp_path)
    mgr = LiveTrainingManager(models_dir=tmp_path)

    monkeypatch.setattr(server, "sim_engine", sim)
    monkeypatch.setattr(server, "training_manager", mgr)
    monkeypatch.setattr(server, "arena", ar)

    barrier = threading.Barrier(2)
    errors: List[BaseException] = []

    def arena_stepper() -> None:
        try:
            barrier.wait(timeout=5.0)
            for _ in range(15):
                with server._arena_lock:
                    res = ar.step()
                assert res["rl_policy_loaded"] is False
                assert res["active_policy_type"] == "UNLOADED"
        except BaseException as exc:
            errors.append(exc)

    def applier() -> None:
        try:
            barrier.wait(timeout=5.0)
            for _ in range(10):
                out = server.apply_trained_model()
                assert out["status"] == "error"
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=arena_stepper)
    t2 = threading.Thread(target=applier)
    t1.start()
    t2.start()
    t1.join(timeout=20.0)
    t2.join(timeout=20.0)
    assert not t1.is_alive() and not t2.is_alive()
    assert errors == []

