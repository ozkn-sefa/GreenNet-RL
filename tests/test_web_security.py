"""Security regression tests for SEC-01 (result file serving and training request validation).

Tests clearly distinguish:
- Real filesystem containment tests (using pytest tmp_path and OS junctions/symlinks).
- ASGI HTTP pipeline tests (invoking FastAPI's ASGI interface directly with no live server).
- Mock-isolated worker/manager tests (preventing actual RL training or production writes).
"""

import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from typing import Any, Dict, Optional, Tuple
from urllib.parse import unquote

from fastapi import HTTPException
import pytest

from src.agents.live_trainer import (
    DQN_LEARNING_STARTS,
    DQN_TRAIN_FREQ,
    LiveTrainingManager,
    MAX_TRAINING_TIMESTEPS,
    MIN_TRAINING_TIMESTEPS,
    resolve_model_save_path,
)
from src.web import server


def asgi_request(
    method: str,
    raw_path: str,
    json_body: Optional[Dict[str, Any]] = None,
) -> Tuple[int, bytes, Dict[str, str]]:
    """Invoke the FastAPI ASGI app directly without starting a network server."""
    body_bytes = json.dumps(json_body).encode("utf-8") if json_body is not None else b""
    headers = []
    if json_body is not None:
        headers.append((b"content-type", b"application/json"))
        headers.append((b"content-length", str(len(body_bytes)).encode("ascii")))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": unquote(raw_path),
        "raw_path": raw_path.encode("ascii"),
        "query_string": b"",
        "root_path": "",
        "headers": headers,
        "client": ("127.0.0.1", 0),
        "server": ("testserver", 80),
    }

    async def _run() -> Tuple[int, bytes, Dict[str, str]]:
        sent_body = False
        response_done = asyncio.Event()
        status_code = 500
        response_headers: Dict[str, str] = {}
        chunks: list[bytes] = []

        async def receive() -> Dict[str, Any]:
            nonlocal sent_body
            if not sent_body:
                sent_body = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            await response_done.wait()
            return {"type": "http.disconnect"}

        async def send(message: Dict[str, Any]) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                for key, value in message.get("headers", []):
                    response_headers[key.decode("latin-1").lower()] = value.decode("latin-1")
            elif message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))
                if not message.get("more_body", False):
                    response_done.set()

        await server.app(scope, receive, send)
        return status_code, b"".join(chunks), response_headers

    return asyncio.run(_run())


@pytest.fixture()
def isolated_results_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Tuple[Path, Path, Path]:
    """Create isolated results/ and sibling outside canary file for real filesystem tests."""
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    valid_file = results_dir / "summary.txt"
    valid_file.write_text("SAFE_RESULT_CONTENT", encoding="utf-8")

    outside_file = tmp_path / "outside_secret.txt"
    outside_file.write_text("OUTSIDE_CANARY_DO_NOT_LEAK", encoding="utf-8")

    monkeypatch.setattr(server, "RESULTS_DIR", results_dir.resolve())
    return results_dir, valid_file, outside_file


# ---------------------------------------------------------------------------
# Real filesystem + ASGI HTTP tests for GET /results/{filename}
# ---------------------------------------------------------------------------
def test_results_valid_file_access(isolated_results_tree: Tuple[Path, Path, Path]):
    """A. Valid file inside trusted results directory is served with HTTP 200."""
    status, body, _ = asgi_request("GET", "/results/summary.txt")
    assert status == 200
    assert body == b"SAFE_RESULT_CONTENT"


def test_results_nonexistent_file_returns_404(isolated_results_tree: Tuple[Path, Path, Path]):
    """B. Nonexistent file inside trusted results directory returns HTTP 404 without path leakage."""
    results_dir, _, _ = isolated_results_tree
    status, body, _ = asgi_request("GET", "/results/does_not_exist.json")
    assert status == 404
    assert str(results_dir).encode("utf-8") not in body


@pytest.mark.parametrize("raw_target", ["../outside_secret.txt", "..", "."])
def test_results_rejects_parent_directory_traversal(
    isolated_results_tree: Tuple[Path, Path, Path],
    raw_target: str,
):
    """C. Parent directory traversal is rejected at both helper and ASGI HTTP layers."""
    results_dir, _, _ = isolated_results_tree
    with pytest.raises(HTTPException) as exc_info:
        server.resolve_result_file(raw_target, base_dir=results_dir)
    assert exc_info.value.status_code == 400
    assert str(results_dir) not in str(exc_info.value.detail)

    status, body, _ = asgi_request("GET", f"/results/{raw_target}")
    assert status in (400, 404)
    assert b"OUTSIDE_CANARY_DO_NOT_LEAK" not in body


def test_results_rejects_windows_backslash_traversal(isolated_results_tree: Tuple[Path, Path, Path]):
    """D. Windows backslash traversal (..\\outside_secret.txt) is rejected with HTTP 400."""
    results_dir, _, _ = isolated_results_tree
    with pytest.raises(HTTPException) as exc_info:
        server.resolve_result_file("..\\outside_secret.txt", base_dir=results_dir)
    assert exc_info.value.status_code == 400

    status, body, _ = asgi_request("GET", "/results/..%5Coutside_secret.txt")
    assert status == 400
    assert b"OUTSIDE_CANARY_DO_NOT_LEAK" not in body
    assert str(results_dir).encode("utf-8") not in body


def test_results_rejects_absolute_and_drive_qualified_paths(
    isolated_results_tree: Tuple[Path, Path, Path],
):
    """E. Absolute, UNC, and drive-qualified paths are rejected with HTTP 400."""
    results_dir, _, outside_file = isolated_results_tree
    candidates = [
        str(outside_file),
        "C:\\Windows\\win.ini",
        "C:outside_secret.txt",
        "\\\\server\\share\\file.txt",
        "/etc/passwd",
        "summary.txt\x00.png",
    ]
    for candidate in candidates:
        with pytest.raises(HTTPException) as exc_info:
            server.resolve_result_file(candidate, base_dir=results_dir)
        assert exc_info.value.status_code == 400

    for raw_url in (
        "/results/C:%5CWindows%5Cwin.ini",
        "/results/C:outside_secret.txt",
        "/results/%5C%5Cserver%5Cshare%5Cfile.txt",
    ):
        status, body, _ = asgi_request("GET", raw_url)
        assert status == 400
        assert b"OUTSIDE_CANARY_DO_NOT_LEAK" not in body


@pytest.mark.parametrize(
    "encoded_path",
    [
        "/results/%2e%2e%5coutside_secret.txt",
        "/results/%2e%2e%2foutside_secret.txt",
        "/results/%2e%2e",
        "/results/summary.txt%00.png",
    ],
)
def test_results_rejects_encoded_traversal(
    isolated_results_tree: Tuple[Path, Path, Path],
    encoded_path: str,
):
    """F. Percent-encoded traversal and null-byte payloads never return 200 or leak files."""
    status, body, _ = asgi_request("GET", encoded_path)
    assert status in (400, 404)
    assert b"OUTSIDE_CANARY_DO_NOT_LEAK" not in body


def test_results_rejects_symlink_or_junction_escape(
    isolated_results_tree: Tuple[Path, Path, Path],
):
    """G. Real OS symlink or Windows NTFS directory junction escaping results/ is rejected."""
    results_dir, _, outside_file = isolated_results_tree
    outside_dir = outside_file.parent
    verified_escape_mechanism = False

    # 1. Try a real file symlink where supported by OS/privileges.
    symlink_path = results_dir / "escape_symlink.txt"
    try:
        os.symlink(str(outside_file), str(symlink_path))
    except OSError:
        symlink_path = None

    if symlink_path is not None:
        verified_escape_mechanism = True
        try:
            with pytest.raises(HTTPException) as exc_info:
                server.resolve_result_file("escape_symlink.txt", base_dir=results_dir)
            assert exc_info.value.status_code == 400

            status, body, _ = asgi_request("GET", "/results/escape_symlink.txt")
            assert status == 400
            assert b"OUTSIDE_CANARY_DO_NOT_LEAK" not in body
        finally:
            if symlink_path.exists() or symlink_path.is_symlink():
                symlink_path.unlink()

    # 2. On Windows, verify real NTFS directory junction escape (works without admin rights).
    if sys.platform.startswith("win"):
        junction_path = results_dir / "escape_junction"
        proc = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(junction_path), str(outside_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            verified_escape_mechanism = True
            try:
                with pytest.raises(HTTPException) as exc_info:
                    server.resolve_result_file("escape_junction", base_dir=results_dir)
                assert exc_info.value.status_code == 400

                status, body, _ = asgi_request("GET", "/results/escape_junction")
                assert status == 400
                assert b"OUTSIDE_CANARY_DO_NOT_LEAK" not in body
            finally:
                subprocess.run(
                    ["cmd", "/c", "rmdir", str(junction_path)],
                    capture_output=True,
                    check=False,
                )

    assert verified_escape_mechanism, "Neither OS file symlink nor Windows NTFS junction could be created."


# ---------------------------------------------------------------------------
# ASGI HTTP + Mock-isolated tests for POST /api/train/start & LiveTrainingManager
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_algo", ["A2C", "SAC", "../evil", "..\\evil", "", "PPO/../../x", 123, None])
def test_train_start_rejects_invalid_algorithm(
    bad_algo: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """H & L. Invalid algorithms are rejected with 422 / ValueError without starting training."""
    called = False

    def spy_start(**kwargs: Any) -> Dict[str, Any]:
        nonlocal called
        called = True
        return {"status": "ok"}

    monkeypatch.setattr(server.training_manager, "start_training", spy_start)

    status, _, _ = asgi_request(
        "POST",
        "/api/train/start",
        json_body={"algo": bad_algo, "timesteps": 1000, "lr": 0.0003, "topology": "fattree_k4"},
    )
    assert status == 422
    assert called is False

    manager = LiveTrainingManager(models_dir=tmp_path)
    with pytest.raises(ValueError):
        manager.start_training(algo=bad_algo, timesteps=1000, lr=0.0003, topology_type="fattree_k4")
    assert manager.is_training is False
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "bad_topo",
    ["../evil", "..\\evil", "C:\\temp\\pwn", "unknown_topo", "", "fattree_k4/../../x", 42],
)
def test_train_start_rejects_invalid_topology(
    bad_topo: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """I & L. Invalid topologies are rejected at /api/train/start, /api/topology, and manager layers."""
    called = False

    def spy_start(**kwargs: Any) -> Dict[str, Any]:
        nonlocal called
        called = True
        return {"status": "ok"}

    monkeypatch.setattr(server.training_manager, "start_training", spy_start)

    status, _, _ = asgi_request(
        "POST",
        "/api/train/start",
        json_body={"algo": "PPO", "timesteps": 1000, "lr": 0.0003, "topology": bad_topo},
    )
    assert status == 422
    assert called is False

    manager = LiveTrainingManager(models_dir=tmp_path)
    with pytest.raises(ValueError):
        manager.start_training(algo="PPO", timesteps=1000, lr=0.0003, topology_type=bad_topo)
    assert manager.is_training is False
    assert list(tmp_path.iterdir()) == []


def test_topology_endpoint_rejects_traversal(monkeypatch: pytest.MonkeyPatch):
    """I. POST /api/topology/{name} rejects untrusted/traversal topology names with HTTP 400."""
    called = False

    def spy_set_topology(name: str) -> None:
        nonlocal called
        called = True

    monkeypatch.setattr(server.sim_engine, "set_topology", spy_set_topology)

    status, _, _ = asgi_request("POST", "/api/topology/..%5Cevil")
    assert status == 400
    assert called is False


@pytest.mark.parametrize(
    "bad_timesteps",
    [
        0,
        -1,
        MIN_TRAINING_TIMESTEPS - 1,
        MAX_TRAINING_TIMESTEPS + 1,
        10**9,
        5000.5,
        True,
        False,
        "5000",
        None,
    ],
)
def test_train_start_rejects_invalid_timesteps(
    bad_timesteps: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """J & L. Out-of-range or non-integer timesteps are rejected without starting training."""
    called = False

    def spy_start(**kwargs: Any) -> Dict[str, Any]:
        nonlocal called
        called = True
        return {"status": "ok"}

    monkeypatch.setattr(server.training_manager, "start_training", spy_start)

    status, _, _ = asgi_request(
        "POST",
        "/api/train/start",
        json_body={"algo": "PPO", "timesteps": bad_timesteps, "lr": 0.0003, "topology": "fattree_k4"},
    )
    assert status == 422
    assert called is False

    manager = LiveTrainingManager(models_dir=tmp_path)
    with pytest.raises(ValueError):
        manager.start_training(algo="PPO", timesteps=bad_timesteps, lr=0.0003, topology_type="fattree_k4")
    assert manager.is_training is False
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("bad_lr", [0.0, -0.001, 1.5, True, "0.001"])
def test_train_start_rejects_invalid_learning_rate(
    bad_lr: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """J & L. Invalid learning rates are rejected without starting training."""
    monkeypatch.setattr(
        server.training_manager,
        "start_training",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("start_training must not be called")),
    )
    status, _, _ = asgi_request(
        "POST",
        "/api/train/start",
        json_body={"algo": "PPO", "timesteps": 1000, "lr": bad_lr, "topology": "fattree_k4"},
    )
    assert status == 422

    manager = LiveTrainingManager(models_dir=tmp_path)
    with pytest.raises(ValueError):
        manager.start_training(algo="PPO", timesteps=1000, lr=bad_lr, topology_type="fattree_k4")
    assert manager.is_training is False


@pytest.mark.parametrize("non_finite_lr", [float("nan"), float("inf"), float("-inf")])
def test_live_training_manager_rejects_non_finite_learning_rates(
    non_finite_lr: float,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """REV01-F3. Direct manager calls reject NaN, +Inf, and -Inf before thread startup or file writes."""
    spawned: list[bool] = []
    monkeypatch.setattr(
        threading,
        "Thread",
        lambda *args, **kwargs: spawned.append(True),
    )

    manager = LiveTrainingManager(models_dir=tmp_path)
    with pytest.raises(ValueError, match="finite"):
        manager.start_training(algo="PPO", timesteps=1000, lr=non_finite_lr, topology_type="fattree_k4")
    assert spawned == []
    assert manager.is_training is False
    assert manager.state == "IDLE"
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "bad_dqn_timesteps",
    [
        MIN_TRAINING_TIMESTEPS,
        DQN_LEARNING_STARTS - 1,
        DQN_LEARNING_STARTS,
        DQN_LEARNING_STARTS + DQN_TRAIN_FREQ - 1,
    ],
)
def test_dqn_rejects_timesteps_below_first_gradient_update(
    bad_dqn_timesteps: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """REV01-F2 / REV02-C4. DQN enforces rollout-aligned 204-step policy (201..203 overshoot is rejected)."""
    called = False

    def spy_start(**kwargs: Any) -> Dict[str, Any]:
        nonlocal called
        called = True
        return {"status": "ok"}

    monkeypatch.setattr(server.training_manager, "start_training", spy_start)

    status, _, _ = asgi_request(
        "POST",
        "/api/train/start",
        json_body={
            "algo": "DQN",
            "timesteps": bad_dqn_timesteps,
            "lr": 0.0003,
            "topology": "fattree_k4",
        },
    )
    assert status == 422
    assert called is False

    manager = LiveTrainingManager(models_dir=tmp_path)
    with pytest.raises(ValueError, match="DQN"):
        manager.start_training(
            algo="DQN",
            timesteps=bad_dqn_timesteps,
            lr=0.0003,
            topology_type="fattree_k4",
        )
    assert manager.is_training is False
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("req_algo", "expected_algo", "req_topo", "expected_topo"),
    [
        ("PPO", "PPO", "fattree_k4", "fattree_k4"),
        ("ppo", "PPO", "k4", "fattree_k4"),
        ("DQN", "DQN", "fattree_k6", "fattree_k6"),
        ("PPO", "PPO", "nsfnet", "nsfnet"),
        ("PPO", "PPO", "abilene", "abilene"),
        ("PPO", "PPO", None, None),
    ],
)
def test_train_start_accepts_valid_requests_with_mocked_worker(
    req_algo: str,
    expected_algo: str,
    req_topo: Optional[str],
    expected_topo: Optional[str],
    monkeypatch: pytest.MonkeyPatch,
):
    """K. Valid training requests pass validation and forward canonical arguments."""
    captured: Dict[str, Any] = {}

    def fake_start_training(algo: str, timesteps: int, lr: float, topology_type: str) -> Dict[str, Any]:
        captured.update(algo=algo, timesteps=timesteps, lr=lr, topology_type=topology_type)
        return {"status": "ok", "message": f"{algo} eğitimi başlatıldı."}

    monkeypatch.setattr(server.training_manager, "start_training", fake_start_training)

    payload: Dict[str, Any] = {"algo": req_algo, "timesteps": 5000, "lr": 0.0003}
    if req_topo is not None:
        payload["topology"] = req_topo

    status, body, _ = asgi_request("POST", "/api/train/start", json_body=payload)
    assert status == 200
    assert json.loads(body.decode("utf-8"))["status"] == "ok"
    assert captured["algo"] == expected_algo
    assert captured["timesteps"] == 5000
    if expected_topo is not None:
        assert captured["topology_type"] == expected_topo
    else:
        assert captured["topology_type"] in {"fattree_k4", "fattree_k6", "nsfnet", "abilene"}


def test_live_training_manager_validates_and_confines_model_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """K & L. Valid manager call starts isolated thread; rejected calls never spawn a thread or write files."""
    spawned: list[bool] = []

    class DummyThread:
        def __init__(self, target: Any, daemon: bool = True):
            self._target = target
            self.daemon = daemon

        def start(self) -> None:
            spawned.append(True)

    monkeypatch.setattr(threading, "Thread", DummyThread)

    manager = LiveTrainingManager(models_dir=tmp_path)

    # Rejected call must not spawn a thread or write any file.
    with pytest.raises(ValueError):
        manager.start_training(algo="PPO", timesteps=5000, lr=0.0003, topology_type="../escape")
    assert spawned == []
    assert manager.is_training is False
    assert list(tmp_path.iterdir()) == []

    # Valid call resolves path strictly inside tmp_path and spawns isolated worker thread.
    out_path = resolve_model_save_path("dqn", "k6", models_dir=tmp_path)
    assert out_path == (tmp_path.resolve() / "dqn_green_agent_fattree_k6.zip")
    assert out_path.is_relative_to(tmp_path.resolve())

    res = manager.start_training(algo="dqn", timesteps=5000, lr=0.0003, topology_type="k6")
    assert res["status"] == "ok"
    assert spawned == [True]
    assert manager.is_training is True


def test_train_stop_endpoint_preserves_ok_contract_and_reports_non_cancellable_publishing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """O. POST /api/train/stop preserves status='ok' with state/terminated fields and rejects PUBLISHING stops."""
    isolated_mgr = LiveTrainingManager(models_dir=tmp_path)
    monkeypatch.setattr(server, "training_manager", isolated_mgr)

    # Idle -> error
    status, body, _ = asgi_request("POST", "/api/train/stop")
    assert status == 200
    payload = json.loads(body.decode("utf-8"))
    assert payload["status"] == "error"
    assert payload["state"] == "IDLE"
    assert payload["terminated"] is True

    # Running -> ok + STOPPING + terminated=False (idempotent on repeat)
    with isolated_mgr._lock:
        isolated_mgr._state = "RUNNING"
        isolated_mgr._active_run_id = 1
        isolated_mgr.stop_flag = threading.Event()

    for _ in range(2):
        status, body, _ = asgi_request("POST", "/api/train/stop")
        assert status == 200
        payload = json.loads(body.decode("utf-8"))
        assert payload["status"] == "ok"
        assert payload["state"] == "STOPPING"
        assert payload["terminated"] is False
        assert payload["cancellable"] is True
        assert payload["run_id"] == 1

    # Publishing -> non-cancellable error
    with isolated_mgr._lock:
        isolated_mgr._state = "PUBLISHING"
    status, body, _ = asgi_request("POST", "/api/train/stop")
    assert status == 200
    payload = json.loads(body.decode("utf-8"))
    assert payload["status"] == "error"
    assert payload["state"] == "PUBLISHING"
    assert payload["terminated"] is False
    assert payload["cancellable"] is False
