"""Concurrency, lifecycle, rollback, and isolated SB3 runtime tests for LiveTrainingManager.

Covers SEC-03, REV01-F2, REV02-C1, REV02-C2, REV02-C3, and REV02-C4.

Tests clearly distinguish:
- Real threading concurrency tests using Event/Barrier primitives (no sleep-based timing).
- Controlled fault-injection tests (explicitly mocked save/os.replace failures, not real disk faults).
- Isolated real CPU-only SB3 PPO & DQN smoke tests, including a real synthetic GreenNetworkEnv run.
"""

import os
from pathlib import Path
import queue
import threading
import time
from typing import Any, Callable, Dict, List, Optional
import zipfile

import gymnasium as gym
import numpy as np
import pytest

from src.agents.live_trainer import (
    DQN_LEARNING_STARTS,
    DQN_TRAIN_FREQ,
    LiveTrainingCallback,
    LiveTrainingManager,
    PPO_N_STEPS,
    STATE_IDLE,
    STATE_PUBLISHING,
    STATE_RUNNING,
    STATE_STOPPING,
    _publish_staged_artifacts,
)
from src.env.green_network_env import GreenNetworkEnv

TERMINAL_STATUSES = frozenset({"CANCELLED", "COMPLETED", "ERROR"})


def _drain_queue(q: queue.Queue) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    while True:
        try:
            items.append(q.get_nowait())
        except queue.Empty:
            return items


def _wait_for_idle(manager: LiveTrainingManager, timeout: float = 5.0) -> None:
    """Joins active worker if still running and waits until manager reaches STATE_IDLE."""
    worker = manager.active_thread
    if worker is not None:
        worker.join(timeout=timeout)
    deadline = time.monotonic() + timeout
    while manager.state != STATE_IDLE and time.monotonic() < deadline:
        time.sleep(0.01)
    assert manager.state == STATE_IDLE


def _terminal_events(events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [e for e in events if e.get("status") in TERMINAL_STATUSES]


class _DummyEnv:
    """Minimal environment stub tracking close() calls for lifecycle tests."""

    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _ControlledModel:
    """Deterministic stub model synchronized via threading.Event primitives."""

    def __init__(
        self,
        entered_learn: Optional[threading.Event] = None,
        allow_continue: Optional[threading.Event] = None,
        entered_save: Optional[threading.Event] = None,
        allow_save_finish: Optional[threading.Event] = None,
        fail_in_learn: Optional[Exception] = None,
        fail_in_save: Optional[Exception] = None,
        payload_bytes: bytes = b"COMPLETED_MODEL_BYTES",
        step_limit: int = 5,
    ) -> None:
        self.entered_learn = entered_learn
        self.allow_continue = allow_continue
        self.entered_save = entered_save
        self.allow_save_finish = allow_save_finish
        self.fail_in_learn = fail_in_learn
        self.fail_in_save = fail_in_save
        self.payload_bytes = payload_bytes
        self.step_limit = step_limit
        self.callback_returned_false = False
        self.save_calls: List[str] = []

    def learn(self, total_timesteps: int, callback: LiveTrainingCallback) -> None:
        if self.entered_learn is not None:
            self.entered_learn.set()
        if self.allow_continue is not None:
            assert self.allow_continue.wait(timeout=5.0), "Timed out waiting for learn release signal"
        if self.fail_in_learn is not None:
            raise self.fail_in_learn

        callback.locals = {"rewards": [1.0], "dones": [False], "infos": [{}]}
        for step in range(1, self.step_limit + 1):
            callback.num_timesteps = step
            if callback._on_step() is False:
                self.callback_returned_false = True
                return

    def save(self, path: str) -> None:
        self.save_calls.append(path)
        if self.entered_save is not None:
            self.entered_save.set()
        if self.allow_save_finish is not None:
            assert self.allow_save_finish.wait(timeout=5.0), "Timed out waiting for save release signal"
        if self.fail_in_save is not None:
            Path(path).write_bytes(b"PARTIAL_CORRUPT_DATA")
            raise self.fail_in_save
        Path(path).write_bytes(self.payload_bytes)


# ---------------------------------------------------------------------------
# Normal dual publication, DQN isolation, and concurrent starts
# ---------------------------------------------------------------------------
def test_ppo_fattree_k4_dual_publication_updates_model_and_cleans_temps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """K, L, Q. Successful PPO fattree_k4 run updates both checkpoints and manager.model cleanly."""
    env_stub = _DummyEnv()
    model_stub = _ControlledModel(payload_bytes=b"NEW_PPO_K4_ZIP")
    manager = LiveTrainingManager(models_dir=tmp_path)
    monkeypatch.setattr(manager, "_build_env", lambda topo: env_stub)
    monkeypatch.setattr(manager, "_build_model", lambda algo, env, lr: model_stub)

    res = manager.start_training(algo="PPO", timesteps=PPO_N_STEPS, lr=3e-4, topology_type="fattree_k4")
    assert res["status"] == "ok"
    assert res["run_id"] == 1

    worker = manager.active_thread
    assert worker is not None
    worker.join(timeout=5.0)
    assert not worker.is_alive()

    assert manager.state == STATE_IDLE
    assert manager.is_training is False
    assert manager.active_thread is None
    assert manager.model is model_stub
    assert env_stub.closed is True

    topo_model = tmp_path / "ppo_green_agent_fattree_k4.zip"
    default_model = tmp_path / "ppo_green_agent.zip"
    assert topo_model.read_bytes() == b"NEW_PPO_K4_ZIP"
    assert default_model.read_bytes() == b"NEW_PPO_K4_ZIP"
    assert list(tmp_path.glob("*.tmp.zip")) == []
    assert list(tmp_path.glob("*.bak.zip")) == []

    events = _drain_queue(manager.telemetry_queue)
    terminals = _terminal_events(events)
    assert len(terminals) == 1
    assert terminals[0]["status"] == "COMPLETED"
    assert terminals[0]["run_id"] == 1


def test_dqn_fattree_k4_never_overwrites_ppo_default_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """J. DQN training on fattree_k4 writes only dqn_green_agent_fattree_k4.zip and preserves ppo_green_agent.zip."""
    ppo_default = tmp_path / "ppo_green_agent.zip"
    ppo_default.write_bytes(b"ORIGINAL_PPO_DEFAULT")

    model_stub = _ControlledModel(payload_bytes=b"NEW_DQN_K4_ZIP")
    manager = LiveTrainingManager(models_dir=tmp_path)
    monkeypatch.setattr(manager, "_build_env", lambda topo: _DummyEnv())
    monkeypatch.setattr(manager, "_build_model", lambda algo, env, lr: model_stub)

    min_dqn = DQN_LEARNING_STARTS + DQN_TRAIN_FREQ
    assert manager.start_training(algo="DQN", timesteps=min_dqn, lr=3e-4, topology_type="fattree_k4")["status"] == "ok"
    worker = manager.active_thread
    assert worker is not None
    worker.join(timeout=5.0)

    assert (tmp_path / "dqn_green_agent_fattree_k4.zip").read_bytes() == b"NEW_DQN_K4_ZIP"
    assert ppo_default.read_bytes() == b"ORIGINAL_PPO_DEFAULT"
    assert manager.model is model_stub
    assert list(tmp_path.glob("*.tmp.zip")) == []
    assert list(tmp_path.glob("*.bak.zip")) == []


def test_concurrent_start_requests_launch_exactly_one_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Simultaneous start_training calls under a Barrier spawn strictly one worker thread."""
    entered = threading.Event()
    release = threading.Event()
    worker_creations = 0
    count_lock = threading.Lock()

    manager = LiveTrainingManager(models_dir=tmp_path)
    monkeypatch.setattr(manager, "_build_env", lambda topo: _DummyEnv())

    def build_model(algo: str, env: Any, lr: float) -> _ControlledModel:
        nonlocal worker_creations
        with count_lock:
            worker_creations += 1
        return _ControlledModel(entered_learn=entered, allow_continue=release)

    monkeypatch.setattr(manager, "_build_model", build_model)

    n_callers = 8
    barrier = threading.Barrier(n_callers)
    responses: List[Dict[str, Any]] = []
    resp_lock = threading.Lock()

    def caller() -> None:
        barrier.wait(timeout=5.0)
        r = manager.start_training(algo="PPO", timesteps=PPO_N_STEPS, lr=3e-4, topology_type="fattree_k6")
        with resp_lock:
            responses.append(r)

    threads = [threading.Thread(target=caller) for _ in range(n_callers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    assert entered.wait(timeout=5.0)
    assert sum(1 for r in responses if r["status"] == "ok") == 1
    assert sum(1 for r in responses if r["status"] == "error") == n_callers - 1

    worker = manager.active_thread
    assert worker is not None
    release.set()
    worker.join(timeout=5.0)
    assert not worker.is_alive()
    assert worker_creations == 1
    assert manager.state == STATE_IDLE


# ---------------------------------------------------------------------------
# REV02-C2: Permanent PROBE_1 & linearization point regressions (A, B, C, D, E)
# ---------------------------------------------------------------------------
def test_probe1_stop_during_temp_serialization_cancels_and_preserves_all_checkpoints_and_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """A, D, E, L, Q (PROBE_1 regression). Stop during model.save(tmp) cancels cleanly with zero overwrite."""
    existing_k4 = tmp_path / "ppo_green_agent_fattree_k4.zip"
    existing_def = tmp_path / "ppo_green_agent.zip"
    existing_k4.write_bytes(b"VALID_PREV_K4")
    existing_def.write_bytes(b"VALID_PREV_DEFAULT")

    entered_save = threading.Event()
    release_save = threading.Event()
    prev_model = object()

    manager = LiveTrainingManager(models_dir=tmp_path)
    manager.model = prev_model
    monkeypatch.setattr(manager, "_build_env", lambda topo: _DummyEnv())
    monkeypatch.setattr(
        manager,
        "_build_model",
        lambda algo, env, lr: _ControlledModel(
            entered_save=entered_save,
            allow_save_finish=release_save,
            payload_bytes=b"SHOULD_NEVER_BE_PUBLISHED",
        ),
    )

    assert manager.start_training(algo="PPO", timesteps=PPO_N_STEPS, lr=3e-4, topology_type="fattree_k4")["status"] == "ok"
    worker = manager.active_thread
    assert worker is not None
    assert entered_save.wait(timeout=5.0)

    # Stop arrives while worker is serializing temp artifact (still RUNNING, before linearization point).
    stop_res = manager.stop_training()
    assert stop_res["status"] == "ok"
    assert stop_res["state"] == STATE_STOPPING
    assert stop_res["terminated"] is False
    assert stop_res["cancellable"] is True

    release_save.set()
    worker.join(timeout=5.0)
    assert not worker.is_alive()

    assert existing_k4.read_bytes() == b"VALID_PREV_K4"
    assert existing_def.read_bytes() == b"VALID_PREV_DEFAULT"
    assert manager.model is prev_model
    assert manager.state == STATE_IDLE
    assert list(tmp_path.glob("*.tmp.zip")) == []
    assert list(tmp_path.glob("*.bak.zip")) == []

    terminals = _terminal_events(_drain_queue(manager.telemetry_queue))
    assert len(terminals) == 1
    assert terminals[0]["status"] == "CANCELLED"


def test_stop_immediately_before_publication_linearization_cancels_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """B, D, E, L, Q. Stop arriving right before _enter_publishing_if_not_cancelled prevents publication."""
    existing_k6 = tmp_path / "ppo_green_agent_fattree_k6.zip"
    existing_k6.write_bytes(b"VALID_K6_BEFORE_LIN")

    reached_lin = threading.Event()
    release_lin = threading.Event()
    prev_model = object()

    manager = LiveTrainingManager(models_dir=tmp_path)
    manager.model = prev_model
    monkeypatch.setattr(manager, "_build_env", lambda topo: _DummyEnv())
    monkeypatch.setattr(manager, "_build_model", lambda algo, env, lr: _ControlledModel())

    orig_enter = manager._enter_publishing_if_not_cancelled

    def gated_enter(run_id: int, stop_event: threading.Event) -> bool:
        reached_lin.set()
        assert release_lin.wait(timeout=5.0)
        return orig_enter(run_id, stop_event)

    monkeypatch.setattr(manager, "_enter_publishing_if_not_cancelled", gated_enter)

    assert manager.start_training(algo="PPO", timesteps=PPO_N_STEPS, lr=3e-4, topology_type="fattree_k6")["status"] == "ok"
    worker = manager.active_thread
    assert worker is not None
    assert reached_lin.wait(timeout=5.0)

    stop_res = manager.stop_training()
    assert stop_res["status"] == "ok"
    assert stop_res["state"] == STATE_STOPPING
    release_lin.set()
    worker.join(timeout=5.0)

    assert existing_k6.read_bytes() == b"VALID_K6_BEFORE_LIN"
    assert manager.model is prev_model
    assert list(tmp_path.glob("*.tmp.zip")) == []
    terminals = _terminal_events(_drain_queue(manager.telemetry_queue))
    assert len(terminals) == 1
    assert terminals[0]["status"] == "CANCELLED"


def test_stop_after_entering_publishing_is_rejected_and_publication_completes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """C, L. Once worker enters PUBLISHING, stop_training() is rejected as non-cancellable and run completes."""
    entered_pub = threading.Event()
    release_pub = threading.Event()

    manager = LiveTrainingManager(models_dir=tmp_path)
    monkeypatch.setattr(manager, "_build_env", lambda topo: _DummyEnv())
    new_model = _ControlledModel(payload_bytes=b"COMMITTED_IN_PUBLISHING")
    monkeypatch.setattr(manager, "_build_model", lambda algo, env, lr: new_model)

    def gated_publish(staged: Any) -> None:
        entered_pub.set()
        assert release_pub.wait(timeout=5.0)
        _publish_staged_artifacts(staged)

    import src.agents.live_trainer as lt_mod

    monkeypatch.setattr(lt_mod, "_publish_staged_artifacts", gated_publish)

    assert manager.start_training(algo="PPO", timesteps=PPO_N_STEPS, lr=3e-4, topology_type="fattree_k6")["status"] == "ok"
    worker = manager.active_thread
    assert worker is not None
    assert entered_pub.wait(timeout=5.0)

    assert manager.state == STATE_PUBLISHING
    stop_res = manager.stop_training()
    assert stop_res["status"] == "error"
    assert stop_res["state"] == STATE_PUBLISHING
    assert stop_res["terminated"] is False
    assert stop_res["cancellable"] is False

    # Restart is also rejected during PUBLISHING.
    assert manager.start_training(algo="PPO", timesteps=PPO_N_STEPS, lr=3e-4, topology_type="fattree_k6")["status"] == "error"

    release_pub.set()
    worker.join(timeout=5.0)

    assert (tmp_path / "ppo_green_agent_fattree_k6.zip").read_bytes() == b"COMMITTED_IN_PUBLISHING"
    assert manager.model is new_model
    assert manager.state == STATE_IDLE
    terminals = _terminal_events(_drain_queue(manager.telemetry_queue))
    assert len(terminals) == 1
    assert terminals[0]["status"] == "COMPLETED"


# ---------------------------------------------------------------------------
# REV02-C2: Permanent PROBE_2 & multi-file rollback regressions (F, G, H, I)
# ---------------------------------------------------------------------------
def test_probe2_second_destination_failure_rolls_back_first_and_preserves_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """F, G, L, Q (PROBE_2 regression; mocked os.replace fault). Restores 1st target and manager.model."""
    k4_ckpt = tmp_path / "ppo_green_agent_fattree_k4.zip"
    def_ckpt = tmp_path / "ppo_green_agent.zip"
    k4_ckpt.write_bytes(b"OLD_K4_VALID")
    def_ckpt.write_bytes(b"OLD_DEFAULT_VALID")

    prev_model = object()
    manager = LiveTrainingManager(models_dir=tmp_path)
    manager.model = prev_model
    monkeypatch.setattr(manager, "_build_env", lambda topo: _DummyEnv())
    monkeypatch.setattr(
        manager,
        "_build_model",
        lambda algo, env, lr: _ControlledModel(payload_bytes=b"NEW_K4_PARTIAL"),
    )

    real_replace = os.replace

    def fail_on_default_replace(src: str, dst: str) -> None:
        if Path(dst) == def_ckpt:
            raise OSError("simulated lock on second destination")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_on_default_replace)

    assert manager.start_training(algo="PPO", timesteps=PPO_N_STEPS, lr=3e-4, topology_type="fattree_k4")["status"] == "ok"
    worker = manager.active_thread
    assert worker is not None
    worker.join(timeout=5.0)

    assert k4_ckpt.read_bytes() == b"OLD_K4_VALID"
    assert def_ckpt.read_bytes() == b"OLD_DEFAULT_VALID"
    assert manager.model is prev_model
    assert manager.state == STATE_IDLE
    assert list(tmp_path.glob("*.tmp.zip")) == []
    assert list(tmp_path.glob("*.bak.zip")) == []

    terminals = _terminal_events(_drain_queue(manager.telemetry_queue))
    assert len(terminals) == 1
    assert terminals[0]["status"] == "ERROR"
    assert terminals[0]["rollback_succeeded"] is True


def test_rollback_removes_initially_absent_first_destination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """H, Q (mocked os.replace fault). Rollback unlinks newly created 1st target that did not exist before."""
    k4_ckpt = tmp_path / "ppo_green_agent_fattree_k4.zip"
    def_ckpt = tmp_path / "ppo_green_agent.zip"
    assert not k4_ckpt.exists()
    def_ckpt.write_bytes(b"OLD_DEFAULT_ONLY")

    prev_model = object()
    manager = LiveTrainingManager(models_dir=tmp_path)
    manager.model = prev_model
    monkeypatch.setattr(manager, "_build_env", lambda topo: _DummyEnv())
    monkeypatch.setattr(manager, "_build_model", lambda algo, env, lr: _ControlledModel())

    real_replace = os.replace

    def fail_on_default(src: str, dst: str) -> None:
        if Path(dst) == def_ckpt:
            raise OSError("simulated second destination failure")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_on_default)

    assert manager.start_training(algo="PPO", timesteps=PPO_N_STEPS, lr=3e-4, topology_type="fattree_k4")["status"] == "ok"
    worker = manager.active_thread
    assert worker is not None
    worker.join(timeout=5.0)

    assert not k4_ckpt.exists()
    assert def_ckpt.read_bytes() == b"OLD_DEFAULT_ONLY"
    assert manager.model is prev_model
    assert list(tmp_path.glob("*.tmp.zip")) == []
    assert list(tmp_path.glob("*.bak.zip")) == []

    terminals = _terminal_events(_drain_queue(manager.telemetry_queue))
    assert len(terminals) == 1
    assert terminals[0]["status"] == "ERROR"
    assert terminals[0]["rollback_succeeded"] is True


def test_rollback_failure_is_explicitly_reported_and_preserves_backup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """I (mocked os.replace fault). When rollback also fails, backup artifact is preserved and reported."""
    k4_ckpt = tmp_path / "ppo_green_agent_fattree_k4.zip"
    def_ckpt = tmp_path / "ppo_green_agent.zip"
    k4_ckpt.write_bytes(b"PRECIOUS_PREV_K4")
    def_ckpt.write_bytes(b"PRECIOUS_PREV_DEFAULT")

    prev_model = object()
    manager = LiveTrainingManager(models_dir=tmp_path)
    manager.model = prev_model
    monkeypatch.setattr(manager, "_build_env", lambda topo: _DummyEnv())
    monkeypatch.setattr(manager, "_build_model", lambda algo, env, lr: _ControlledModel())

    real_replace = os.replace

    def fail_second_and_rollback(src: str, dst: str) -> None:
        if Path(dst) == def_ckpt:
            raise OSError("simulated second destination failure")
        if ".bak.zip" in Path(src).name:
            raise OSError("simulated rollback restore failure")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_second_and_rollback)

    assert manager.start_training(algo="PPO", timesteps=PPO_N_STEPS, lr=3e-4, topology_type="fattree_k4")["status"] == "ok"
    worker = manager.active_thread
    assert worker is not None
    worker.join(timeout=5.0)

    assert manager.model is prev_model
    assert manager.state == STATE_IDLE
    assert list(tmp_path.glob("*.tmp.zip")) == []

    # Recoverable backup for k4_ckpt must be preserved with exact original bytes.
    preserved_backups = list(tmp_path.glob("*.bak.zip"))
    assert len(preserved_backups) == 1
    assert preserved_backups[0].read_bytes() == b"PRECIOUS_PREV_K4"

    terminals = _terminal_events(_drain_queue(manager.telemetry_queue))
    assert len(terminals) == 1
    assert terminals[0]["status"] == "ERROR"
    assert terminals[0]["rollback_succeeded"] is False
    assert terminals[0]["backups_preserved"] == 1
    assert "rollback failed" in terminals[0]["error"].lower()


def test_training_and_serialization_exceptions_preserve_model_and_checkpoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """F, Q. Learn and temp-save exceptions preserve manager.model and existing checkpoints, hide raw paths."""
    existing = tmp_path / "ppo_green_agent_fattree_k6.zip"
    existing.write_bytes(b"EXISTING_VALID_K6")
    prev_model = object()

    for label, model_factory in (
        ("learn", lambda: _ControlledModel(fail_in_learn=RuntimeError("internal C:\\secret\\path boom"))),
        ("save", lambda: _ControlledModel(fail_in_save=OSError("simulated serialization failure"))),
    ):
        env_stub = _DummyEnv()
        manager = LiveTrainingManager(models_dir=tmp_path)
        manager.model = prev_model
        monkeypatch.setattr(manager, "_build_env", lambda topo, e=env_stub: e)
        monkeypatch.setattr(manager, "_build_model", lambda algo, env, lr, mf=model_factory: mf())

        assert manager.start_training(algo="PPO", timesteps=PPO_N_STEPS, lr=3e-4, topology_type="fattree_k6")["status"] == "ok"
        _wait_for_idle(manager)

        assert manager.state == STATE_IDLE, label
        assert manager.model is prev_model, label
        assert env_stub.closed is True, label
        assert existing.read_bytes() == b"EXISTING_VALID_K6", label
        assert list(tmp_path.glob("*.tmp.zip")) == [], label
        terminals = _terminal_events(_drain_queue(manager.telemetry_queue))
        assert len(terminals) == 1
        assert terminals[0]["status"] == "ERROR"
        assert "C:\\secret\\path" not in terminals[0]["error"]


# ---------------------------------------------------------------------------
# REV02-C1 & REV02-C3: Physical thread exit, reservation stop, stale telemetry
# ---------------------------------------------------------------------------
def test_restart_rejected_after_cleanup_while_worker_thread_still_alive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """M (REV02-C1). IDLE is never reported and restart is rejected while worker thread remains physically alive."""
    cleanup_done = threading.Event()
    allow_thread_exit = threading.Event()

    manager = LiveTrainingManager(models_dir=tmp_path)
    monkeypatch.setattr(manager, "_build_env", lambda topo: _DummyEnv())
    monkeypatch.setattr(manager, "_build_model", lambda algo, env, lr: _ControlledModel())

    real_run_worker = manager._run_training_worker

    def run_with_post_cleanup_delay(*args: Any, **kwargs: Any) -> None:
        real_run_worker(*args, **kwargs)
        # _release_run_state() has already set _state = STATE_IDLE, but thread is still physically alive.
        cleanup_done.set()
        assert allow_thread_exit.wait(timeout=5.0)

    monkeypatch.setattr(manager, "_run_training_worker", run_with_post_cleanup_delay)

    assert manager.start_training(algo="PPO", timesteps=PPO_N_STEPS, lr=3e-4, topology_type="fattree_k6")["status"] == "ok"
    worker = manager.active_thread
    assert worker is not None
    assert cleanup_done.wait(timeout=5.0)
    assert worker.is_alive() is True

    # Even though _state is internally IDLE, observable state MUST NOT report IDLE while thread is alive.
    assert manager.state == STATE_STOPPING
    assert manager.is_training is True
    restart_rejected = manager.start_training(algo="PPO", timesteps=PPO_N_STEPS, lr=3e-4, topology_type="fattree_k6")
    assert restart_rejected["status"] == "error"

    allow_thread_exit.set()
    worker.join(timeout=5.0)
    assert not worker.is_alive()

    # Once physically terminated, state becomes IDLE and restart succeeds cleanly.
    assert manager.state == STATE_IDLE
    assert manager.is_training is False
    assert manager.active_thread is None

    monkeypatch.setattr(manager, "_run_training_worker", real_run_worker)
    res2 = manager.start_training(algo="PPO", timesteps=PPO_N_STEPS, lr=3e-4, topology_type="fattree_k6")
    assert res2["status"] == "ok"
    _wait_for_idle(manager)


def test_stop_between_reservation_and_thread_start_cancels_before_env_creation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """N (REV02-C1). Stop arriving between lock release and Thread.start() aborts cleanly before _build_env."""
    existing = tmp_path / "ppo_green_agent_fattree_k6.zip"
    existing.write_bytes(b"UNTOUCHED_BEFORE_RESERVATION_STOP")

    env_built = False

    def fail_if_env_built(topo: str) -> Any:
        nonlocal env_built
        env_built = True
        return _DummyEnv()

    manager = LiveTrainingManager(models_dir=tmp_path)
    monkeypatch.setattr(manager, "_build_env", fail_if_env_built)

    stop_result: Dict[str, Any] = {}
    real_thread_cls = threading.Thread

    class InterceptStartThread(real_thread_cls):
        def start(self) -> None:
            # Simulate a concurrent thread calling stop_training() before OS thread start executes.
            stopper = real_thread_cls(target=lambda: stop_result.update(manager.stop_training()))
            stopper.start()
            stopper.join(timeout=5.0)
            super().start()

    monkeypatch.setattr(threading, "Thread", InterceptStartThread)

    start_res = manager.start_training(algo="PPO", timesteps=PPO_N_STEPS, lr=3e-4, topology_type="fattree_k6")
    assert start_res["status"] == "ok"
    assert stop_result["status"] == "ok"
    assert stop_result["state"] == STATE_STOPPING
    assert stop_result["terminated"] is False

    worker = manager.active_thread
    if worker is not None:
        worker.join(timeout=5.0)
        assert not worker.is_alive()

    assert env_built is False
    assert existing.read_bytes() == b"UNTOUCHED_BEFORE_RESERVATION_STOP"
    assert manager.state == STATE_IDLE
    terminals = _terminal_events(_drain_queue(manager.telemetry_queue))
    assert len(terminals) == 1
    assert terminals[0]["status"] == "CANCELLED"
    assert terminals[0]["run_id"] == start_res["run_id"]


def test_thread_start_failure_rolls_back_lifecycle_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """If Thread.start() raises, manager rolls back to IDLE and clears worker handle."""
    class FailingStartThread:
        def __init__(self, target: Any, daemon: bool = True) -> None:
            self._target = target
            self.daemon = daemon

        def start(self) -> None:
            raise RuntimeError("can't start new thread")

    manager = LiveTrainingManager(models_dir=tmp_path)
    monkeypatch.setattr(threading, "Thread", FailingStartThread)

    with pytest.raises(RuntimeError, match="can't start new thread"):
        manager.start_training(algo="PPO", timesteps=PPO_N_STEPS, lr=3e-4, topology_type="fattree_k4")

    assert manager.state == STATE_IDLE
    assert manager.is_training is False
    assert manager.active_thread is None
    assert list(tmp_path.iterdir()) == []


def test_consecutive_runs_drain_stale_telemetry_and_correlate_run_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """P (REV02-C3). Starting run 2 drains unconsumed terminal events from run 1 and tags events with run_id."""
    manager = LiveTrainingManager(models_dir=tmp_path)
    monkeypatch.setattr(manager, "_build_env", lambda topo: _DummyEnv())
    monkeypatch.setattr(
        manager,
        "_build_model",
        lambda algo, env, lr: _ControlledModel(fail_in_learn=RuntimeError("run1 boom")),
    )

    res1 = manager.start_training(algo="PPO", timesteps=PPO_N_STEPS, lr=3e-4, topology_type="fattree_k6")
    assert res1["run_id"] == 1
    _wait_for_idle(manager)
    # Intentionally do NOT drain telemetry_queue before starting run 2.
    assert not manager.telemetry_queue.empty()

    monkeypatch.setattr(manager, "_build_model", lambda algo, env, lr: _ControlledModel())
    res2 = manager.start_training(algo="PPO", timesteps=PPO_N_STEPS, lr=3e-4, topology_type="fattree_k6")
    assert res2["run_id"] == 2
    _wait_for_idle(manager)

    run2_events = _drain_queue(manager.telemetry_queue)
    assert len(run2_events) > 0
    assert all(e.get("run_id") == 2 for e in run2_events)
    terminals = _terminal_events(run2_events)
    assert len(terminals) == 1
    assert terminals[0]["status"] == "COMPLETED"


def test_stale_worker_cannot_clear_newer_run_state(tmp_path: Path):
    """Stale _release_run_state(old_id) never clears state owned by a newer active run."""
    manager = LiveTrainingManager(models_dir=tmp_path)
    with manager._lock:
        manager._state = STATE_RUNNING
        manager._run_counter = 2
        manager._active_run_id = 2

    manager._release_run_state(run_id=1)
    assert manager.state == STATE_RUNNING
    assert manager._active_run_id == 2

    manager._release_run_state(run_id=2)
    assert manager.state == STATE_IDLE
    assert manager._active_run_id is None


# ---------------------------------------------------------------------------
# Isolated REAL CPU-only SB3 PPO, DQN, and GreenNetworkEnv smoke tests
# ---------------------------------------------------------------------------
class _MinimalStepSignalingEnv(gym.Env):
    """Minimal Gymnasium environment for fast, deterministic CPU-only SB3 smoke verification."""

    def __init__(
        self,
        step_reached_event: Optional[threading.Event] = None,
        resume_event: Optional[threading.Event] = None,
        pause_at_step: int = 2,
    ) -> None:
        super().__init__()
        self.observation_space = gym.spaces.Box(low=0.0, high=1.0, shape=(4,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(2)
        self._step_count = 0
        self._ep_step = 0
        self._step_reached_event = step_reached_event
        self._resume_event = resume_event
        self._pause_at_step = pause_at_step
        self.closed = False

    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        super().reset(seed=seed)
        self._ep_step = 0
        return np.zeros(4, dtype=np.float32), {}

    def step(self, action: int):
        self._step_count += 1
        self._ep_step += 1
        if self._step_count == self._pause_at_step and self._step_reached_event is not None:
            self._step_reached_event.set()
            if self._resume_event is not None:
                self._resume_event.wait(timeout=15.0)
        truncated = self._ep_step >= 16
        return (
            np.zeros(4, dtype=np.float32),
            0.1,
            False,
            truncated,
            {"energy_savings_percent": 10.0, "avg_delay_ms": 1.0, "active_cores": ["c_0_0"]},
        )

    def close(self) -> None:
        self.closed = True


def test_real_sb3_ppo_cooperative_cancellation_smoke(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Real CPU-only SB3 PPO worker stops cooperatively via callback and preserves existing checkpoint & model."""
    existing_model = tmp_path / "ppo_green_agent_fattree_k4.zip"
    existing_default = tmp_path / "ppo_green_agent.zip"
    existing_model.write_bytes(b"PRESERVED_BEFORE_CANCEL")
    existing_default.write_bytes(b"PRESERVED_DEFAULT_BEFORE_CANCEL")
    prev_model = object()

    step_reached = threading.Event()
    resume_env = threading.Event()
    smoke_env = _MinimalStepSignalingEnv(
        step_reached_event=step_reached,
        resume_event=resume_env,
        pause_at_step=2,
    )

    manager = LiveTrainingManager(models_dir=tmp_path)
    manager.model = prev_model
    monkeypatch.setattr(manager, "_build_env", lambda topo: smoke_env)

    res = manager.start_training(algo="PPO", timesteps=2048, lr=3e-4, topology_type="fattree_k4")
    assert res["status"] == "ok"
    worker = manager.active_thread
    assert worker is not None

    assert step_reached.wait(timeout=15.0), "SB3 PPO worker did not reach step 2 within timeout"
    stop_res = manager.stop_training()
    assert stop_res["status"] == "ok"
    assert stop_res["state"] == STATE_STOPPING
    assert stop_res["terminated"] is False
    resume_env.set()

    worker.join(timeout=15.0)
    assert not worker.is_alive(), "SB3 PPO worker did not terminate cooperatively within timeout"
    assert manager.state == STATE_IDLE
    assert manager.is_training is False
    assert smoke_env.closed is True
    assert manager.model is prev_model
    assert existing_model.read_bytes() == b"PRESERVED_BEFORE_CANCEL"
    assert existing_default.read_bytes() == b"PRESERVED_DEFAULT_BEFORE_CANCEL"
    assert list(tmp_path.glob("*.tmp.zip")) == []
    assert list(tmp_path.glob("*.bak.zip")) == []

    terminals = _terminal_events(_drain_queue(manager.telemetry_queue))
    assert len(terminals) == 1
    assert terminals[0]["status"] == "CANCELLED"


def test_real_green_network_env_ppo_cancellation_integration_smoke(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Real GreenNetworkEnv (synthetic fattree_k4) + real SB3 PPO worker cancels cleanly and preserves artifacts."""
    existing_model = tmp_path / "ppo_green_agent_fattree_k4.zip"
    existing_model.write_bytes(b"EXISTING_SYNTHETIC_K4")
    prev_model = object()

    step_reached = threading.Event()
    resume_env = threading.Event()
    steps_seen = 0

    real_env = GreenNetworkEnv(topology_type="fattree_k4", max_steps_per_episode=32, training_mode=True)
    orig_step: Callable[[int], Any] = real_env.step

    def signaled_step(action: int) -> Any:
        nonlocal steps_seen
        steps_seen += 1
        result = orig_step(action)
        if steps_seen == 2:
            step_reached.set()
            resume_env.wait(timeout=15.0)
        return result

    monkeypatch.setattr(real_env, "step", signaled_step)

    manager = LiveTrainingManager(models_dir=tmp_path)
    manager.model = prev_model
    monkeypatch.setattr(manager, "_build_env", lambda topo: real_env)

    res = manager.start_training(algo="PPO", timesteps=1024, lr=3e-4, topology_type="fattree_k4")
    assert res["status"] == "ok"
    worker = manager.active_thread
    assert worker is not None

    assert step_reached.wait(timeout=15.0), "Real GreenNetworkEnv PPO worker did not reach step 2"
    stop_res = manager.stop_training()
    assert stop_res["status"] == "ok"
    assert stop_res["state"] == STATE_STOPPING
    assert stop_res["terminated"] is False
    resume_env.set()

    worker.join(timeout=15.0)
    assert not worker.is_alive()
    assert steps_seen < 1024
    assert manager.state == STATE_IDLE
    assert manager.is_training is False
    assert manager.model is prev_model
    assert existing_model.read_bytes() == b"EXISTING_SYNTHETIC_K4"
    assert list(tmp_path.glob("*.tmp.zip")) == []

    terminals = _terminal_events(_drain_queue(manager.telemetry_queue))
    assert len(terminals) == 1
    assert terminals[0]["status"] == "CANCELLED"
    assert terminals[0]["run_id"] == res["run_id"]


def test_real_sb3_dqn_minimum_timesteps_performs_gradient_update_and_saves_zip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Real CPU-only SB3 DQN run at policy minimum (204) executes >=1 gradient update and saves valid zip."""
    min_dqn_steps = DQN_LEARNING_STARTS + DQN_TRAIN_FREQ
    assert min_dqn_steps == 204

    ppo_default = tmp_path / "ppo_green_agent.zip"
    ppo_default.write_bytes(b"DO_NOT_TOUCH_PPO_ALIAS")

    smoke_env = _MinimalStepSignalingEnv()
    manager = LiveTrainingManager(models_dir=tmp_path)
    monkeypatch.setattr(manager, "_build_env", lambda topo: smoke_env)

    res = manager.start_training(algo="DQN", timesteps=min_dqn_steps, lr=3e-4, topology_type="fattree_k4")
    assert res["status"] == "ok"
    worker = manager.active_thread
    assert worker is not None

    worker.join(timeout=20.0)
    assert not worker.is_alive(), "SB3 DQN smoke run exceeded bounded timeout"
    assert manager.state == STATE_IDLE
    assert smoke_env.closed is True
    assert manager.model is not None
    assert manager.model._n_updates >= 1

    saved_zip = tmp_path / "dqn_green_agent_fattree_k4.zip"
    assert saved_zip.is_file()
    assert zipfile.is_zipfile(saved_zip)
    assert ppo_default.read_bytes() == b"DO_NOT_TOUCH_PPO_ALIAS"
    assert list(tmp_path.glob("*.tmp.zip")) == []
    assert list(tmp_path.glob("*.bak.zip")) == []

    terminals = _terminal_events(_drain_queue(manager.telemetry_queue))
    assert len(terminals) == 1
    assert terminals[0]["status"] == "COMPLETED"
