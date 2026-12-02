"""Deterministic fixture-based regression tests for RL-01 episode sampling and Abilene data integrity.

All tests in this module use isolated miniature SNDlib Native 1.0 fixtures inside pytest
``tmp_path`` directories. They validate parser/loader/environment contracts and do NOT
constitute real 48,096-matrix SNDlib Abilene dataset validation (BLOCKER-4).
"""

from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional, Sequence
import numpy as np
import pytest

from src.data.abilene_loader import (
    AbileneCorruptedFileError,
    AbileneDataLoader,
    AbileneMissingDataError,
    AbileneValidationError,
    RealTrafficSource,
    STANDARD_ABILENE_NODES,
)
from src.env.green_network_env import GreenNetworkEnv


def _write_sndlib_matrix(
    directory: Path,
    timestamp: datetime,
    base_demand_mbps: float,
    unit: str = "MBITPERSEC",
    granularity: str = "5min",
    filename_override: Optional[str] = None,
) -> Path:
    """Create a minimal valid SNDlib Native 1.0 matrix file with all 12 Abilene nodes."""
    ts_str = timestamp.strftime("%Y%m%d-%H%M")
    fname = filename_override or f"demandMatrix-abilene-zhang-5min-{ts_str}.txt"
    filepath = directory / fname

    node_lines = "\n".join(
        f"  {node} ( {-120.0 + idx * 3.0:.2f} {35.0 + (idx % 4):.2f} )"
        for idx, node in enumerate(STANDARD_ABILENE_NODES)
    )
    demand_lines = "\n".join(
        f"  {STANDARD_ABILENE_NODES[i]}_{STANDARD_ABILENE_NODES[(i + 1) % 12]} "
        f"( {STANDARD_ABILENE_NODES[i]} {STANDARD_ABILENE_NODES[(i + 1) % 12]} ) "
        f"1 {base_demand_mbps + i * 1.5:.3f} UNLIMITED"
        for i in range(6)
    )
    content = (
        "?SNDlib native format; type: network; version: 1.0\n"
        "META (\n"
        f"  granularity = {granularity}\n"
        f"  time = {ts_str}\n"
        f"  unit = {unit}\n"
        "  origin = fixture\n"
        ")\n"
        "NODES (\n"
        f"{node_lines}\n"
        ")\n"
        "DEMANDS (\n"
        f"{demand_lines}\n"
        ")\n"
    )
    filepath.write_text(content, encoding="utf-8")
    return filepath


def _build_fixture_loader(
    tmp_path: Path,
    count: int = 40,
    gap_after_indices: Sequence[int] = (),
    gap_minutes: int = 30,
) -> AbileneDataLoader:
    """Create an isolated miniature SNDlib dataset (70/15/15 split) inside ``tmp_path``."""
    raw_dir = tmp_path / "raw_abilene"
    proc_dir = tmp_path / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)

    current_ts = datetime(2004, 3, 1, 0, 0)
    gap_set = set(gap_after_indices)
    for i in range(count):
        _write_sndlib_matrix(raw_dir, current_ts, base_demand_mbps=20.0 + i * 2.0)
        step_delta = gap_minutes if i in gap_set else 5
        current_ts += timedelta(minutes=step_delta)

    return AbileneDataLoader(
        raw_dir=str(raw_dir),
        processed_dir=str(proc_dir),
        split_ratios=(0.70, 0.15, 0.15),
        cache_size=32,
        auto_index=True,
    )


# ---------------------------------------------------------------------------
# A, B, C: Episode start diversity, seed reproducibility & RNG progression
# ---------------------------------------------------------------------------
def test_training_episode_start_diversity_and_rng_progression(tmp_path: Path):
    """A & C (RL-01). Consecutive training resets sample diverse valid starts without restarting RNG."""
    loader = _build_fixture_loader(tmp_path, count=40)
    # 70% train = 28 matrices, episode_len = 4 -> 25 valid starts [0..24]
    env = GreenNetworkEnv(
        topology_type="abilene",
        green_mode="link_level",
        traffic_source="real",
        real_traffic_loader=loader,
        real_traffic_split="train",
        max_steps_per_episode=4,
        training_mode=True,
    )

    global_state_before = np.random.get_state()[1].copy()
    starts: List[int] = []
    _, info0 = env.reset(seed=12345)
    starts.append(int(info0["real_window_start"]))
    for _ in range(11):
        _, info = env.reset()
        starts.append(int(info["real_window_start"]))
    global_state_after = np.random.get_state()[1]

    assert np.array_equal(global_state_before, global_state_after), "Global np.random must not be mutated"
    assert len(set(starts)) >= 5, f"Expected diverse training starts, got {starts}"
    assert all(0 <= s <= 24 for s in starts)
    assert any(s != 0 for s in starts)


def test_seed_reproducibility_across_independent_envs(tmp_path: Path):
    """B (RL-01). Identical seed and configuration reproduce the exact same episode sequence."""
    loader = _build_fixture_loader(tmp_path, count=40)

    def collect_sequence(seed: int) -> List[tuple]:
        env = GreenNetworkEnv(
            topology_type="abilene",
            green_mode="link_level",
            traffic_source="real",
            real_traffic_loader=loader,
            real_traffic_split="train",
            max_steps_per_episode=4,
            training_mode=True,
        )
        seq = []
        _, info = env.reset(seed=seed)
        _, _, _, _, step_info = env.step(7)
        seq.append((info["real_window_start"], step_info["real_timestamp"], step_info["total_demand_mbps"]))
        for _ in range(5):
            _, info = env.reset()
            _, _, _, _, step_info = env.step(7)
            seq.append((info["real_window_start"], step_info["real_timestamp"], step_info["total_demand_mbps"]))
        return seq

    seq_a = collect_sequence(seed=777)
    seq_b = collect_sequence(seed=777)
    seq_c = collect_sequence(seed=778)

    assert seq_a == seq_b
    assert seq_a != seq_c


# ---------------------------------------------------------------------------
# D, E, F, G: Split isolation, boundaries, invalid lengths & eval windows
# ---------------------------------------------------------------------------
def test_chronological_split_isolation_and_no_leakage(tmp_path: Path):
    """D. Train, val, and test splits have disjoint indices and strictly ordered timestamps."""
    loader = _build_fixture_loader(tmp_path, count=40)
    ranges = loader.get_split_ranges()
    assert ranges["train"]["count"] == 28
    assert ranges["val"]["count"] == 6
    assert ranges["test"]["count"] == 6
    assert ranges["train"]["end_index"] < ranges["val"]["start_index"]
    assert ranges["val"]["end_index"] < ranges["test"]["start_index"]
    assert ranges["train"]["end_time"] < ranges["val"]["start_time"]
    assert ranges["val"]["end_time"] < ranges["test"]["start_time"]

    val_timestamps = {loader.manifest[i]["timestamp_str"] for i in loader._split_indices["val"]}
    test_timestamps = {loader.manifest[i]["timestamp_str"] for i in loader._split_indices["test"]}

    train_env = GreenNetworkEnv(
        topology_type="abilene",
        green_mode="link_level",
        traffic_source="real",
        real_traffic_loader=loader,
        real_traffic_split="train",
        max_steps_per_episode=4,
        training_mode=True,
    )
    train_env.reset(seed=99)
    for ep in range(15):
        if ep > 0:
            train_env.reset()
        for _ in range(4):
            _, _, _, trunc, step_info = train_env.step(7)
            assert step_info["real_split"] == "train"
            assert step_info["real_timestamp"] not in val_timestamps
            assert step_info["real_timestamp"] not in test_timestamps
        assert trunc is True


def test_split_boundary_windows_and_no_silent_wraparound(tmp_path: Path):
    """E. Boundary window succeeds cleanly; overflowing start or extra step fails explicitly."""
    loader = _build_fixture_loader(tmp_path, count=40)
    # val split has 6 matrices (local indices 0..5); window_length=3 -> max valid start = 3
    env = GreenNetworkEnv(
        topology_type="abilene",
        green_mode="link_level",
        traffic_source="real",
        real_traffic_loader=loader,
        real_traffic_split="val",
        real_traffic_loop=True,  # even with loop=True, episode must never silently wrap
        max_steps_per_episode=3,
        training_mode=False,
    )

    _, info = env.reset(options={"step": 3})
    assert info["real_window_start"] == 3
    assert info["real_window_end"] == 5

    for step_idx in range(3):
        _, _, term, trunc, step_info = env.step(7)
        assert step_info["real_step_index"] == 3 + step_idx
        assert term is False
        assert trunc is (step_idx == 2)

    # Stepping past the truncated window must raise instead of wrapping silently.
    with pytest.raises(AbileneMissingDataError, match="exhausted"):
        env.step(7)

    # Start index 4 with length 3 would overflow val split (size 6).
    with pytest.raises(AbileneValidationError, match="silent wrap-around is forbidden"):
        env.reset(options={"step": 4})


def test_invalid_episode_lengths_are_rejected(tmp_path: Path):
    """F. Non-positive, boolean, or split-exceeding episode lengths raise clear errors."""
    loader = _build_fixture_loader(tmp_path, count=20)
    # test split has 3 matrices
    for bad_len in (0, -5, True):
        with pytest.raises(ValueError, match="positive integer"):
            GreenNetworkEnv(
                topology_type="abilene",
                traffic_source="real",
                real_traffic_loader=loader,
                real_traffic_split="test",
                max_steps_per_episode=bad_len,  # type: ignore[arg-type]
            )

    env_too_long = GreenNetworkEnv(
        topology_type="abilene",
        traffic_source="real",
        real_traffic_loader=loader,
        real_traffic_split="test",
        max_steps_per_episode=10,
    )
    with pytest.raises(AbileneValidationError, match="exceeds available matrices"):
        env_too_long.reset()


def test_deterministic_evaluation_windows(tmp_path: Path):
    """G. Evaluation mode supports reproducible default and non-overlapping indexed windows."""
    loader = _build_fixture_loader(tmp_path, count=40)
    # test split has 6 matrices; window_length=2 -> non-overlapping starts [0, 2, 4]
    env = GreenNetworkEnv(
        topology_type="abilene",
        green_mode="link_level",
        traffic_source="real",
        real_traffic_loader=loader,
        real_traffic_split="test",
        max_steps_per_episode=2,
        training_mode=False,
    )

    _, info_default_1 = env.reset()
    _, info_default_2 = env.reset()
    assert info_default_1["real_window_start"] == 0
    assert info_default_2["real_window_start"] == 0

    starts = []
    for win_idx in range(3):
        _, info = env.reset(options={"window_index": win_idx})
        starts.append(info["real_window_start"])
    assert starts == [0, 2, 4]

    with pytest.raises(IndexError, match="window_index"):
        env.reset(options={"window_index": 3})

    with pytest.raises(ValueError, match="at most one"):
        env.reset(options={"step": 0, "window_index": 0})


# ---------------------------------------------------------------------------
# H, I, J, K: Missing dataset, no synthetic fallback, gaps/duplicates, synthetic compat
# ---------------------------------------------------------------------------
def test_missing_dataset_fails_explicitly_without_creating_processed_dir(tmp_path: Path):
    """H & I. Missing raw_dir fails explicitly and never silently falls back to synthetic traffic."""
    missing_raw = tmp_path / "does_not_exist"
    proc_dir = tmp_path / "should_not_be_created"

    loader = AbileneDataLoader(raw_dir=str(missing_raw), processed_dir=str(proc_dir), auto_index=True)
    assert loader.total_count == 0
    assert not proc_dir.exists()

    with pytest.raises(AbileneMissingDataError, match="No traffic data available"):
        GreenNetworkEnv(
            topology_type="abilene",
            traffic_source="real",
            real_traffic_loader=loader,
            real_traffic_split="train",
            max_steps_per_episode=3,
        )

    with pytest.raises(ValueError, match="Unsupported traffic_source"):
        GreenNetworkEnv(topology_type="abilene", traffic_source="invalid_mode")


def test_no_silent_synthetic_fallback_and_accurate_metadata(tmp_path: Path):
    """I. RealTrafficSource preserves Mbps/5-min metadata and raises on exhaustion."""
    loader = _build_fixture_loader(tmp_path, count=20)
    source = RealTrafficSource(loader, split="test", topology_type="abilene", start_step=loader.get_split_count("test") - 1, loop=False)

    demands = source.get_step_demands()
    assert len(demands) > 0
    info = source.get_active_info()
    assert info["traffic_source"] == "real"
    assert info["unit"] == "MBITPERSEC"
    assert info["granularity"] == "5min"
    assert info["sampling_interval_s"] == 300

    with pytest.raises(AbileneMissingDataError, match="Silent synthetic fallback is forbidden"):
        source.get_step_demands()


def test_missing_interval_and_duplicate_timestamp_and_nonfinite_handling(tmp_path: Path):
    """J. Missing intervals are excluded from contiguous windows; duplicates and NaN/Inf fail explicitly."""
    # 1. Gap after local index 3 inside train split (indices 0..3 contiguous, gap, 4..13 contiguous)
    loader_gap = _build_fixture_loader(tmp_path / "with_gap", count=20, gap_after_indices=(3,), gap_minutes=25)
    gaps = loader_gap.check_missing_intervals(expected_delta_min=5)
    assert len(gaps) == 1
    assert gaps[0]["gap_duration_minutes"] == 25

    valid_starts = loader_gap.get_valid_window_starts(split="train", window_length=3, require_contiguous=True)
    # Windows starting at 2 ([2,3,4]) and 3 ([3,4,5]) span the gap and MUST be excluded.
    assert 2 not in valid_starts
    assert 3 not in valid_starts
    assert 0 in valid_starts
    assert 4 in valid_starts

    env = GreenNetworkEnv(
        topology_type="abilene",
        green_mode="link_level",
        traffic_source="real",
        real_traffic_loader=loader_gap,
        real_traffic_split="train",
        max_steps_per_episode=3,
        training_mode=False,
    )
    with pytest.raises(AbileneValidationError, match="missing interval"):
        env.reset(options={"step": 2})

    # Direct RealTrafficSource with strict_continuity=True rejects stepping across the gap.
    strict_src = RealTrafficSource(loader_gap, split="train", start_step=3, strict_continuity=True)
    strict_src.get_step_demands()  # index 3 OK
    with pytest.raises(AbileneValidationError, match="Non-contiguous"):
        strict_src.get_step_demands()  # index 4 crosses 25-min gap

    # 2. Duplicate timestamps in raw directory must be rejected.
    dup_raw = tmp_path / "dup_raw"
    dup_raw.mkdir(parents=True)
    ts = datetime(2004, 3, 1, 0, 0)
    _write_sndlib_matrix(dup_raw, ts, 10.0, filename_override="demandMatrix-a-20040301-0000.txt")
    _write_sndlib_matrix(dup_raw, ts, 12.0, filename_override="demandMatrix-b-20040301-0000.txt")
    with pytest.raises(AbileneValidationError, match="Duplicate timestamp"):
        AbileneDataLoader(raw_dir=str(dup_raw), processed_dir=str(tmp_path / "dup_proc"), auto_index=True)

    # 3. Non-finite demand values (NaN/Inf) must raise AbileneCorruptedFileError.
    nan_file = tmp_path / "nan_matrix.txt"
    nan_file.write_text(
        "META (\n  granularity = 5min\n  time = 20040301-0000\n  unit = MBITPERSEC\n)\n"
        "NODES (\n  ATLAng ( -85.5 34.5 )\n  CHINng ( -87.6 41.8 )\n)\n"
        "DEMANDS (\n  ATLAng_CHINng ( ATLAng CHINng ) 1 nan UNLIMITED\n)\n",
        encoding="utf-8",
    )
    with pytest.raises(AbileneCorruptedFileError, match="Non-finite demand value"):
        AbileneDataLoader.parse_file(str(nan_file))


def test_synthetic_traffic_mode_remains_backward_compatible():
    """K. Synthetic training and evaluation reset/step contracts remain unchanged."""
    env_a = GreenNetworkEnv(topology_type="fattree_k4", max_steps_per_episode=5, training_mode=True)
    env_b = GreenNetworkEnv(topology_type="fattree_k4", max_steps_per_episode=5, training_mode=True)

    obs_a, info_a = env_a.reset(seed=42)
    obs_b, info_b = env_b.reset(seed=42)
    assert info_a["traffic_source"] == "synthetic"
    assert np.array_equal(obs_a, obs_b)

    step_a = env_a.step(7)
    step_b = env_b.step(7)
    assert step_a[4]["total_demand_mbps"] == step_b[4]["total_demand_mbps"]
    assert step_a[4]["traffic_source"] == "synthetic"


# ---------------------------------------------------------------------------
# REV03-C1..C4: Manifest invalidation, META.time integrity, no fallback, 200-step eval
# ---------------------------------------------------------------------------
def test_manifest_invalidation_on_added_removed_and_modified_raw_files(tmp_path: Path):
    """REV03-C1. Adding, removing, or modifying raw files invalidates and atomically rebuilds manifest."""
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "proc"
    raw_dir.mkdir(parents=True)

    t0 = datetime(2004, 3, 1, 0, 0)
    for i in range(10):
        _write_sndlib_matrix(raw_dir, t0 + timedelta(minutes=5 * i), base_demand_mbps=10.0 + i)

    loader_initial = AbileneDataLoader(raw_dir=str(raw_dir), processed_dir=str(proc_dir))
    assert loader_initial.total_count == 10
    assert list(proc_dir.glob("*.tmp")) == []

    # 1. Add 5 new raw files -> must rebuild and report 15 (not stale 10).
    for i in range(10, 15):
        _write_sndlib_matrix(raw_dir, t0 + timedelta(minutes=5 * i), base_demand_mbps=10.0 + i)
    loader_added = AbileneDataLoader(raw_dir=str(raw_dir), processed_dir=str(proc_dir))
    assert loader_added.total_count == 15

    # 2. Remove file at index 5 -> must rebuild and report 14.
    sorted_files = sorted(raw_dir.glob("*.txt"))
    sorted_files[5].unlink()
    loader_removed = AbileneDataLoader(raw_dir=str(raw_dir), processed_dir=str(proc_dir))
    assert loader_removed.total_count == 14

    # 3. Modify file 0 demand payload -> must rebuild with updated stat and parse new demand.
    before_mbps = loader_removed.get_matrix_by_index(0).total_demand_mbps
    _write_sndlib_matrix(raw_dir, t0, base_demand_mbps=250.0)
    loader_modified = AbileneDataLoader(raw_dir=str(raw_dir), processed_dir=str(proc_dir))
    after_mbps = loader_modified.get_matrix_by_index(0).total_demand_mbps
    assert after_mbps > before_mbps + 500.0
    assert list(proc_dir.glob("*.tmp")) == []


def test_manifest_invalidation_on_split_ratios_root_change_corrupted_cache_and_raw_errors(tmp_path: Path):
    """REV03-C1. Split ratios, dataset root, and corrupt caches invalidate safely without masking raw errors."""
    raw_a = tmp_path / "raw_a"
    raw_b = tmp_path / "raw_b"
    shared_proc = tmp_path / "shared_proc"
    raw_a.mkdir()
    raw_b.mkdir()

    t0 = datetime(2004, 3, 1, 0, 0)
    for i in range(12):
        _write_sndlib_matrix(raw_a, t0 + timedelta(minutes=5 * i), base_demand_mbps=15.0 + i)
    for i in range(8):
        _write_sndlib_matrix(raw_b, t0 + timedelta(minutes=5 * i), base_demand_mbps=30.0 + i)

    loader_70 = AbileneDataLoader(raw_dir=str(raw_a), processed_dir=str(shared_proc), split_ratios=(0.70, 0.15, 0.15))
    assert loader_70.get_split_count("train") == 8  # int(12 * 0.70)

    # 1. Changed split_ratios invalidates cached manifest.
    loader_50 = AbileneDataLoader(raw_dir=str(raw_a), processed_dir=str(shared_proc), split_ratios=(0.50, 0.25, 0.25))
    assert loader_50.get_split_count("train") == 6
    assert loader_50.get_split_count("val") == 3
    assert loader_50.get_split_count("test") == 3

    # 2. Different dataset root sharing processed_dir invalidates cached manifest.
    loader_b = AbileneDataLoader(raw_dir=str(raw_b), processed_dir=str(shared_proc), split_ratios=(0.50, 0.25, 0.25))
    assert loader_b.total_count == 8
    assert loader_b.get_split_count("train") == 4

    # 3. Corrupted JSON and legacy/invalid-schema manifest rebuild cleanly from valid raw_b.
    manifest_path = shared_proc / "abilene_manifest.json"
    manifest_path.write_text("{{{corrupted_json", encoding="utf-8")
    rebuilt_1 = AbileneDataLoader(raw_dir=str(raw_b), processed_dir=str(shared_proc))
    assert rebuilt_1.total_count == 8

    manifest_path.write_text('[{"index": 0, "split": "train", "filename": "x.txt", "timestamp_str": "BAD"}]', encoding="utf-8")
    rebuilt_2 = AbileneDataLoader(raw_dir=str(raw_b), processed_dir=str(shared_proc))
    assert rebuilt_2.total_count == 8

    # 4. Genuine raw dataset error (duplicate timestamp added to raw_b) still raises explicitly.
    _write_sndlib_matrix(raw_b, t0, base_demand_mbps=99.0, filename_override="demandMatrix-dup-20040301-0000.txt")
    with pytest.raises(AbileneValidationError, match="Duplicate timestamp"):
        AbileneDataLoader(raw_dir=str(raw_b), processed_dir=str(shared_proc))


def test_timestamp_mismatch_between_filename_and_meta_time_rejected_before_lru(tmp_path: Path):
    """REV03-C2. Mismatched filename timestamp vs parsed META.time raises AbileneValidationError and stays uncached."""
    raw_dir = tmp_path / "raw_mismatch"
    proc_dir = tmp_path / "proc_mismatch"
    raw_dir.mkdir()

    # Filename claims 20040301-0000, but internal META.time is 20040301-0005.
    _write_sndlib_matrix(
        raw_dir,
        timestamp=datetime(2004, 3, 1, 0, 5),
        base_demand_mbps=20.0,
        filename_override="demandMatrix-abilene-zhang-5min-20040301-0000.txt",
    )
    _write_sndlib_matrix(
        raw_dir,
        timestamp=datetime(2004, 3, 1, 0, 10),
        base_demand_mbps=25.0,
    )

    loader = AbileneDataLoader(raw_dir=str(raw_dir), processed_dir=str(proc_dir))
    with pytest.raises(AbileneValidationError, match="Timestamp mismatch"):
        loader.get_matrix_by_index(0)
    assert 0 not in loader._lru_cache


def test_missing_raw_file_never_falls_back_to_other_directories(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """REV03-C3. Deleting a file from authoritative raw_dir raises AbileneMissingDataError even if decoy exists."""
    monkeypatch.chdir(tmp_path)
    decoy_dir = tmp_path / "data" / "directed-abilene-zhang-5min-over-6months-ALL-native"
    decoy_dir.mkdir(parents=True)
    auth_raw = tmp_path / "authoritative_raw"
    auth_raw.mkdir()

    t0 = datetime(2004, 3, 1, 0, 0)
    auth_file = _write_sndlib_matrix(auth_raw, t0, base_demand_mbps=15.0)
    _write_sndlib_matrix(auth_raw, t0 + timedelta(minutes=5), base_demand_mbps=18.0)
    # Place identically named decoy file in default candidate directory.
    _write_sndlib_matrix(decoy_dir, t0, base_demand_mbps=999.0)

    loader = AbileneDataLoader(raw_dir=str(auth_raw), processed_dir=str(tmp_path / "proc"))
    auth_file.unlink()

    with pytest.raises(AbileneMissingDataError, match="missing from authoritative dataset root"):
        loader.get_matrix_by_index(0)


def test_lru_cache_fails_fast_when_active_snapshot_file_modified_or_deleted(tmp_path: Path):
    """REV03-C2. In-memory LRU cache never returns stale matrices after underlying raw files change or vanish."""
    raw_dir = tmp_path / "raw_lru"
    proc_dir = tmp_path / "proc_lru"
    raw_dir.mkdir()

    t0 = datetime(2004, 3, 1, 0, 0)
    f0 = _write_sndlib_matrix(raw_dir, t0, base_demand_mbps=20.0)
    f1 = _write_sndlib_matrix(raw_dir, t0 + timedelta(minutes=5), base_demand_mbps=25.0)

    loader = AbileneDataLoader(raw_dir=str(raw_dir), processed_dir=str(proc_dir))
    _ = loader.get_matrix_by_index(0)
    _ = loader.get_matrix_by_index(1)
    assert 0 in loader._lru_cache and 1 in loader._lru_cache

    # Modify f0 in place with different byte length -> next access must evict LRU entry and fail fast.
    _write_sndlib_matrix(raw_dir, t0, base_demand_mbps=1234.567)
    with pytest.raises(AbileneValidationError, match="Active dataset snapshot changed"):
        loader.get_matrix_by_index(0)
    assert 0 not in loader._lru_cache

    # Delete f1 -> next access must evict LRU entry and raise AbileneMissingDataError.
    f1.unlink()
    with pytest.raises(AbileneMissingDataError, match="missing from authoritative dataset root"):
        loader.get_matrix_by_index(1)
    assert 1 not in loader._lru_cache
    assert not f0.name.endswith(".tmp")


def test_multi_traffic_validation_200_step_window_executes_full_200_steps(tmp_path: Path):
    """REV03-C4. Validation helper configures max_steps_per_episode=200 and executes all 200 steps."""
    from scripts.evaluate_multi_traffic_validation import create_validation_env, evaluate_window
    from src.agents.baselines import OSPFBaselineAgent

    raw_dir = tmp_path / "raw_eval200"
    proc_dir = tmp_path / "proc_eval200"
    raw_dir.mkdir()

    t0 = datetime(2004, 3, 1, 0, 0)
    # 260 matrices with (0.10, 0.80, 0.10) gives 208 contiguous matrices in 'val' split.
    for i in range(260):
        _write_sndlib_matrix(raw_dir, t0 + timedelta(minutes=5 * i), base_demand_mbps=30.0 + (i % 10))

    loader = AbileneDataLoader(
        raw_dir=str(raw_dir),
        processed_dir=str(proc_dir),
        split_ratios=(0.10, 0.80, 0.10),
    )
    assert loader.get_split_count("val") == 208

    env = create_validation_env(loader=loader, link_capacity_mbps=2500.0, episode_steps=200)
    assert env.max_steps_per_episode == 200
    ospf_agent = OSPFBaselineAgent(env=env)

    metrics = evaluate_window(env, ospf_agent, steps=200, start_step=0)
    assert metrics["steps"] == 200
    assert metrics["total_energy_kwh"] > 0.0

    # Undersized environment must be rejected explicitly rather than silently truncating at 150.
    undersized_env = create_validation_env(loader=loader, link_capacity_mbps=2500.0, episode_steps=150)
    with pytest.raises(ValueError, match="smaller than requested evaluation window"):
        evaluate_window(undersized_env, ospf_agent, steps=200, start_step=0)
