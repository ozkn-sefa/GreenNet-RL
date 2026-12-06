"""
Hybrid Datacenter Traffic Data Loader & Leakage-Free Split Manager.

Provides safe, bounded, schema-validated ingestion for:
  1. Empirical flow-size CDF distributions from ``empirical-traffic-gen-master``
     (``DCTCP_CDF`` Web Search, ``VL2_CDF`` Data Mining, ``FB_CDF`` Facebook/Hadoop).
  2. Real production cluster temporal load, burst, and tenant/container affinity traces
     from ``clusterdata-master`` (Alibaba PAI GPU 100K job trace, GenAI QPS trace,
     and LoRA request arrival trace).
  3. Leakage-free chronological Train / Validation / Test splitting with embargo gaps
     and mutually exclusive seed ranges.

All local dataset directories are treated strictly read-only.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import math
from pathlib import Path
import tarfile
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np


# --------------------------------------------------------------------------- #
# Exceptions
# --------------------------------------------------------------------------- #


class DCTrafficDataError(Exception):
    """Base exception for datacenter empirical/trace traffic data errors."""


class EmpiricalCDFError(DCTrafficDataError):
    """Raised when an empirical flow-size CDF file is malformed or invalid."""


class ClusterTraceError(DCTrafficDataError):
    """Raised when a cluster temporal trace is missing, unreadable, or invalid."""


class SplitLeakageError(DCTrafficDataError):
    """Raised when split boundaries or seed ranges overlap or are violated."""


# --------------------------------------------------------------------------- #
# Leakage-Free Seed Ranges (aligned with GreenNetworkEnv.TRAIN_SEED_LIMIT)
# --------------------------------------------------------------------------- #

VALID_SPLITS: Tuple[str, ...] = ("train", "val", "test")

SEED_RANGES: Dict[str, Tuple[int, int]] = {
    "train": (0, 50_000),
    "val": (60_000, 70_000),
    "test": (70_000, 80_000),
}


def validate_split_name(split: str) -> str:
    """Normalizes and validates a dataset split name."""
    norm = str(split).strip().lower()
    if norm not in VALID_SPLITS:
        raise SplitLeakageError(
            f"Invalid split '{split}'. Expected one of {VALID_SPLITS}."
        )
    return norm


def validate_seed_for_split(seed: int, split: str) -> int:
    """Ensures ``seed`` lies strictly within the exclusive seed range for ``split``."""
    norm_split = validate_split_name(split)
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise SplitLeakageError(f"Seed must be an integer, got {seed!r}.")
    seed_int = int(seed)
    lo, hi = SEED_RANGES[norm_split]
    if not (lo <= seed_int < hi):
        raise SplitLeakageError(
            f"Seed {seed_int} is outside the exclusive '{norm_split}' seed range [{lo}, {hi})."
        )
    return seed_int


def derive_split_seed(split: str, episode_index: int) -> int:
    """Deterministically maps a non-negative episode index into ``split``'s exclusive seed range."""
    norm_split = validate_split_name(split)
    if isinstance(episode_index, bool) or not isinstance(episode_index, (int, np.integer)) or int(episode_index) < 0:
        raise SplitLeakageError(f"episode_index must be a non-negative integer, got {episode_index!r}.")
    lo, hi = SEED_RANGES[norm_split]
    seed_int = lo + int(episode_index)
    if seed_int >= hi:
        raise SplitLeakageError(
            f"episode_index={episode_index} exceeds capacity of '{norm_split}' seed range [{lo}, {hi})."
        )
    return seed_int


# --------------------------------------------------------------------------- #
# Path Resolution Helper
# --------------------------------------------------------------------------- #


def resolve_dataset_root(root_dir: Union[str, Path], marker_names: Sequence[str] = ()) -> Path:
    """Resolves a dataset root directory, transparently handling nested GitHub-ZIP folders.

    For example, if ``C:/.../empirical-traffic-gen-master`` contains a single nested
    ``empirical-traffic-gen-master/`` directory holding the actual files, this returns
    the inner directory without modifying anything on disk.
    """
    base = Path(root_dir)
    if not base.exists() or not base.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {base}")

    if marker_names and any((base / m).exists() for m in marker_names):
        return base

    nested_same = base / base.name
    if nested_same.is_dir():
        if not marker_names or any((nested_same / m).exists() for m in marker_names):
            return nested_same

    return base


# --------------------------------------------------------------------------- #
# Empirical Flow-Size CDFs (empirical-traffic-gen-master)
# --------------------------------------------------------------------------- #

EMPIRICAL_CDF_FILENAMES: Dict[str, str] = {
    "dctcp": "DCTCP_CDF",
    "dctcp_web_search": "DCTCP_CDF",
    "web_search": "DCTCP_CDF",
    "vl2": "VL2_CDF",
    "vl2_data_mining": "VL2_CDF",
    "data_mining": "VL2_CDF",
    "fb": "FB_CDF",
    "fb_hadoop": "FB_CDF",
    "fb_web": "FB_CDF",
}

# Built-in exact tables mirroring DCTCP_CDF, VL2_CDF, and FB_CDF.
# Used ONLY when explicitly opted in via allow_fallback=True (never silently on direct file loads).
_BUILTIN_CDF_TABLES: Dict[str, Tuple[Tuple[float, float], ...]] = {
    "DCTCP_CDF": (
        (0.0, 0.0),
        (10_000.0, 0.15),
        (20_000.0, 0.20),
        (30_000.0, 0.30),
        (50_000.0, 0.40),
        (80_000.0, 0.53),
        (200_000.0, 0.60),
        (1_000_000.0, 0.70),
        (2_000_000.0, 0.80),
        (5_000_000.0, 0.90),
        (10_000_000.0, 0.97),
        (30_000_000.0, 1.0),
    ),
    "VL2_CDF": (
        (0.0, 0.0),
        (180.0, 0.10),
        (216.0, 0.20),
        (560.0, 0.30),
        (900.0, 0.40),
        (1_100.0, 0.50),
        (1_870.0, 0.60),
        (3_160.0, 0.70),
        (10_000.0, 0.80),
        (400_000.0, 0.90),
        (3_160_000.0, 0.95),
        (100_000_000.0, 0.98),
        (1_000_000_000.0, 1.0),
    ),
    "FB_CDF": (
        (0.0, 0.0),
        (3.0, 0.28),
        (10.0, 0.32),
        (12.0, 0.44),
        (75.0, 0.50),
        (250.0, 0.75),
        (350.0, 0.90),
        (1_000.0, 0.965),
        (2_515.0, 0.98),
        (6_326.0, 0.99),
        (10_032.0, 0.995),
        (15_910.0, 0.997),
        (23_009.0, 0.9992),
        (24_094.0, 0.9996),
        (25_000.0, 0.9999),
        (100_000.0, 0.99999),
        (1_000_000.0, 1.0),
    ),
}


@dataclass(frozen=True)
class EmpiricalFlowCDF:
    """Validated empirical flow-size CDF supporting piecewise-linear inverse transform sampling."""

    name: str
    values_bytes: np.ndarray
    cdf_probs: np.ndarray
    source_path: Optional[str] = None
    source_kind: str = "file"  # "file" or "builtin_fallback"

    def __post_init__(self) -> None:
        vals = np.asarray(self.values_bytes, dtype=np.float64)
        probs = np.asarray(self.cdf_probs, dtype=np.float64)
        if vals.ndim != 1 or probs.ndim != 1 or len(vals) != len(probs):
            raise EmpiricalCDFError(f"CDF '{self.name}' arrays must be 1D with equal length.")
        if len(vals) < 2:
            raise EmpiricalCDFError(f"CDF '{self.name}' must have at least 2 points, got {len(vals)}.")
        if not np.all(np.isfinite(vals)) or not np.all(np.isfinite(probs)):
            raise EmpiricalCDFError(f"CDF '{self.name}' contains non-finite values.")
        if np.any(vals < 0.0):
            raise EmpiricalCDFError(f"CDF '{self.name}' contains negative flow sizes.")
        if np.any(probs < 0.0) or np.any(probs > 1.0 + 1e-9):
            raise EmpiricalCDFError(f"CDF '{self.name}' probabilities must lie in [0, 1].")
        if np.any(np.diff(vals) < 0.0):
            raise EmpiricalCDFError(f"CDF '{self.name}' flow sizes must be non-decreasing.")
        if np.any(np.diff(probs) < -1e-12):
            raise EmpiricalCDFError(f"CDF '{self.name}' probabilities must be non-decreasing.")
        if probs[-1] < 0.999:
            raise EmpiricalCDFError(
                f"CDF '{self.name}' appears truncated: final probability is {probs[-1]:.6f} (< 0.999)."
            )
        # Freeze read-only copies
        vals_ro = vals.copy()
        probs_ro = np.clip(probs.copy(), 0.0, 1.0)
        probs_ro[-1] = 1.0
        vals_ro.setflags(write=False)
        probs_ro.setflags(write=False)
        object.__setattr__(self, "values_bytes", vals_ro)
        object.__setattr__(self, "cdf_probs", probs_ro)

    @property
    def min_bytes(self) -> float:
        return float(self.values_bytes[0])

    @property
    def max_bytes(self) -> float:
        return float(self.values_bytes[-1])

    @property
    def mean_bytes(self) -> float:
        """Expected value matching ``EmpiricalRandomVariable::avg()`` in ``ranvar.cpp``."""
        avg = 0.0
        for i in range(len(self.values_bytes)):
            if i == 0:
                val = self.values_bytes[0] * 0.5
                prob = self.cdf_probs[0]
            else:
                val = 0.5 * (self.values_bytes[i - 1] + self.values_bytes[i])
                prob = self.cdf_probs[i] - self.cdf_probs[i - 1]
            avg += float(val * prob)
        return avg

    def inverse_cdf(self, u: Union[float, np.ndarray]) -> np.ndarray:
        """Evaluates piecewise-linear inverse CDF matching ``ranvar.cpp`` interpolation."""
        u_arr = np.asarray(u, dtype=np.float64)
        u_clipped = np.clip(u_arr, 0.0, 1.0)
        return np.interp(u_clipped, self.cdf_probs, self.values_bytes)

    def sample_bytes(
        self,
        rng: Union[np.random.RandomState, np.random.Generator],
        size: int = 1,
    ) -> np.ndarray:
        """Draws ``size`` flow sizes in bytes using the caller's isolated RNG."""
        if size < 1:
            raise ValueError(f"size must be >= 1, got {size}.")
        if isinstance(rng, np.random.Generator):
            u = rng.random(size=size)
        elif isinstance(rng, np.random.RandomState):
            u = rng.rand(size)
        else:
            raise TypeError(
                f"rng must be np.random.RandomState or np.random.Generator, got {type(rng).__name__}."
            )
        return self.inverse_cdf(u)


def load_empirical_cdf(path: Union[str, Path], name: Optional[str] = None) -> EmpiricalFlowCDF:
    """Strictly parses an empirical CDF file in 2-column ``<bytes> <cdf>`` or 3-column ``<bytes> <count> <cdf>`` format."""
    cdf_path = Path(path)
    if not cdf_path.exists() or not cdf_path.is_file():
        raise FileNotFoundError(f"Empirical CDF file not found: {cdf_path}")

    values: List[float] = []
    probs: List[float] = []
    with cdf_path.open("r", encoding="utf-8", errors="strict") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            if len(parts) == 2:
                val_str, prob_str = parts[0], parts[1]
            elif len(parts) == 3:
                val_str, prob_str = parts[0], parts[2]
            else:
                raise EmpiricalCDFError(
                    f"{cdf_path}:{line_no}: expected 2 or 3 whitespace-separated columns, got {len(parts)}."
                )
            try:
                val = float(val_str)
                prob = float(prob_str)
            except ValueError as exc:
                raise EmpiricalCDFError(
                    f"{cdf_path}:{line_no}: non-numeric entry '{stripped}'."
                ) from exc
            values.append(val)
            probs.append(prob)

    if not values:
        raise EmpiricalCDFError(f"Empirical CDF file is empty: {cdf_path}")

    return EmpiricalFlowCDF(
        name=name or cdf_path.name,
        values_bytes=np.asarray(values, dtype=np.float64),
        cdf_probs=np.asarray(probs, dtype=np.float64),
        source_path=str(cdf_path),
        source_kind="file",
    )


def get_builtin_empirical_cdf(profile_or_filename: str) -> EmpiricalFlowCDF:
    """Returns a deterministic built-in empirical CDF table for offline/CI fallback."""
    key = str(profile_or_filename).strip()
    canonical = EMPIRICAL_CDF_FILENAMES.get(key.lower(), key)
    if canonical not in _BUILTIN_CDF_TABLES:
        raise EmpiricalCDFError(
            f"Unknown empirical CDF '{profile_or_filename}'. "
            f"Available: {sorted(_BUILTIN_CDF_TABLES.keys())}."
        )
    table = _BUILTIN_CDF_TABLES[canonical]
    vals = np.asarray([row[0] for row in table], dtype=np.float64)
    probs = np.asarray([row[1] for row in table], dtype=np.float64)
    return EmpiricalFlowCDF(
        name=canonical,
        values_bytes=vals,
        cdf_probs=probs,
        source_path=None,
        source_kind="builtin_fallback",
    )


def discover_empirical_cdfs(root_dir: Union[str, Path]) -> Dict[str, EmpiricalFlowCDF]:
    """Discovers and loads all valid empirical CDF files from ``empirical-traffic-gen-master``."""
    resolved = resolve_dataset_root(root_dir, marker_names=("DCTCP_CDF", "VL2_CDF", "FB_CDF"))
    discovered: Dict[str, EmpiricalFlowCDF] = {}
    for filename in ("DCTCP_CDF", "VL2_CDF", "FB_CDF"):
        candidate = resolved / filename
        if candidate.is_file():
            discovered[filename] = load_empirical_cdf(candidate, name=filename)
    return discovered


def resolve_empirical_cdf(
    profile: str,
    root_dir: Optional[Union[str, Path]] = None,
    allow_fallback: bool = False,
) -> EmpiricalFlowCDF:
    """Resolves an empirical CDF by profile name, optionally falling back to built-in tables."""
    canonical = EMPIRICAL_CDF_FILENAMES.get(str(profile).strip().lower())
    if canonical is None:
        raise EmpiricalCDFError(
            f"Unsupported empirical profile '{profile}'. "
            f"Supported aliases: {sorted(EMPIRICAL_CDF_FILENAMES.keys())}."
        )

    if root_dir is not None:
        try:
            resolved = resolve_dataset_root(root_dir, marker_names=(canonical, "DCTCP_CDF"))
            candidate = resolved / canonical
            if candidate.is_file():
                return load_empirical_cdf(candidate, name=canonical)
        except FileNotFoundError:
            if not allow_fallback:
                raise

    if allow_fallback:
        return get_builtin_empirical_cdf(canonical)

    raise FileNotFoundError(
        f"Empirical CDF '{canonical}' not found under {root_dir!r} and allow_fallback=False."
    )


# --------------------------------------------------------------------------- #
# Cluster Temporal Traces (clusterdata-master)
# --------------------------------------------------------------------------- #

CLUSTER_TRACE_RELPATHS: Dict[str, str] = {
    "pai_jobs": "cluster-trace-gpu-v2020/simulator/traces/pai/pai_job_no_estimate_100K.csv",
    "genai_qps": "cluster-trace-v2026-GenAI/qps.tar.gz",
    "lora_requests": "cluster-trace-v2026-GenAI/lora_request_trace.csv",
}


@dataclass(frozen=True)
class ClusterTemporalTrace:
    """Normalized chronological cluster load/burst trace extracted via bounded streaming."""

    trace_kind: str
    source_path: str
    bucket_seconds: int
    timestamps_s: np.ndarray        # monotonic bin start timestamps (seconds)
    raw_load: np.ndarray            # raw per-bucket intensity (e.g. job-instances or QPS)
    load_factors: np.ndarray        # calibrated diurnal/load multiplier in [0.25, 2.20]
    burst_flags: np.ndarray         # boolean burst indicator per bucket
    entity_weights: Dict[str, float] = field(default_factory=dict)
    rows_scanned: int = 0
    rows_skipped: int = 0

    def __post_init__(self) -> None:
        ts = np.asarray(self.timestamps_s, dtype=np.float64)
        raw = np.asarray(self.raw_load, dtype=np.float64)
        lf = np.asarray(self.load_factors, dtype=np.float64)
        bf = np.asarray(self.burst_flags, dtype=bool)
        if not (len(ts) == len(raw) == len(lf) == len(bf)):
            raise ClusterTraceError("Temporal trace arrays must have equal length.")
        if len(ts) < 10:
            raise ClusterTraceError(f"Temporal trace '{self.trace_kind}' has too few bins ({len(ts)} < 10).")
        if not (np.all(np.isfinite(ts)) and np.all(np.isfinite(raw)) and np.all(np.isfinite(lf))):
            raise ClusterTraceError(f"Temporal trace '{self.trace_kind}' contains non-finite values.")
        if np.any(np.diff(ts) <= 0.0):
            raise ClusterTraceError(f"Temporal trace '{self.trace_kind}' timestamps must be strictly increasing.")

        for arr_name, arr in (
            ("timestamps_s", ts.copy()),
            ("raw_load", raw.copy()),
            ("load_factors", lf.copy()),
            ("burst_flags", bf.copy()),
        ):
            arr.setflags(write=False)
            object.__setattr__(self, arr_name, arr)

    @property
    def length(self) -> int:
        return int(len(self.timestamps_s))

    def map_entity_weights_to_hosts(self, hosts: Sequence[str]) -> Dict[str, float]:
        """Deterministically maps trace tenant/container activity weights onto topology hosts.

        Uses SHA-256 hashing so the mapping is 100% reproducible across Python processes
        and independent of ``PYTHONHASHSEED``.
        """
        if not hosts:
            return {}
        n_hosts = len(hosts)
        accum = np.ones(n_hosts, dtype=np.float64) * 0.25  # small floor so every host stays active
        for entity_id, weight in self.entity_weights.items():
            if not math.isfinite(weight) or weight <= 0.0:
                continue
            digest = hashlib.sha256(str(entity_id).encode("utf-8")).digest()
            slot = int.from_bytes(digest[:8], "big") % n_hosts
            accum[slot] += float(weight)
        total = float(np.sum(accum))
        if total <= 0.0:
            return {h: 1.0 / n_hosts for h in hosts}
        return {h: float(accum[i] / total) for i, h in enumerate(hosts)}


def _normalize_load_series(
    raw_load: np.ndarray,
    min_factor: float = 0.25,
    max_factor: float = 2.20,
    burst_percentile: float = 95.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Calibrates raw per-bucket load into robust diurnal multipliers and burst flags."""
    arr = np.asarray(raw_load, dtype=np.float64)
    arr = np.maximum(0.0, arr)
    positive = arr[arr > 0.0]
    if len(positive) == 0:
        raise ClusterTraceError("Trace has zero positive load across all buckets.")

    # Use log1p compression for heavy-tailed arrival bursts so diurnal structure stays visible
    log_arr = np.log1p(arr)
    p10 = float(np.percentile(log_arr, 10))
    p50 = float(np.percentile(log_arr, 50))
    p95 = float(np.percentile(log_arr, 95))
    span = max(1e-6, p95 - p10)

    # Center median around ~0.85x and p95 around ~1.55x, with spikes up to max_factor
    scaled = 0.85 + 0.70 * ((log_arr - p50) / span)
    load_factors = np.clip(scaled, min_factor, max_factor)

    burst_thresh = float(np.percentile(arr, burst_percentile))
    std = float(np.std(arr))
    mean = float(np.mean(arr))
    z_thresh = mean + 2.0 * std if std > 1e-9 else float("inf")
    burst_flags = (arr >= max(burst_thresh, 1e-9)) | (arr >= z_thresh)
    return load_factors, burst_flags


def _aggregate_events_to_buckets(
    timestamps: List[float],
    weights: List[float],
    bucket_seconds: int,
    max_buckets: int = 10_000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Aggregates timestamped events into contiguous chronological buckets."""
    if not timestamps:
        raise ClusterTraceError("No valid timestamped records found in trace.")
    ts_arr = np.asarray(timestamps, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)
    t_min = float(np.min(ts_arr))
    t_max = float(np.max(ts_arr))
    n_bins = int(math.floor((t_max - t_min) / bucket_seconds)) + 1
    if n_bins > max_buckets:
        # Automatically widen bucket_seconds to stay bounded without dropping chronological span
        bucket_seconds = int(math.ceil((t_max - t_min) / max(1, max_buckets - 1)))
        n_bins = int(math.floor((t_max - t_min) / bucket_seconds)) + 1

    bin_indices = np.floor((ts_arr - t_min) / bucket_seconds).astype(np.int64)
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)
    raw = np.bincount(bin_indices, weights=w_arr, minlength=n_bins).astype(np.float64)
    bin_ts = t_min + np.arange(n_bins, dtype=np.float64) * float(bucket_seconds)
    return bin_ts, raw


def load_pai_job_trace(
    csv_path: Union[str, Path],
    bucket_seconds: int = 300,
    max_rows: int = 250_000,
    max_entities: int = 1_000,
) -> ClusterTemporalTrace:
    """Streams Alibaba PAI GPU 100K job trace into a chronological load/burst series."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"PAI job trace not found: {path}")

    timestamps: List[float] = []
    weights: List[float] = []
    entity_totals: Dict[str, float] = {}
    scanned = 0
    skipped = 0

    with path.open("r", encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh)
        required = {"submit_time", "num_inst"}
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            raise ClusterTraceError(
                f"PAI trace {path} missing required columns {sorted(required)}; got {reader.fieldnames}."
            )
        for row in reader:
            if scanned >= max_rows:
                break
            scanned += 1
            try:
                t = float(row["submit_time"])
                inst = float(row["num_inst"])
                if not (math.isfinite(t) and math.isfinite(inst)) or t < 0.0 or inst < 0.0:
                    skipped += 1
                    continue
                weight = max(1.0, inst)
            except (ValueError, TypeError, KeyError):
                skipped += 1
                continue
            timestamps.append(t)
            weights.append(weight)
            user = (row.get("user") or "").strip()
            if user and (user in entity_totals or len(entity_totals) < max_entities):
                entity_totals[user] = entity_totals.get(user, 0.0) + weight

    bin_ts, raw_load = _aggregate_events_to_buckets(timestamps, weights, bucket_seconds=bucket_seconds)
    load_factors, burst_flags = _normalize_load_series(raw_load)
    return ClusterTemporalTrace(
        trace_kind="pai_jobs",
        source_path=str(path),
        bucket_seconds=bucket_seconds,
        timestamps_s=bin_ts,
        raw_load=raw_load,
        load_factors=load_factors,
        burst_flags=burst_flags,
        entity_weights=entity_totals,
        rows_scanned=scanned,
        rows_skipped=skipped,
    )


def load_genai_qps_trace(
    archive_or_csv_path: Union[str, Path],
    bucket_seconds: int = 60,
    max_rows: int = 250_000,
    max_entities: int = 500,
) -> ClusterTemporalTrace:
    """Streams ``cluster-trace-v2026-GenAI/qps.tar.gz`` (or extracted ``qps.csv``) without disk extraction."""
    path = Path(archive_or_csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"GenAI QPS trace not found: {path}")

    timestamps: List[float] = []
    weights: List[float] = []
    entity_totals: Dict[str, float] = {}
    scanned = 0
    skipped = 0

    def _consume_lines(line_iter: Iterable[str]) -> None:
        nonlocal scanned, skipped
        reader = csv.DictReader(line_iter)
        required = {"timestamp_anon", "value"}
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            raise ClusterTraceError(
                f"GenAI QPS trace {path} missing required columns {sorted(required)}; got {reader.fieldnames}."
            )
        for row in reader:
            if scanned >= max_rows:
                break
            scanned += 1
            try:
                t = float(row["timestamp_anon"])
                val = float(row["value"])
                if not (math.isfinite(t) and math.isfinite(val)) or val < 0.0:
                    skipped += 1
                    continue
            except (ValueError, TypeError, KeyError):
                skipped += 1
                continue
            timestamps.append(t)
            weights.append(val)
            ip = (row.get("container_ip") or "").strip()
            if ip and (ip in entity_totals or len(entity_totals) < max_entities):
                entity_totals[ip] = entity_totals.get(ip, 0.0) + val

    if path.name.endswith(".tar.gz") or path.name.endswith(".tgz"):
        with tarfile.open(path, "r:gz") as tf:
            csv_members = [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".csv")]
            if not csv_members:
                raise ClusterTraceError(f"No .csv member found inside archive: {path}")
            extracted = tf.extractfile(csv_members[0])
            if extracted is None:
                raise ClusterTraceError(f"Failed to stream {csv_members[0].name} from {path}")
            _consume_lines(line.decode("utf-8", errors="replace") for line in extracted)
    else:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            _consume_lines(fh)

    bin_ts, raw_load = _aggregate_events_to_buckets(timestamps, weights, bucket_seconds=bucket_seconds)
    load_factors, burst_flags = _normalize_load_series(raw_load)
    return ClusterTemporalTrace(
        trace_kind="genai_qps",
        source_path=str(path),
        bucket_seconds=bucket_seconds,
        timestamps_s=bin_ts,
        raw_load=raw_load,
        load_factors=load_factors,
        burst_flags=burst_flags,
        entity_weights=entity_totals,
        rows_scanned=scanned,
        rows_skipped=skipped,
    )


def load_lora_request_trace(
    csv_path: Union[str, Path],
    bucket_seconds: int = 900,
    max_rows: int = 250_000,
    max_entities: int = 1_000,
) -> ClusterTemporalTrace:
    """Streams ``cluster-trace-v2026-GenAI/lora_request_trace.csv`` into chronological arrival buckets."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"LoRA request trace not found: {path}")

    timestamps: List[float] = []
    weights: List[float] = []
    entity_totals: Dict[str, float] = {}
    scanned = 0
    skipped = 0

    with path.open("r", encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or "gmt_create" not in reader.fieldnames:
            raise ClusterTraceError(
                f"LoRA trace {path} missing required column 'gmt_create'; got {reader.fieldnames}."
            )
        for row in reader:
            if scanned >= max_rows:
                break
            scanned += 1
            raw_dt = (row.get("gmt_create") or "").strip()
            try:
                dt = datetime.strptime(raw_dt, "%Y-%m-%d %H:%M:%S")
                t = dt.timestamp()
            except ValueError:
                skipped += 1
                continue
            timestamps.append(t)
            weights.append(1.0)
            grp = (row.get("groupId") or "").strip()
            if grp and (grp in entity_totals or len(entity_totals) < max_entities):
                entity_totals[grp] = entity_totals.get(grp, 0.0) + 1.0

    bin_ts, raw_load = _aggregate_events_to_buckets(timestamps, weights, bucket_seconds=bucket_seconds)
    load_factors, burst_flags = _normalize_load_series(raw_load)
    return ClusterTemporalTrace(
        trace_kind="lora_requests",
        source_path=str(path),
        bucket_seconds=bucket_seconds,
        timestamps_s=bin_ts,
        raw_load=raw_load,
        load_factors=load_factors,
        burst_flags=burst_flags,
        entity_weights=entity_totals,
        rows_scanned=scanned,
        rows_skipped=skipped,
    )


def discover_cluster_traces(root_dir: Union[str, Path]) -> Dict[str, Path]:
    """Discovers available supported cluster temporal trace files under ``clusterdata-master``."""
    resolved = resolve_dataset_root(
        root_dir,
        marker_names=("cluster-trace-gpu-v2020", "cluster-trace-v2026-GenAI"),
    )
    found: Dict[str, Path] = {}
    for trace_kind, relpath in CLUSTER_TRACE_RELPATHS.items():
        candidate = resolved / Path(relpath)
        if candidate.is_file():
            found[trace_kind] = candidate
    return found


def load_cluster_temporal_trace(
    root_dir: Union[str, Path],
    trace_kind: str = "pai_jobs",
    bucket_seconds: Optional[int] = None,
    max_rows: int = 250_000,
) -> ClusterTemporalTrace:
    """Loads a named cluster temporal trace from ``clusterdata-master``."""
    kind = str(trace_kind).strip().lower()
    if kind not in CLUSTER_TRACE_RELPATHS:
        raise ClusterTraceError(
            f"Unsupported trace_kind '{trace_kind}'. Expected one of {sorted(CLUSTER_TRACE_RELPATHS.keys())}."
        )
    available = discover_cluster_traces(root_dir)
    if kind not in available:
        raise FileNotFoundError(
            f"Cluster trace '{kind}' not found under {root_dir!r}. Available: {sorted(available.keys())}."
        )
    path = available[kind]
    if kind == "pai_jobs":
        return load_pai_job_trace(path, bucket_seconds=bucket_seconds or 300, max_rows=max_rows)
    if kind == "genai_qps":
        return load_genai_qps_trace(path, bucket_seconds=bucket_seconds or 60, max_rows=max_rows)
    return load_lora_request_trace(path, bucket_seconds=bucket_seconds or 900, max_rows=max_rows)


# --------------------------------------------------------------------------- #
# Leakage-Free Chronological Train / Val / Test Split
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class TemporalTraceSplit:
    """An immutable, non-overlapping chronological slice of a ``ClusterTemporalTrace``."""

    split_name: str
    trace_kind: str
    source_path: str
    global_start_idx: int
    global_end_idx: int  # exclusive
    bucket_seconds: int
    timestamps_s: np.ndarray
    load_factors: np.ndarray
    burst_flags: np.ndarray
    entity_weights: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        norm = validate_split_name(self.split_name)
        object.__setattr__(self, "split_name", norm)
        if self.global_start_idx < 0 or self.global_end_idx <= self.global_start_idx:
            raise SplitLeakageError(
                f"Invalid slice bounds [{self.global_start_idx}, {self.global_end_idx}) for split '{norm}'."
            )
        expected_len = self.global_end_idx - self.global_start_idx
        if len(self.load_factors) != expected_len or len(self.burst_flags) != expected_len:
            raise SplitLeakageError(
                f"Split '{norm}' array length mismatch: expected {expected_len}, got {len(self.load_factors)}."
            )
        for name, arr in (
            ("timestamps_s", np.asarray(self.timestamps_s, dtype=np.float64).copy()),
            ("load_factors", np.asarray(self.load_factors, dtype=np.float64).copy()),
            ("burst_flags", np.asarray(self.burst_flags, dtype=bool).copy()),
        ):
            arr.setflags(write=False)
            object.__setattr__(self, name, arr)

    @property
    def length(self) -> int:
        return int(len(self.load_factors))

    @property
    def seed_range(self) -> Tuple[int, int]:
        return SEED_RANGES[self.split_name]

    def get_step(self, local_step: int, loop: bool = False) -> Tuple[float, bool]:
        """Returns ``(load_factor, is_burst)`` strictly within this split's window."""
        if local_step < 0:
            raise IndexError(f"local_step must be non-negative, got {local_step}.")
        if local_step >= self.length:
            if not loop:
                raise IndexError(
                    f"local_step={local_step} exceeds '{self.split_name}' split length ({self.length})."
                )
            idx = local_step % self.length
        else:
            idx = local_step
        return float(self.load_factors[idx]), bool(self.burst_flags[idx])

    def map_entity_weights_to_hosts(self, hosts: Sequence[str]) -> Dict[str, float]:
        """Deterministically maps entity weights onto topology hosts."""
        if not hosts:
            return {}
        n_hosts = len(hosts)
        accum = np.ones(n_hosts, dtype=np.float64) * 0.25
        for entity_id, weight in self.entity_weights.items():
            if not math.isfinite(weight) or weight <= 0.0:
                continue
            digest = hashlib.sha256(str(entity_id).encode("utf-8")).digest()
            slot = int.from_bytes(digest[:8], "big") % n_hosts
            accum[slot] += float(weight)
        total = float(np.sum(accum))
        if total <= 0.0:
            return {h: 1.0 / n_hosts for h in hosts}
        return {h: float(accum[i] / total) for i, h in enumerate(hosts)}

    def assert_disjoint(self, other: "TemporalTraceSplit") -> None:
        """Verifies zero index overlap and zero timestamp overlap between two splits."""
        if self.global_start_idx < other.global_end_idx and other.global_start_idx < self.global_end_idx:
            raise SplitLeakageError(
                f"Index overlap detected between '{self.split_name}' "
                f"[{self.global_start_idx}, {self.global_end_idx}) and '{other.split_name}' "
                f"[{other.global_start_idx}, {other.global_end_idx})."
            )
        t0_a, t1_a = float(self.timestamps_s[0]), float(self.timestamps_s[-1])
        t0_b, t1_b = float(other.timestamps_s[0]), float(other.timestamps_s[-1])
        if t0_a <= t1_b and t0_b <= t1_a:
            raise SplitLeakageError(
                f"Timestamp overlap detected between '{self.split_name}' [{t0_a}, {t1_a}] "
                f"and '{other.split_name}' [{t0_b}, {t1_b}]."
            )


def split_temporal_trace(
    trace: ClusterTemporalTrace,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    embargo_steps: int = 2,
) -> Dict[str, TemporalTraceSplit]:
    """Splits a chronological ``ClusterTemporalTrace`` into non-overlapping train/val/test slices.

    An explicit ``embargo_steps`` gap is dropped between ``train`` -> ``val`` and
    ``val`` -> ``test`` so persistent multi-step flows or short-term autocorrelation
    at split boundaries cannot leak across splits.
    """
    if not (0.0 < train_ratio < 1.0) or not (0.0 < val_ratio < 1.0) or (train_ratio + val_ratio >= 1.0):
        raise SplitLeakageError(
            f"Invalid split ratios: train_ratio={train_ratio}, val_ratio={val_ratio}."
        )
    if embargo_steps < 0:
        raise SplitLeakageError(f"embargo_steps must be >= 0, got {embargo_steps}.")

    n = trace.length
    usable = n - 2 * embargo_steps
    if usable < 6:
        raise SplitLeakageError(
            f"Trace length {n} is too small for train/val/test split with embargo_steps={embargo_steps}."
        )

    n_train = max(2, int(math.floor(usable * train_ratio)))
    n_val = max(2, int(math.floor(usable * val_ratio)))
    n_test = usable - n_train - n_val
    if n_test < 2:
        raise SplitLeakageError(
            f"Insufficient test buckets ({n_test}) for trace length {n} and ratios ({train_ratio}, {val_ratio})."
        )

    train_start, train_end = 0, n_train
    val_start = train_end + embargo_steps
    val_end = val_start + n_val
    test_start = val_end + embargo_steps
    test_end = test_start + n_test

    splits: Dict[str, TemporalTraceSplit] = {}
    for name, s_idx, e_idx in (
        ("train", train_start, train_end),
        ("val", val_start, val_end),
        ("test", test_start, test_end),
    ):
        splits[name] = TemporalTraceSplit(
            split_name=name,
            trace_kind=trace.trace_kind,
            source_path=trace.source_path,
            global_start_idx=s_idx,
            global_end_idx=e_idx,
            bucket_seconds=trace.bucket_seconds,
            timestamps_s=trace.timestamps_s[s_idx:e_idx],
            load_factors=trace.load_factors[s_idx:e_idx],
            burst_flags=trace.burst_flags[s_idx:e_idx],
            entity_weights=dict(trace.entity_weights),
        )

    # Self-verify strict chronological non-overlap
    splits["train"].assert_disjoint(splits["val"])
    splits["val"].assert_disjoint(splits["test"])
    splits["train"].assert_disjoint(splits["test"])
    return splits
