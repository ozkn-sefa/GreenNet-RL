"""
SNDlib Abilene Real Traffic Matrix Loader & Preprocessor.
Safely parses SNDlib Native 1.0 format, verifies nodes, timestamps, demands,
and provides chronological train/val/test splitting with lazy loading and validation.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
import hashlib
import json
import logging
import math
import os
import re
import tempfile
from typing import Any, Dict, List, Optional, Set, Tuple, Union
from collections import OrderedDict

from src.network.traffic import FlowDemand

logger = logging.getLogger(__name__)

# Standard 12 Abilene node identifiers in SNDlib
STANDARD_ABILENE_NODES = [
    "ATLAM5",
    "ATLAng",
    "CHINng",
    "DNVRng",
    "HSTNng",
    "IPLSng",
    "KSCYng",
    "LOSAng",
    "NYCMng",
    "SNVAng",
    "STTLng",
    "WASHng",
]


class AbileneDataError(Exception):
    """Base exception for Abilene data processing errors."""
    pass


class AbileneCorruptedFileError(AbileneDataError):
    """Raised when an SNDlib file is malformed, truncated, or has missing sections."""
    pass


class AbileneNegativeTrafficError(AbileneDataError):
    """Raised when a traffic demand value is negative."""
    pass


class AbileneInvalidNodeError(AbileneDataError):
    """Raised when a demand references an invalid or unknown node."""
    pass


class AbileneMissingDataError(AbileneDataError):
    """Raised when real traffic data is missing, exhausted, or unavailable."""
    pass


class AbileneValidationError(AbileneDataError):
    """Raised when metadata validation fails (e.g., incorrect unit)."""
    pass


@dataclass
class AbileneMeta:
    """Parsed metadata from an SNDlib matrix file."""
    granularity: str
    timestamp: datetime
    timestamp_str: str
    unit: str
    origin: str


@dataclass
class AbileneDemand:
    """Individual source-destination traffic demand in Mbps."""
    demand_id: str
    src: str
    dst: str
    routing_unit: float
    demand_mbps: float
    max_path_length: str


@dataclass
class AbileneMatrix:
    """Complete traffic matrix parsed from an SNDlib file."""
    meta: AbileneMeta
    nodes: Dict[str, Tuple[float, float]]  # node_id -> (longitude, latitude)
    demands: List[AbileneDemand]
    source_file: str

    @property
    def total_demand_mbps(self) -> float:
        return sum(d.demand_mbps for d in self.demands)

    @property
    def demand_matrix_dict(self) -> Dict[Tuple[str, str], float]:
        return {(d.src, d.dst): d.demand_mbps for d in self.demands}


class AbileneDataLoader:
    """
    Production-grade loader for SNDlib Abilene dynamic traffic matrices.
    Features:
      - Native SNDlib 1.0 format parsing with strict section validation.
      - Chronological %70 train, %15 validation, %15 test splitting without data leakage.
      - Fast manifest indexing with persistent caching in data/processed/.
      - Lazy loading with in-memory LRU cache to prevent RAM exhaustion.
      - Data integrity checks (negative traffic, missing intervals, invalid nodes).
    """

    FILE_PATTERN = re.compile(r"demandMatrix-.*(\d{8}-\d{4})\.txt$")
    MANIFEST_SCHEMA_VERSION: int = 2

    @classmethod
    def resolve_raw_dir(cls, raw_dir: Optional[str] = None) -> str:
        """
        Dynamically locates where the real Abilene traffic .txt files are stored.
        When an explicit ``raw_dir`` is provided, returns it directly without falling back
        to unrelated directories.
        """
        if raw_dir is not None:
            return os.path.abspath(raw_dir)

        candidates = [
            "data/directed-abilene-zhang-5min-over-6months-ALL-native",
            "data/raw/abilene/directed-abilene-zhang-5min-over-6months-ALL-native",
            "data/raw/abilene",
            "data/raw",
            "data",
        ]
        for c in candidates:
            abs_c = os.path.abspath(c)
            if os.path.isdir(abs_c):
                try:
                    with os.scandir(abs_c) as it:
                        for entry in it:
                            if entry.is_file() and entry.name.endswith(".txt"):
                                return abs_c
                            elif entry.is_dir():
                                try:
                                    with os.scandir(entry.path) as sub_it:
                                        for sub_entry in sub_it:
                                            if sub_entry.is_file() and sub_entry.name.endswith(".txt"):
                                                return entry.path
                                except (PermissionError, OSError):
                                    pass
                except (PermissionError, OSError):
                    pass

        return os.path.abspath(candidates[0])

    def __init__(
        self,
        raw_dir: Optional[str] = None,
        processed_dir: str = "data/processed",
        split_ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15),
        cache_size: int = 1024,
        auto_index: bool = True,
    ):
        self.raw_dir = self.resolve_raw_dir(raw_dir)
        self.processed_dir = os.path.abspath(processed_dir)
        self.split_ratios = split_ratios
        self.cache_size = cache_size

        if not (abs(sum(split_ratios) - 1.0) < 1e-6) or any(r < 0.0 for r in split_ratios):
            raise ValueError(f"Split ratios must be non-negative and sum to 1.0, got {split_ratios}")

        self.manifest_file = os.path.join(self.processed_dir, "abilene_manifest.json")

        self.manifest: List[Dict[str, Union[int, str]]] = []
        self._split_indices: Dict[str, List[int]] = {"train": [], "val": [], "test": []}
        self._lru_cache: OrderedDict[int, AbileneMatrix] = OrderedDict()
        self._window_starts_cache: Dict[Tuple[str, int, int, bool], List[int]] = {}

        if auto_index and os.path.exists(self.raw_dir):
            self.load_or_build_manifest()

    def _scan_raw_files(self) -> List[Tuple[str, str, int, int]]:
        """Scan ``self.raw_dir`` and return deterministically ordered ``(rel_posix, fname, size, mtime_ns)``.

        Uses directory-entry ``stat()`` metadata rather than full-file content hashing so
        48k-file directories validate quickly. Limitation: an artificial in-place edit that
        preserves exact byte length and restores the identical ``st_mtime_ns`` via ``os.utime``
        will not alter this metadata fingerprint unless ``force_rebuild=True`` is passed.
        """
        if not os.path.exists(self.raw_dir) or not os.path.isdir(self.raw_dir):
            raise FileNotFoundError(f"Raw Abilene directory not found: {self.raw_dir}")

        records: List[Tuple[str, str, int, int]] = []
        stack: List[str] = [self.raw_dir]
        while stack:
            current_dir = stack.pop()
            with os.scandir(current_dir) as it:
                for entry in it:
                    if entry.is_dir(follow_symlinks=True):
                        stack.append(entry.path)
                    elif entry.is_file(follow_symlinks=True) and entry.name.endswith(".txt"):
                        st = entry.stat(follow_symlinks=True)
                        rel_path = os.path.relpath(entry.path, self.raw_dir).replace("\\", "/")
                        records.append((rel_path, entry.name, int(st.st_size), int(st.st_mtime_ns)))

        records.sort(key=lambda item: item[0])
        return records

    def _compute_manifest_fingerprint(self, raw_records: List[Tuple[str, str, int, int]]) -> str:
        """Compute a deterministic SHA-256 fingerprint over root identity, split ratios, and raw file stats."""
        canonical_root = os.path.normcase(os.path.realpath(self.raw_dir))
        canonical_ratios = [round(float(r), 12) for r in self.split_ratios]
        hasher = hashlib.sha256()
        header = json.dumps(
            {
                "schema_version": self.MANIFEST_SCHEMA_VERSION,
                "raw_dir": canonical_root,
                "split_ratios": canonical_ratios,
                "file_count": len(raw_records),
            },
            sort_keys=True,
        )
        hasher.update(header.encode("utf-8"))
        for rel_posix, _, size, mtime_ns in raw_records:
            hasher.update(f"\n{rel_posix}|{size}|{mtime_ns}".encode("utf-8"))
        return hasher.hexdigest()

    def _try_load_cached_manifest(
        self,
        expected_fingerprint: str,
        raw_records: List[Tuple[str, str, int, int]],
    ) -> Optional[List[Dict[str, Union[int, str]]]]:
        """Validate and return cached manifest entries, or None when stale/corrupted.

        Kept strictly separate from raw dataset validation so corrupt or outdated cache
        files trigger a clean rebuild without masking real raw-data errors.
        """
        if not os.path.exists(self.manifest_file):
            return None

        try:
            with open(self.manifest_file, "r", encoding="utf-8") as f:
                payload = json.load(f)

            if not isinstance(payload, dict):
                logger.info("Legacy or non-object manifest cache detected; rebuilding.")
                return None

            if payload.get("schema_version") != self.MANIFEST_SCHEMA_VERSION:
                logger.info("Manifest schema version mismatch; rebuilding.")
                return None

            if payload.get("fingerprint") != expected_fingerprint:
                logger.info("Manifest dataset fingerprint changed; rebuilding.")
                return None

            entries = payload.get("entries")
            if not isinstance(entries, list) or len(entries) == 0:
                logger.warning("Cached manifest entries missing or empty; rebuilding.")
                return None

            self._validate_manifest_integrity(entries)

            stat_lookup = {rel_posix: (size, mtime_ns) for rel_posix, _, size, mtime_ns in raw_records}
            for entry in entries:
                fname = str(entry["filename"]).replace("\\", "/")
                expected_stat = stat_lookup.get(fname)
                if expected_stat is None:
                    return None
                if int(entry.get("size", -1)) != expected_stat[0] or int(entry.get("mtime_ns", -1)) != expected_stat[1]:
                    return None

            return entries
        except Exception as exc:
            logger.warning("Invalid or stale cached manifest (%s); rebuilding from raw files.", exc)
            return None

    def load_or_build_manifest(self, force_rebuild: bool = False) -> List[Dict[str, Union[int, str]]]:
        """
        Loads cached manifest if its fingerprint and integrity match ``self.raw_dir``,
        otherwise scans ``self.raw_dir`` and atomically regenerates the manifest.
        """
        raw_records = self._scan_raw_files()
        expected_fingerprint = self._compute_manifest_fingerprint(raw_records)

        if not force_rebuild:
            cached_entries = self._try_load_cached_manifest(expected_fingerprint, raw_records)
            if cached_entries is not None:
                self.manifest = cached_entries
                self._lru_cache.clear()
                self._populate_split_indices()
                logger.info("Loaded validated Abilene manifest from cache: %d files", len(self.manifest))
                return self.manifest

        # Build fresh manifest from authoritative raw_dir scan (genuine raw errors propagate)
        self.manifest = self._build_manifest(raw_records=raw_records)
        self._validate_manifest_integrity(self.manifest)
        self._lru_cache.clear()
        self._populate_split_indices()
        self._save_manifest(fingerprint=expected_fingerprint)
        return self.manifest

    def _build_manifest(
        self,
        raw_records: Optional[List[Tuple[str, str, int, int]]] = None,
    ) -> List[Dict[str, Union[int, str]]]:
        if raw_records is None:
            raw_records = self._scan_raw_files()

        entries: List[Tuple[datetime, str, str, int, int]] = []
        for rel_posix, fname, size, mtime_ns in raw_records:
            m = self.FILE_PATTERN.search(fname)
            if m:
                ts_str = m.group(1)
            elif "demand" in fname.lower():
                digits = re.findall(r"\d{8}-\d{4}", fname)
                if not digits:
                    raise AbileneCorruptedFileError(
                        f"Cannot extract valid YYYYMMDD-HHMM timestamp from filename '{fname}'"
                    )
                ts_str = digits[0]
            else:
                continue

            try:
                ts_dt = datetime.strptime(ts_str, "%Y%m%d-%H%M")
            except ValueError as ve:
                raise AbileneCorruptedFileError(
                    f"Invalid timestamp '{ts_str}' in filename '{fname}': {ve}"
                ) from ve

            entries.append((ts_dt, ts_str, rel_posix, size, mtime_ns))

        # Sort strictly chronologically by parsed timestamp
        entries.sort(key=lambda x: (x[0], x[2]))
        total = len(entries)
        if total == 0:
            raise AbileneMissingDataError(f"No matching SNDlib traffic matrices found in {self.raw_dir}")

        # Reject duplicate timestamps before assigning chronological splits
        seen_timestamps: Dict[datetime, str] = {}
        for ts_dt, ts_str, rel_posix, _, _ in entries:
            if ts_dt in seen_timestamps:
                raise AbileneValidationError(
                    f"Duplicate timestamp '{ts_str}' detected in files "
                    f"'{seen_timestamps[ts_dt]}' and '{rel_posix}'."
                )
            seen_timestamps[ts_dt] = rel_posix

        # Compute split boundaries
        n_train = int(total * self.split_ratios[0])
        n_val = int(total * self.split_ratios[1])

        manifest: List[Dict[str, Union[int, str]]] = []
        for i, (_, ts_str, filename, size, mtime_ns) in enumerate(entries):
            if i < n_train:
                split = "train"
            elif i < n_train + n_val:
                split = "val"
            else:
                split = "test"

            manifest.append({
                "index": i,
                "filename": filename,
                "timestamp_str": ts_str,
                "split": split,
                "size": size,
                "mtime_ns": mtime_ns,
            })

        return manifest

    @staticmethod
    def _validate_manifest_integrity(manifest: List[Dict[str, Union[int, str]]]) -> None:
        """Verifies strict chronological ordering, uniqueness, and non-overlapping splits."""
        prev_dt: Optional[datetime] = None
        seen_indices: Set[int] = set()
        split_order = {"train": 0, "val": 1, "test": 2}
        max_split_rank = -1

        for expected_idx, entry in enumerate(manifest):
            idx = int(entry["index"])
            if idx != expected_idx or idx in seen_indices:
                raise AbileneValidationError(
                    f"Non-contiguous or duplicate manifest index {idx} (expected {expected_idx})."
                )
            seen_indices.add(idx)

            ts_str = str(entry["timestamp_str"])
            try:
                curr_dt = datetime.strptime(ts_str, "%Y%m%d-%H%M")
            except ValueError as ve:
                raise AbileneCorruptedFileError(f"Invalid manifest timestamp '{ts_str}': {ve}") from ve

            if prev_dt is not None:
                if curr_dt == prev_dt:
                    raise AbileneValidationError(f"Duplicate timestamp '{ts_str}' in manifest.")
                if curr_dt < prev_dt:
                    raise AbileneValidationError(
                        f"Out-of-order manifest timestamp '{ts_str}' precedes previous timestamp."
                    )
            prev_dt = curr_dt

            split_name = str(entry["split"])
            if split_name not in split_order:
                raise AbileneValidationError(f"Unknown split '{split_name}' in manifest.")
            rank = split_order[split_name]
            if rank < max_split_rank:
                raise AbileneValidationError(
                    f"Temporal split leakage detected: split '{split_name}' appears after a later split."
                )
            max_split_rank = rank

    def _populate_split_indices(self):
        self._split_indices = {"train": [], "val": [], "test": []}
        self._window_starts_cache.clear()
        for entry in self.manifest:
            split_name = str(entry["split"])
            if split_name in self._split_indices:
                self._split_indices[split_name].append(int(entry["index"]))

    def _save_manifest(self, fingerprint: Optional[str] = None) -> None:
        """Atomically persist the manifest envelope via a sibling temporary file and ``os.replace``."""
        tmp_path: Optional[str] = None
        try:
            os.makedirs(self.processed_dir, exist_ok=True)
            if fingerprint is None:
                fingerprint = self._compute_manifest_fingerprint(self._scan_raw_files())
            payload: Dict[str, Any] = {
                "schema_version": self.MANIFEST_SCHEMA_VERSION,
                "raw_dir": os.path.normcase(os.path.realpath(self.raw_dir)),
                "split_ratios": [round(float(r), 12) for r in self.split_ratios],
                "fingerprint": fingerprint,
                "entries": self.manifest,
            }
            fd, tmp_path = tempfile.mkstemp(
                dir=self.processed_dir,
                prefix=".abilene_manifest.",
                suffix=".tmp",
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(payload, f, indent=2)
                    f.flush()
            except Exception:
                try:
                    os.close(fd)
                except OSError:
                    pass
                raise
            os.replace(tmp_path, self.manifest_file)
            tmp_path = None
            logger.info("Saved Abilene manifest to %s (%d files)", self.manifest_file, len(self.manifest))
        except Exception as e:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            logger.error("Failed to save manifest to %s: %s", self.manifest_file, e)

    @property
    def total_count(self) -> int:
        return len(self.manifest)

    def get_split_count(self, split: str) -> int:
        return len(self._split_indices.get(split, []))

    def get_split_ranges(self) -> Dict[str, Dict[str, Union[int, str]]]:
        """Returns metadata and timestamp ranges for train, validation, and test splits."""
        ranges: Dict[str, Dict[str, Union[int, str]]] = {}
        for split, indices in self._split_indices.items():
            if not indices:
                ranges[split] = {"count": 0, "start_time": "", "end_time": ""}
                continue
            first_entry = self.manifest[indices[0]]
            last_entry = self.manifest[indices[-1]]
            ranges[split] = {
                "count": len(indices),
                "start_index": indices[0],
                "end_index": indices[-1],
                "start_time": str(first_entry["timestamp_str"]),
                "end_time": str(last_entry["timestamp_str"]),
            }
        return ranges

    # -------------------------------------------------------------------------
    # SNDlib Native 1.0 File Parser & Validator
    # -------------------------------------------------------------------------
    @staticmethod
    def parse_file(filepath: str) -> AbileneMatrix:
        """
        Parses an SNDlib Native 1.0 traffic matrix file with strict verification.
        Validates:
          - META section (granularity, timestamp, unit=MBITPERSEC)
          - NODES section (node names, coordinates)
          - DEMANDS section (src/dst in NODES, demand_value >= 0)
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Traffic matrix file not found: {filepath}")

        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            lines = [line.strip() for line in f]

        if not any(lines):
            raise AbileneCorruptedFileError(f"Empty SNDlib file: {filepath}")

        sections: Dict[str, List[str]] = {}
        current_sec: Optional[str] = None
        sec_lines: List[str] = []

        for line in lines:
            if not line or line.startswith("#"):
                continue
            if line.endswith("(") and not line.startswith("("):
                parts = line.split()
                if len(parts) >= 2 and parts[-1] == "(":
                    current_sec = parts[-2]
                    sec_lines = []
                    continue
            elif line == ")" and current_sec:
                sections[current_sec] = sec_lines
                current_sec = None
                continue

            if current_sec:
                sec_lines.append(line)

        # 1. Parse META SECTION
        if "META" not in sections:
            raise AbileneCorruptedFileError(f"Missing META section in {filepath}")

        meta_dict: Dict[str, str] = {}
        for line in sections["META"]:
            if "=" in line:
                k, v = line.split("=", 1)
                meta_dict[k.strip()] = v.strip()

        required_meta = ["granularity", "time", "unit"]
        for rm in required_meta:
            if rm not in meta_dict:
                raise AbileneCorruptedFileError(f"Missing required META attribute '{rm}' in {filepath}")

        # Validate Unit
        unit = meta_dict["unit"].upper()
        if unit != "MBITPERSEC":
            raise AbileneValidationError(
                f"Unexpected traffic unit '{unit}' in {filepath}. Expected 'MBITPERSEC'."
            )

        # Validate Timestamp
        time_str = meta_dict["time"]
        try:
            timestamp = datetime.strptime(time_str, "%Y%m%d-%H%M")
        except ValueError as ve:
            raise AbileneCorruptedFileError(f"Invalid timestamp format '{time_str}' in {filepath}: {ve}")

        meta = AbileneMeta(
            granularity=meta_dict.get("granularity", "5min"),
            timestamp=timestamp,
            timestamp_str=time_str,
            unit=unit,
            origin=meta_dict.get("origin", ""),
        )

        # 2. Parse NODE SECTION
        if "NODES" not in sections:
            raise AbileneCorruptedFileError(f"Missing NODES section in {filepath}")

        nodes: Dict[str, Tuple[float, float]] = {}
        for line in sections["NODES"]:
            # Format: <node_id> [(<long>, <lat>)]
            node_m = re.match(r"^(\w+)(?:\s*\(\s*([\d\.\-]+)\s+([\d\.\-]+)\s*\))?", line)
            if node_m:
                node_id = node_m.group(1)
                lon = float(node_m.group(2)) if node_m.group(2) else 0.0
                lat = float(node_m.group(3)) if node_m.group(3) else 0.0
                nodes[node_id] = (lon, lat)

        if not nodes:
            raise AbileneCorruptedFileError(f"NODES section contains no nodes in {filepath}")

        node_set = set(nodes.keys())

        # 3. Parse DEMAND SECTION
        if "DEMANDS" not in sections:
            raise AbileneCorruptedFileError(f"Missing DEMANDS section in {filepath}")

        demands: List[AbileneDemand] = []
        for line in sections["DEMANDS"]:
            p_open = line.find("(")
            p_close = line.find(")")
            if p_open == -1 or p_close == -1 or p_close <= p_open:
                raise AbileneCorruptedFileError(f"Malformed demand entry in {filepath}: {line}")

            demand_id = line[:p_open].strip()
            src_dst = line[p_open + 1 : p_close].strip().split()
            if len(src_dst) < 2:
                raise AbileneCorruptedFileError(f"Malformed demand endpoints in {filepath}: {line}")

            src, dst = src_dst[0], src_dst[1]
            rest = line[p_close + 1 :].strip().split()
            if len(rest) < 2:
                raise AbileneCorruptedFileError(f"Malformed demand values in {filepath}: {line}")

            try:
                routing_unit = float(rest[0])
                demand_val = float(rest[1])
            except ValueError:
                raise AbileneCorruptedFileError(f"Non-numeric demand value in {filepath}: {line}")

            if not math.isfinite(routing_unit) or not math.isfinite(demand_val):
                raise AbileneCorruptedFileError(f"Non-finite demand value in {filepath}: {line}")

            max_path = rest[2] if len(rest) > 2 else "UNLIMITED"

            # Check invalid node references
            if src not in node_set:
                raise AbileneInvalidNodeError(
                    f"Unknown source node '{src}' in demand '{demand_id}' in {filepath}"
                )
            if dst not in node_set:
                raise AbileneInvalidNodeError(
                    f"Unknown destination node '{dst}' in demand '{demand_id}' in {filepath}"
                )

            # Check negative traffic
            if demand_val < 0.0:
                raise AbileneNegativeTrafficError(
                    f"Negative traffic demand {demand_val} for {src}->{dst} in {filepath}"
                )

            demands.append(AbileneDemand(
                demand_id=demand_id,
                src=src,
                dst=dst,
                routing_unit=routing_unit,
                demand_mbps=demand_val,
                max_path_length=max_path,
            ))

        return AbileneMatrix(
            meta=meta,
            nodes=nodes,
            demands=demands,
            source_file=filepath,
        )

    # -------------------------------------------------------------------------
    # Lazy Loading & Cache Access
    # -------------------------------------------------------------------------
    def get_matrix_by_index(self, index: int) -> AbileneMatrix:
        """
        Lazily loads and returns the AbileneMatrix at global chronological index.
        Enforces dataset-root containment, snapshot file-stat consistency (fail-fast if
        modified or removed mid-session), and canonical ``META.time`` matching before
        inserting into or serving from the LRU cache.
        """
        if index < 0 or index >= len(self.manifest):
            raise IndexError(f"Matrix index {index} out of bounds (0 <= idx < {len(self.manifest)})")

        entry = self.manifest[index]
        filename = str(entry["filename"])
        raw_root = os.path.realpath(self.raw_dir)
        filepath = os.path.realpath(os.path.join(self.raw_dir, filename))
        try:
            contained = os.path.commonpath([raw_root, filepath]) == raw_root and filepath != raw_root
        except ValueError:
            contained = False
        if not contained:
            self._lru_cache.pop(index, None)
            raise AbileneValidationError(
                f"Manifest entry '{filename}' escapes authoritative dataset root '{self.raw_dir}'."
            )

        try:
            st = os.stat(filepath)
        except FileNotFoundError as exc:
            self._lru_cache.pop(index, None)
            raise AbileneMissingDataError(
                f"Traffic matrix file missing from authoritative dataset root '{self.raw_dir}': {filename}"
            ) from exc

        if "size" in entry and "mtime_ns" in entry:
            expected_size = int(entry["size"])
            expected_mtime = int(entry["mtime_ns"])
            if int(st.st_size) != expected_size or int(st.st_mtime_ns) != expected_mtime:
                self._lru_cache.pop(index, None)
                raise AbileneValidationError(
                    f"Active dataset snapshot changed for '{filename}' "
                    f"(expected size={expected_size}, mtime_ns={expected_mtime}; "
                    f"observed size={st.st_size}, mtime_ns={st.st_mtime_ns}). "
                    "Rebuild manifest before continuing."
                )

        if index in self._lru_cache:
            self._lru_cache.move_to_end(index)
            return self._lru_cache[index]

        matrix = self.parse_file(filepath)
        expected_ts_str = str(entry["timestamp_str"])
        expected_dt = datetime.strptime(expected_ts_str, "%Y%m%d-%H%M")
        if matrix.meta.timestamp != expected_dt:
            raise AbileneValidationError(
                f"Timestamp mismatch in '{filename}': manifest expected "
                f"'{expected_dt.strftime('%Y%m%d-%H%M')}', but parsed META.time is "
                f"'{matrix.meta.timestamp.strftime('%Y%m%d-%H%M')}'."
            )

        # Cache management (inserted only after full validation succeeds)
        self._lru_cache[index] = matrix
        if len(self._lru_cache) > self.cache_size:
            self._lru_cache.popitem(last=False)

        return matrix

    def get_matrix_by_split(self, split: str, local_index: int) -> AbileneMatrix:
        """Loads matrix at local index within specific split ('train', 'val', or 'test')."""
        if split not in self._split_indices:
            raise ValueError(f"Unknown split '{split}'. Available: {list(self._split_indices.keys())}")
        indices = self._split_indices[split]
        if local_index < 0 or local_index >= len(indices):
            raise IndexError(f"Local index {local_index} out of bounds for split '{split}' ({len(indices)} items)")
        global_index = indices[local_index]
        return self.get_matrix_by_index(global_index)

    def clear_cache(self):
        """Clears in-memory matrix cache."""
        self._lru_cache.clear()

    # -------------------------------------------------------------------------
    # Missing Intervals Detection
    # -------------------------------------------------------------------------
    def check_missing_intervals(self, expected_delta_min: int = 5) -> List[Dict[str, Union[str, int]]]:
        """
        Scans all manifest timestamps and identifies measurement gaps exceeding expected_delta_min.
        Returns a list of detected gap events.
        """
        if len(self.manifest) < 2:
            return []

        expected = timedelta(minutes=expected_delta_min)
        gaps: List[Dict[str, Union[str, int]]] = []

        prev_entry = self.manifest[0]
        prev_dt = datetime.strptime(str(prev_entry["timestamp_str"]), "%Y%m%d-%H%M")

        for idx in range(1, len(self.manifest)):
            curr_entry = self.manifest[idx]
            curr_dt = datetime.strptime(str(curr_entry["timestamp_str"]), "%Y%m%d-%H%M")
            diff = curr_dt - prev_dt
            if diff > expected:
                gaps.append({
                    "prev_index": int(prev_entry["index"]),
                    "next_index": int(curr_entry["index"]),
                    "prev_time": str(prev_entry["timestamp_str"]),
                    "next_time": str(curr_entry["timestamp_str"]),
                    "gap_duration_minutes": int(diff.total_seconds() // 60),
                })
            prev_entry = curr_entry
            prev_dt = curr_dt

        return gaps

    def validate_continuity(self, start_idx: int, end_idx: int, expected_delta_min: int = 5) -> bool:
        """Verifies if an index range has no missing 5-minute intervals."""
        if start_idx < 0 or end_idx >= len(self.manifest) or start_idx > end_idx:
            raise ValueError(f"Invalid range [{start_idx}, {end_idx}]")
        if start_idx == end_idx:
            return True

        expected = timedelta(minutes=expected_delta_min)
        prev_dt = datetime.strptime(str(self.manifest[start_idx]["timestamp_str"]), "%Y%m%d-%H%M")
        for i in range(start_idx + 1, end_idx + 1):
            curr_dt = datetime.strptime(str(self.manifest[i]["timestamp_str"]), "%Y%m%d-%H%M")
            if curr_dt - prev_dt != expected:
                return False
            prev_dt = curr_dt
        return True

    def get_valid_window_starts(
        self,
        split: str,
        window_length: int,
        expected_delta_min: int = 5,
        require_contiguous: bool = True,
    ) -> List[int]:
        """Returns all valid local start indices in ``split`` for an episode of ``window_length``.

        Guarantees every returned window ``[start, start + window_length - 1]`` stays strictly
        inside ``split`` without crossing split boundaries or wrapping around, and when
        ``require_contiguous=True`` never spans a missing timestamp interval.
        """
        if split not in self._split_indices:
            raise ValueError(f"Unknown split '{split}'. Available: {list(self._split_indices.keys())}")
        if isinstance(window_length, bool) or not isinstance(window_length, int) or window_length < 1:
            raise ValueError(f"window_length must be a positive integer, got {window_length!r}")

        indices = self._split_indices[split]
        n = len(indices)
        if n == 0:
            raise AbileneMissingDataError(f"No traffic data available for split '{split}'")
        if window_length > n:
            raise AbileneValidationError(
                f"Requested episode length ({window_length}) exceeds available matrices "
                f"in split '{split}' ({n})."
            )

        cache_key = (split, window_length, expected_delta_min, require_contiguous)
        cached = self._window_starts_cache.get(cache_key)
        if cached is not None:
            return list(cached)

        if not require_contiguous or window_length == 1:
            starts = list(range(0, n - window_length + 1))
        else:
            expected = timedelta(minutes=expected_delta_min)
            starts = []
            run_len = 1
            prev_dt = datetime.strptime(str(self.manifest[indices[0]]["timestamp_str"]), "%Y%m%d-%H%M")
            for local_idx in range(1, n):
                curr_dt = datetime.strptime(str(self.manifest[indices[local_idx]]["timestamp_str"]), "%Y%m%d-%H%M")
                if curr_dt - prev_dt == expected:
                    run_len += 1
                else:
                    run_len = 1
                if run_len >= window_length:
                    starts.append(local_idx - window_length + 1)
                prev_dt = curr_dt

        if not starts:
            raise AbileneValidationError(
                f"No contiguous window of length {window_length} exists in split '{split}' "
                f"(expected {expected_delta_min}-minute interval)."
            )

        self._window_starts_cache[cache_key] = starts
        return list(starts)

    def get_evaluation_window_starts(
        self,
        split: str,
        window_length: int,
        expected_delta_min: int = 5,
        require_contiguous: bool = True,
    ) -> List[int]:
        """Returns deterministic, non-overlapping local start indices for comparable evaluation."""
        valid_starts = self.get_valid_window_starts(
            split=split,
            window_length=window_length,
            expected_delta_min=expected_delta_min,
            require_contiguous=require_contiguous,
        )
        eval_starts: List[int] = []
        next_allowed = 0
        for s in valid_starts:
            if s >= next_allowed:
                eval_starts.append(s)
                next_allowed = s + window_length
        return eval_starts

    def validate_split_window(
        self,
        split: str,
        start_step: int,
        window_length: int,
        expected_delta_min: int = 5,
        require_contiguous: bool = True,
    ) -> Tuple[int, int]:
        """Validates an explicit ``[start_step, start_step + window_length - 1]`` window in ``split``."""
        if split not in self._split_indices:
            raise ValueError(f"Unknown split '{split}'. Available: {list(self._split_indices.keys())}")
        if isinstance(start_step, bool) or not isinstance(start_step, int):
            raise ValueError(f"start_step must be an integer, got {start_step!r}")
        if isinstance(window_length, bool) or not isinstance(window_length, int) or window_length < 1:
            raise ValueError(f"window_length must be a positive integer, got {window_length!r}")

        indices = self._split_indices[split]
        n = len(indices)
        if n == 0:
            raise AbileneMissingDataError(f"No traffic data available for split '{split}'")
        if start_step < 0 or start_step >= n:
            raise IndexError(f"Start step {start_step} out of bounds for split '{split}' (0 <= step < {n})")
        end_step = start_step + window_length - 1
        if end_step >= n:
            raise AbileneValidationError(
                f"Episode window [{start_step}, {end_step}] (length={window_length}) exceeds "
                f"split '{split}' boundary (size={n}); silent wrap-around is forbidden."
            )
        if require_contiguous and window_length > 1:
            global_start = indices[start_step]
            global_end = indices[end_step]
            if not self.validate_continuity(global_start, global_end, expected_delta_min=expected_delta_min):
                raise AbileneValidationError(
                    f"Episode window [{start_step}, {end_step}] in split '{split}' spans a missing "
                    f"interval (expected {expected_delta_min}-minute continuity)."
                )
        return start_step, end_step

    # -------------------------------------------------------------------------
    # Topology Node Mapping & FlowDemand Converter
    # -------------------------------------------------------------------------
    @staticmethod
    def map_node_to_topology(node_name: str, topology_type: str = "abilene") -> str:
        """
        Maps an Abilene node name (e.g. 'ATLAng') to the corresponding host/node identifier
        in the target topology.
        """
        topo = topology_type.lower()
        if topo in ["abilene", "abilenetopology"]:
            return f"h_{node_name}"
        elif "fattree" in topo or topo in ["k4", "k6"]:
            # Deterministic mapping of 12 Abilene nodes into FatTree k=4 hosts (16 hosts available)
            fattree_hosts = [
                "h_0_0_0", "h_0_0_1", "h_0_1_0", "h_0_1_1",
                "h_1_0_0", "h_1_0_1", "h_1_1_0", "h_1_1_1",
                "h_2_0_0", "h_2_0_1", "h_2_1_0", "h_2_1_1",
            ]
            node_idx = STANDARD_ABILENE_NODES.index(node_name) if node_name in STANDARD_ABILENE_NODES else 0
            return fattree_hosts[node_idx % len(fattree_hosts)]
        elif "nsfnet" in topo or "wan" in topo:
            # Map Abilene nodes to NSFNET-WAN 14 hosts
            nsfnet_map = {
                "STTLng": "h_sea",
                "SNVAng": "h_sfo",
                "LOSAng": "h_san",
                "DNVRng": "h_bld",
                "KSCYng": "h_linc",
                "HSTNng": "h_hou",
                "CHINng": "h_urb",
                "IPLSng": "h_ann",
                "ATLAng": "h_atl",
                "ATLAM5": "h_scl",
                "WASHng": "h_wdc",
                "NYCMng": "h_prn",
            }
            return nsfnet_map.get(node_name, f"h_{node_name}")
        else:
            return f"h_{node_name}"

    def to_flow_demands(
        self,
        matrix: AbileneMatrix,
        topology_type: str = "abilene",
        min_demand_threshold_mbps: float = 0.01,
    ) -> List[FlowDemand]:
        """
        Converts an AbileneMatrix into a list of FlowDemand objects suitable for GreenNetworkEnv.
        Preserves original demand values in Mbps without artificial transformation.
        """
        flow_demands: List[FlowDemand] = []
        for idx, d in enumerate(matrix.demands):
            # Omit microscopic or zero flows below threshold
            if d.demand_mbps < min_demand_threshold_mbps:
                continue
            src_host = self.map_node_to_topology(d.src, topology_type)
            dst_host = self.map_node_to_topology(d.dst, topology_type)
            if src_host == dst_host:
                continue

            flow = FlowDemand(
                flow_id=f"real_{matrix.meta.timestamp_str}_{idx}",
                src=src_host,
                dst=dst_host,
                demand_mbps=round(float(d.demand_mbps), 4),
                duration_steps=1,
                is_burst=False,
            )
            flow_demands.append(flow)

        return flow_demands


class RealTrafficSource:
    """
    Stateful real traffic provider for GreenNetworkEnv.
    Yields real traffic matrices step-by-step from a specified chronological split.
    Prevents silent fallback to synthetic data and enforces window/continuity contracts.
    """

    def __init__(
        self,
        loader: AbileneDataLoader,
        split: str = "train",
        topology_type: str = "abilene",
        start_step: int = 0,
        loop: bool = False,
        expected_delta_min: int = 5,
        strict_continuity: bool = False,
    ):
        self.loader = loader
        self.split = split
        self.topology_type = topology_type
        self.split_indices = loader._split_indices.get(split, [])
        if not self.split_indices:
            raise AbileneMissingDataError(f"No traffic data available for split '{split}'")
        if isinstance(start_step, bool) or not isinstance(start_step, int) or start_step < 0 or start_step >= len(self.split_indices):
            raise IndexError(f"Start step {start_step} out of bounds for split '{split}'")

        self.current_local_idx = start_step
        self.loop = loop
        self.expected_delta_min = int(expected_delta_min)
        self.strict_continuity = bool(strict_continuity)
        self.window_start: int = start_step
        self.window_end: Optional[int] = None
        self.active_matrix: Optional[AbileneMatrix] = None
        self._prev_timestamp: Optional[datetime] = None
        self.last_gap_minutes: Optional[int] = None
        self.wrapped_count: int = 0

    @property
    def total_steps(self) -> int:
        return len(self.split_indices)

    def reset(
        self,
        start_step: Optional[int] = None,
        window_length: Optional[int] = None,
    ):
        """Resets stream pointer to a validated local step and optional episode window."""
        target_start = 0 if start_step is None else start_step
        if isinstance(target_start, bool) or not isinstance(target_start, int):
            raise ValueError(f"Start step must be an integer, got {target_start!r}")
        if target_start < 0 or target_start >= self.total_steps:
            raise IndexError(f"Start step {target_start} out of bounds for split '{self.split}'")

        if window_length is not None:
            w_start, w_end = self.loader.validate_split_window(
                split=self.split,
                start_step=target_start,
                window_length=window_length,
                expected_delta_min=self.expected_delta_min,
                require_contiguous=self.strict_continuity,
            )
            self.window_start = w_start
            self.window_end = w_end
        else:
            self.window_start = target_start
            self.window_end = None

        self.current_local_idx = target_start
        self.active_matrix = None
        self._prev_timestamp = None
        self.last_gap_minutes = None

    def get_step_demands(self) -> List[FlowDemand]:
        """
        Returns FlowDemands for the current step and advances step pointer.
        Raises AbileneMissingDataError when sequence or episode window is exhausted
        and loop=False; never silently treats missing intervals as contiguous when
        strict_continuity=True.
        """
        if self.window_end is not None and self.current_local_idx > self.window_end:
            raise AbileneMissingDataError(
                f"Configured episode window [{self.window_start}, {self.window_end}] in split "
                f"'{self.split}' exhausted at local index {self.current_local_idx}. "
                "Silent wrap-around or synthetic fallback is forbidden."
            )

        if self.current_local_idx >= self.total_steps:
            if self.loop and not self.strict_continuity:
                logger.warning(
                    "RealTrafficSource wrapped across end of split '%s' (total_steps=%d).",
                    self.split,
                    self.total_steps,
                )
                self.current_local_idx = 0
                self._prev_timestamp = None
                self.wrapped_count += 1
            else:
                raise AbileneMissingDataError(
                    f"Real traffic split '{self.split}' exhausted at step {self.current_local_idx} "
                    f"of {self.total_steps}. Silent synthetic fallback is forbidden."
                )

        matrix = self.loader.get_matrix_by_split(self.split, self.current_local_idx)
        curr_ts = matrix.meta.timestamp
        if self._prev_timestamp is not None:
            expected_delta = timedelta(minutes=self.expected_delta_min)
            actual_delta = curr_ts - self._prev_timestamp
            if actual_delta != expected_delta:
                delta_min = int(actual_delta.total_seconds() // 60)
                self.last_gap_minutes = delta_min
                if self.strict_continuity:
                    raise AbileneValidationError(
                        f"Non-contiguous real traffic interval in split '{self.split}': "
                        f"{self._prev_timestamp.strftime('%Y%m%d-%H%M')} -> "
                        f"{curr_ts.strftime('%Y%m%d-%H%M')} ({delta_min} min, expected {self.expected_delta_min} min)."
                    )
            else:
                self.last_gap_minutes = 0
        else:
            self.last_gap_minutes = 0

        self.active_matrix = matrix
        self._prev_timestamp = curr_ts
        self.current_local_idx += 1
        return self.loader.to_flow_demands(self.active_matrix, topology_type=self.topology_type)

    def get_active_info(self) -> Dict[str, Union[str, int, float, bool, None]]:
        """Returns metadata about the active step matrix for telemetry & observability."""
        if self.active_matrix is None:
            return {
                "traffic_source": "real",
                "split": self.split,
                "step_loaded": False,
                "window_start": self.window_start,
                "window_end": self.window_end,
                "sampling_interval_s": self.expected_delta_min * 60,
            }
        return {
            "traffic_source": "real",
            "split": self.split,
            "timestamp": self.active_matrix.meta.timestamp_str,
            "unit": self.active_matrix.meta.unit,
            "granularity": self.active_matrix.meta.granularity,
            "sampling_interval_s": self.expected_delta_min * 60,
            "total_demand_mbps": round(self.active_matrix.total_demand_mbps, 2),
            "flow_count": len(self.active_matrix.demands),
            "step_index": self.current_local_idx - 1,
            "window_start": self.window_start,
            "window_end": self.window_end,
            "gap_minutes": self.last_gap_minutes,
            "wrapped_count": self.wrapped_count,
        }
