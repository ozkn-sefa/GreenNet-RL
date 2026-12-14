"""
Centralized configuration loader for GreenNet-RL.

Reads hyperparameters, power-model constants, reward coefficients, safety thresholds,
and split definitions dynamically from the root ``config.json`` file. Uses mtime-aware
caching so runtime modifications to ``config.json`` take effect automatically without
restarting the Python process.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union


DEFAULT_CONFIG_PATH: Path = Path(__file__).resolve().parent.parent / "config.json"

_CACHE_KEY: Optional[Tuple[str, int]] = None
_CACHE_DATA: Optional[Dict[str, Any]] = None


def load_config(path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Loads and returns a deep copy of the centralized ``config.json`` dictionary."""
    global _CACHE_KEY, _CACHE_DATA
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Central configuration file not found: {cfg_path}")

    mtime_ns = cfg_path.stat().st_mtime_ns
    key = (str(cfg_path.resolve()), mtime_ns)
    if _CACHE_KEY == key and _CACHE_DATA is not None:
        return copy.deepcopy(_CACHE_DATA)

    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected top-level JSON object in {cfg_path}, got {type(raw).__name__}.")

    _CACHE_KEY = key
    _CACHE_DATA = raw
    return copy.deepcopy(raw)


def get_config_section(section: str, path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Returns a copy of a named top-level section from ``config.json``."""
    cfg = load_config(path)
    value = cfg.get(section)
    if not isinstance(value, dict):
        raise KeyError(f"Configuration section '{section}' missing or not an object in config.json.")
    return copy.deepcopy(value)
