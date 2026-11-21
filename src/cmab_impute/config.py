"""YAML configuration loading with single-level inheritance (``base:`` key)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def _deep_merge(base: dict, override: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config. A ``base`` key names another YAML (relative to this one) to inherit from."""
    path = Path(path)
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    base_name = cfg.pop("base", None)
    if base_name is not None:
        cfg = _deep_merge(load_config(path.parent / base_name), cfg)
    return cfg
