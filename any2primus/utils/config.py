"""Lightweight YAML config loader with dot-path CLI overrides (``--set a.b=val``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def apply_overrides(cfg: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Apply ``key.subkey=value`` overrides in place, parsing values with ``yaml.safe_load``."""
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Expected KEY=VALUE for --set, got {item!r}")
        key_path, raw_value = item.split("=", 1)
        value = yaml.safe_load(raw_value)
        cursor: Any = cfg
        parts = key_path.split(".")
        for part in parts[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                cursor[part] = {}
            cursor = cursor[part]
        cursor[parts[-1]] = value
    return cfg


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    return apply_overrides(cfg, overrides)
