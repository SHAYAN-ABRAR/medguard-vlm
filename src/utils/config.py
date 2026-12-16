"""YAML/JSON configuration helpers and a minimal ``.env`` loader.

The ``.env`` loader never logs or returns secret values; it only populates
``os.environ`` for keys that are not already set.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import yaml

from .paths import REPO_ROOT


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Config {path} must contain a mapping at top level")
    return data


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML or JSON configuration file."""
    p = Path(path)
    if p.suffix.lower() in {".yaml", ".yml"}:
        return load_yaml(p)
    if p.suffix.lower() == ".json":
        with open(p, "r", encoding="utf-8") as fh:
            return json.load(fh)
    raise ValueError(f"Unsupported config format: {p.suffix}")


def deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = value
    return out


def load_env_file(path: str | Path | None = None) -> list[str]:
    """Populate os.environ from a ``.env`` file without overriding existing keys.

    Returns the list of keys that were set (never their values).
    """
    env_path = Path(path) if path else REPO_ROOT / ".env"
    if not env_path.exists():
        return []
    set_keys: list[str] = []
    with open(env_path, "r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and value and key not in os.environ:
                os.environ[key] = value
                set_keys.append(key)
    return set_keys
