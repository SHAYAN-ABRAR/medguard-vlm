"""Model registry backed by ``configs/models``.

Single-model YAML files (top-level ``hf_repo`` or ``loader``) describe models
that have an integration path; list files (``candidates``, ``verifiers``,
``extractors``) document evaluated alternatives for the compatibility report.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..utils.config import load_yaml
from ..utils.paths import MODEL_CONFIGS_DIR


def load_model_configs(config_dir: Path = MODEL_CONFIGS_DIR) -> dict[str, dict[str, Any]]:
    """Return {name: config} for single-model configs."""
    out: dict[str, dict[str, Any]] = {}
    for path in sorted(Path(config_dir).glob("*.yaml")):
        data = load_yaml(path)
        if "name" in data and ("hf_repo" in data or "loader" in data):
            data["_path"] = str(path)
            out[data["name"]] = data
    return out


def load_candidate_lists(config_dir: Path = MODEL_CONFIGS_DIR) -> dict[str, list[dict[str, Any]]]:
    """Return {"candidates": [...], "verifiers": [...], "extractors": [...]}."""
    lists: dict[str, list[dict[str, Any]]] = {"candidates": [], "verifiers": [], "extractors": []}
    for path in sorted(Path(config_dir).glob("*.yaml")):
        data = load_yaml(path)
        for key in lists:
            lists[key].extend(data.get(key) or [])
    return lists


def get_model_config(name: str) -> dict[str, Any]:
    configs = load_model_configs()
    if name not in configs:
        raise KeyError(f"Unknown model '{name}'. Known: {sorted(configs)}")
    return configs[name]
