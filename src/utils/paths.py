"""Canonical repository paths.

All paths are derived from the repository root so that scripts behave the same
regardless of the current working directory.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[2]

CONFIGS_DIR = REPO_ROOT / "configs"
DATASET_CONFIGS_DIR = CONFIGS_DIR / "datasets"
MODEL_CONFIGS_DIR = CONFIGS_DIR / "models"
BASELINE_CONFIGS_DIR = CONFIGS_DIR / "baselines"
EXPERIMENT_CONFIGS_DIR = CONFIGS_DIR / "experiments"

DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
MANIFESTS_DIR = DATA_DIR / "manifests"
SYNTHETIC_FIXTURES_DIR = DATA_DIR / "synthetic_fixtures"

RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"
LOGS_DIR = REPO_ROOT / "logs"
CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
RUNS_DIR = EXPERIMENTS_DIR / "runs"
DOCS_DIR = REPO_ROOT / "docs"
HANDOFF_DIR = DOCS_DIR / "handoff"
LOCAL_ONLY_DOCS_DIR = DOCS_DIR / "local_only"  # git-ignored; restricted-data reports

RESTRICTED_ROOT_ENV = "MEDGUARD_RESTRICTED_DATA_ROOT"


def restricted_raw_root() -> Path:
    """Root directory for credentialed/restricted raw data.

    Defaults to ``data/raw/restricted`` (git-ignored). The researcher may point
    ``MEDGUARD_RESTRICTED_DATA_ROOT`` at a larger local drive.
    """
    override = os.environ.get(RESTRICTED_ROOT_ENV)
    return Path(override) if override else RAW_DIR / "restricted"


def dataset_raw_dir(dataset_name: str, restricted: bool) -> Path:
    """Raw-data directory for a dataset (restricted data is kept separate)."""
    base = restricted_raw_root() if restricted else RAW_DIR / "public"
    return base / dataset_name


def dataset_processed_dir(dataset_name: str, restricted: bool) -> Path:
    base = PROCESSED_DIR / ("restricted" if restricted else "public")
    return base / dataset_name


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
