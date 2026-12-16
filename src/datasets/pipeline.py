"""Shared helpers for the prepare/validate scripts."""

from __future__ import annotations

from pathlib import Path

from ..utils.paths import SYNTHETIC_FIXTURES_DIR
from .adapters import ADAPTERS, SYNTHETIC_MARKER
from .download import MANIFEST_NAME
from .registry import DatasetSpec
from .schema import MedicalSample, read_jsonl

SAMPLES_FILE = "samples.jsonl"


def raw_data_present(spec: DatasetSpec) -> bool:
    return (spec.raw_dir / MANIFEST_NAME).exists()


def synthetic_fixture_dir(name: str) -> Path:
    return SYNTHETIC_FIXTURES_DIR / name


def synthetic_fixture_present(name: str) -> bool:
    return (synthetic_fixture_dir(name) / SYNTHETIC_MARKER).exists()


def processed_samples_path(spec: DatasetSpec, synthetic: bool = False) -> Path:
    if synthetic:
        return SYNTHETIC_FIXTURES_DIR / "_processed" / spec.name / SAMPLES_FILE
    return spec.processed_dir / SAMPLES_FILE


def load_processed(spec: DatasetSpec, synthetic: bool = False) -> list[MedicalSample]:
    path = processed_samples_path(spec, synthetic)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run scripts/prepare_datasets.py first")
    return list(read_jsonl(path))


def images_downloaded(spec: DatasetSpec, raw_dir: Path) -> bool:
    """Heuristic: does the raw folder contain the dataset's image tree?"""
    adapter_cls = ADAPTERS.get(spec.name)
    if spec.name == "pmc_vqa":
        return (raw_dir / getattr(adapter_cls, "image_subdir", "images")).is_dir()
    return True
