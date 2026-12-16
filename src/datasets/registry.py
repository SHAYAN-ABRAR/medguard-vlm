"""Dataset registry backed by ``configs/datasets/*.yaml``.

Each YAML file documents one dataset: official source, version, license (with
the URL and date it was verified), access category, citations, size, split
structure, available identifiers and modality metadata. The registry is the
single source of truth used by the access checker, the downloader and the
adapters.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..utils.config import load_yaml
from ..utils.paths import DATASET_CONFIGS_DIR, dataset_processed_dir, dataset_raw_dir
from .schema import AccessCategory

REQUIRED_KEYS = (
    "name", "display_name", "group", "access_category", "version", "tasks",
    "license", "source", "citations", "config_status",
)


class ConfigStatus(str, enum.Enum):
    """Verification status of the registry entry itself (not of local access)."""

    VERIFIED_OPEN = "verified_open"                                    # license & endpoint verified; download permitted
    REQUIRES_APPROVAL_LARGE_DOWNLOAD = "requires_approval_large_download"
    BLOCKED_PENDING_AUTHORIZATION = "blocked_pending_authorization"    # credentialed access not confirmed
    LICENSE_UNCLEAR = "license_unclear"                                # do not download until clarified
    NOT_VERIFIED = "not_verified"


@dataclass
class DatasetSpec:
    name: str
    display_name: str
    group: str
    access_category: AccessCategory
    version: str
    tasks: list[str]
    license: dict[str, Any]
    source: dict[str, Any]
    citations: list[dict[str, Any]]
    config_status: ConfigStatus
    size: dict[str, Any] = field(default_factory=dict)
    splits: dict[str, Any] = field(default_factory=dict)
    identifiers: dict[str, Any] = field(default_factory=dict)
    modality_metadata: dict[str, Any] = field(default_factory=dict)
    access_requirements: dict[str, Any] = field(default_factory=dict)
    depends_on: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    path: Path | None = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def restricted(self) -> bool:
        return self.access_category.is_restricted

    @property
    def raw_dir(self) -> Path:
        return dataset_raw_dir(self.name, self.restricted)

    @property
    def processed_dir(self) -> Path:
        return dataset_processed_dir(self.name, self.restricted)

    @property
    def license_reference(self) -> str:
        lic = self.license or {}
        return f"{lic.get('name', 'UNKNOWN')} ({lic.get('url', 'no url')})"

    @classmethod
    def from_dict(cls, data: dict[str, Any], path: Path | None = None) -> "DatasetSpec":
        missing = [k for k in REQUIRED_KEYS if k not in data]
        if missing:
            raise ValueError(f"Dataset config {path} missing keys: {missing}")
        return cls(
            name=str(data["name"]),
            display_name=str(data["display_name"]),
            group=str(data["group"]),
            access_category=AccessCategory(data["access_category"]),
            version=str(data["version"]),
            tasks=list(data["tasks"]),
            license=dict(data["license"]),
            source=dict(data["source"]),
            citations=list(data["citations"]),
            config_status=ConfigStatus(data["config_status"]),
            size=dict(data.get("size") or {}),
            splits=dict(data.get("splits") or {}),
            identifiers=dict(data.get("identifiers") or {}),
            modality_metadata=dict(data.get("modality_metadata") or {}),
            access_requirements=dict(data.get("access_requirements") or {}),
            depends_on=list(data.get("depends_on") or []),
            notes=list(data.get("notes") or []),
            path=path,
            raw=data,
        )


def load_registry(config_dir: Path = DATASET_CONFIGS_DIR) -> dict[str, DatasetSpec]:
    specs: dict[str, DatasetSpec] = {}
    for path in sorted(Path(config_dir).glob("*.yaml")):
        spec = DatasetSpec.from_dict(load_yaml(path), path)
        if spec.name in specs:
            raise ValueError(f"Duplicate dataset name '{spec.name}' in {path}")
        specs[spec.name] = spec
    return specs


def get_dataset(name: str, config_dir: Path = DATASET_CONFIGS_DIR) -> DatasetSpec:
    registry = load_registry(config_dir)
    if name not in registry:
        raise KeyError(f"Unknown dataset '{name}'. Known: {sorted(registry)}")
    return registry[name]
