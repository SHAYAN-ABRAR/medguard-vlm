"""Adapter base class.

Restricted adapters refuse to read real data unless the researcher has marked
the environment as authorized (see ``src.utils.privacy``). Synthetic fixture
directories are recognised by a ``SYNTHETIC_FIXTURE.txt`` marker file and are
always processable; their samples are labelled ``access_category=synthetic``
and ``dataset_name=synthetic_<name>`` so they can never be mistaken for real
data.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar, Iterator

from ...utils.privacy import assert_restricted_processing_authorized
from ..registry import DatasetSpec
from ..schema import AccessCategory, MedicalSample

SYNTHETIC_MARKER = "SYNTHETIC_FIXTURE.txt"
ADAPTERS: dict[str, type["DatasetAdapter"]] = {}


def register(cls: type["DatasetAdapter"]) -> type["DatasetAdapter"]:
    ADAPTERS[cls.name] = cls
    return cls


def get_adapter_class(name: str) -> type["DatasetAdapter"]:
    if name not in ADAPTERS:
        raise KeyError(f"No adapter registered for '{name}'. Known: {sorted(ADAPTERS)}")
    return ADAPTERS[name]


class DatasetAdapter(ABC):
    name: ClassVar[str]
    restricted: ClassVar[bool] = False
    default_license: ClassVar[str] = "see configs/datasets"

    def __init__(self, raw_dir: str | Path, spec: DatasetSpec | None = None) -> None:
        self.raw_dir = Path(raw_dir)
        self.spec = spec
        self.synthetic = (self.raw_dir / SYNTHETIC_MARKER).exists()
        if self.restricted and not self.synthetic:
            assert_restricted_processing_authorized(self.name)

    # ------------------------------------------------------------------
    @property
    def dataset_name(self) -> str:
        return f"synthetic_{self.name}" if self.synthetic else self.name

    @property
    def access_category(self) -> AccessCategory:
        if self.synthetic:
            return AccessCategory.SYNTHETIC
        return self.spec.access_category if self.spec else (
            AccessCategory.CREDENTIALED if self.restricted else AccessCategory.PUBLIC_OPEN)

    @property
    def dataset_version(self) -> str:
        if self.synthetic:
            return "synthetic-fixture"
        return self.spec.version if self.spec else "unknown"

    @property
    def license_reference(self) -> str:
        if self.synthetic:
            return "synthetic fixture generated in-repo (no real data)"
        return self.spec.license_reference if self.spec else self.default_license

    @property
    def is_restricted_output(self) -> bool:
        """True if outputs must be treated as restricted (never shown/committed)."""
        return self.restricted and not self.synthetic

    # ------------------------------------------------------------------
    def expected_files(self) -> list[str]:
        """Relative paths that must exist for the adapter to run."""
        return []

    def check_layout(self) -> list[str]:
        return [rel for rel in self.expected_files() if not (self.raw_dir / rel).exists()]

    def image_path(self, sample: MedicalSample) -> Path | None:
        return self.raw_dir / sample.local_image_path if sample.local_image_path else None

    @abstractmethod
    def iter_samples(self) -> Iterator[MedicalSample]:
        """Yield unified-schema samples. Never invent missing values."""
