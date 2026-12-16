"""Unified, task-aware sample schema.

Design rules (project requirements):

* Missing values stay explicitly missing: ``None`` means "not provided by the
  source". It is never filled with a guess. Lists distinguish *not annotated*
  (``None``) from *annotated as empty* (``[]``, e.g. an image a reader marked
  "no finding").
* Patient identifiers, diagnoses, bounding boxes and annotations are never
  invented; adapters only map fields that exist in the source.
* Task-specific requirements: VQA, report-generation, localization,
  classification, report-evaluation and hallucination-detection samples are
  not interchangeable; each task type declares the fields it needs and
  ``validate_sample`` rejects incomplete samples for that task.
* ``local_image_path`` is a POSIX path relative to the dataset's raw-data root
  (see ``src.utils.paths.dataset_raw_dir``).
"""

from __future__ import annotations

import enum
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Iterable, Iterator


class AccessCategory(str, enum.Enum):
    PUBLIC_OPEN = "public_open"                  # openly downloadable (e.g. CC0 / CC BY)
    PUBLIC_REGISTRATION = "public_registration"  # free but gated by registration/terms
    CREDENTIALED = "credentialed"                # PhysioNet credentialed (training + DUA)
    RESTRICTED = "restricted"                    # other restricted access
    SYNTHETIC = "synthetic"                      # artificial fixtures made in this repo

    @property
    def is_restricted(self) -> bool:
        return self in {AccessCategory.CREDENTIALED, AccessCategory.RESTRICTED}


class Split(str, enum.Enum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"
    UNASSIGNED = "unassigned"   # source provides no split for this sample


class TaskType(str, enum.Enum):
    VQA = "vqa"
    REPORT_GENERATION = "report_generation"
    LOCALIZATION = "localization"
    CLASSIFICATION = "classification"
    REPORT_EVALUATION = "report_evaluation"          # e.g. radiologist error annotations of candidate reports
    HALLUCINATION_DETECTION = "hallucination_detection"


# Fields that must be present (not None) for each task type.
TASK_REQUIRED_FIELDS: dict[TaskType, tuple[str, ...]] = {
    TaskType.VQA: ("question", "reference_answer"),
    TaskType.REPORT_GENERATION: ("reference_report",),
    TaskType.LOCALIZATION: ("bounding_boxes",),
    TaskType.CLASSIFICATION: ("clinical_claims",),
    TaskType.REPORT_EVALUATION: ("candidate_output", "error_annotations"),
    TaskType.HALLUCINATION_DETECTION: ("candidate_output", "hallucination_label"),
}
# Tasks that require an image reference (image_id or local path).
TASKS_REQUIRING_IMAGE = {TaskType.VQA, TaskType.LOCALIZATION, TaskType.CLASSIFICATION}

SPLIT_ALIASES = {
    "train": Split.TRAIN, "training": Split.TRAIN,
    "val": Split.VALIDATION, "valid": Split.VALIDATION, "validate": Split.VALIDATION,
    "validation": Split.VALIDATION, "dev": Split.VALIDATION,
    "test": Split.TEST, "testing": Split.TEST,
}


def normalize_split(raw: str | None) -> Split:
    """Map a source split label to the internal enum (unknown labels -> UNASSIGNED)."""
    if raw is None:
        return Split.UNASSIGNED
    return SPLIT_ALIASES.get(str(raw).strip().lower(), Split.UNASSIGNED)


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned box as provided by the source annotation."""

    label: str
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    coordinate_system: str = "pixel"      # "pixel" or "normalized" (0..1)
    annotator_id: str | None = None
    confidence: float | None = None

    def problems(self, image_width: float | None = None, image_height: float | None = None) -> list[str]:
        issues: list[str] = []
        coords = (self.x_min, self.y_min, self.x_max, self.y_max)
        if any(c is None for c in coords):
            return ["missing coordinate"]
        if any(c != c for c in coords):  # NaN
            return ["NaN coordinate"]
        if self.x_max <= self.x_min or self.y_max <= self.y_min:
            issues.append("non-positive width/height")
        if min(coords) < 0:
            issues.append("negative coordinate")
        if self.coordinate_system == "normalized" and max(coords) > 1.0:
            issues.append("normalized coordinate > 1")
        if self.coordinate_system == "pixel":
            if image_width is not None and self.x_max > image_width:
                issues.append("x_max beyond image width")
            if image_height is not None and self.y_max > image_height:
                issues.append("y_max beyond image height")
        if self.coordinate_system not in {"pixel", "normalized"}:
            issues.append(f"unknown coordinate system '{self.coordinate_system}'")
        return issues


@dataclass
class MedicalSample:
    """One record of the unified schema. See module docstring for semantics."""

    # --- provenance -------------------------------------------------------
    dataset_name: str
    dataset_version: str
    sample_id: str
    task_type: TaskType
    split: Split
    license_reference: str
    access_category: AccessCategory
    source_split: str | None = None            # split label exactly as given by the source
    # --- identity ---------------------------------------------------------
    patient_id: str | None = None
    study_id: str | None = None
    image_id: str | None = None
    local_image_path: str | None = None
    # --- content ----------------------------------------------------------
    modality: str | None = None                 # as stated by the source (per sample)
    modality_provenance: str | None = None      # how modality was determined
    anatomical_region: str | None = None
    question: str | None = None
    reference_answer: str | None = None
    answer_type: str | None = None              # e.g. "closed" / "open" (as given by source)
    reference_report: str | None = None
    clinical_claims: list[dict[str, Any]] | None = None
    bounding_boxes: list[BoundingBox] | None = None
    candidate_output: str | None = None         # model output under evaluation (report/answer)
    error_annotations: list[dict[str, Any]] | None = None
    hallucination_label: str | None = None
    annotation_source: str | None = None        # e.g. "radiologist", "automatic labeler", "synthetic"
    annotation_confidence: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    def missing_fields(self) -> list[str]:
        return [f.name for f in fields(self) if getattr(self, f.name) is None]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["task_type"] = self.task_type.value
        d["split"] = self.split.value
        d["access_category"] = self.access_category.value
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MedicalSample":
        data = dict(d)
        data["task_type"] = TaskType(data["task_type"])
        data["split"] = Split(data["split"])
        data["access_category"] = AccessCategory(data["access_category"])
        if data.get("bounding_boxes") is not None:
            data["bounding_boxes"] = [BoundingBox(**b) for b in data["bounding_boxes"]]
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown schema fields: {sorted(unknown)}")
        return cls(**data)

    def safe_summary(self) -> dict[str, Any]:
        """Content-free description safe to log even for restricted datasets."""
        return {
            "dataset": self.dataset_name,
            "task": self.task_type.value,
            "split": self.split.value,
            "has_image": self.local_image_path is not None,
            "n_missing_fields": len(self.missing_fields()),
        }


class SchemaError(ValueError):
    pass


def validate_sample(sample: MedicalSample) -> list[str]:
    """Return a list of schema problems (empty if valid)."""
    problems: list[str] = []
    for name in ("dataset_name", "dataset_version", "sample_id", "license_reference"):
        value = getattr(sample, name)
        if not isinstance(value, str) or not value.strip():
            problems.append(f"{name} must be a non-empty string")
    for name in TASK_REQUIRED_FIELDS.get(sample.task_type, ()):
        if getattr(sample, name) is None:
            problems.append(f"task '{sample.task_type.value}' requires field '{name}'")
    if sample.task_type in TASKS_REQUIRING_IMAGE and sample.image_id is None and sample.local_image_path is None:
        problems.append(f"task '{sample.task_type.value}' requires image_id or local_image_path")
    if sample.local_image_path is not None:
        p = sample.local_image_path
        if "\\" in p or p.startswith("/") or (len(p) > 1 and p[1] == ":") or ".." in Path(p).parts:
            problems.append("local_image_path must be a relative POSIX path inside the dataset root")
    if sample.annotation_confidence is not None and not (0.0 <= sample.annotation_confidence <= 1.0):
        problems.append("annotation_confidence must be within [0, 1]")
    if sample.bounding_boxes:
        for i, box in enumerate(sample.bounding_boxes):
            for issue in box.problems():
                problems.append(f"bounding_boxes[{i}]: {issue}")
    if sample.access_category == AccessCategory.SYNTHETIC and not sample.dataset_name.startswith("synthetic"):
        problems.append("synthetic samples must use a dataset_name starting with 'synthetic'")
    return problems


def require_task(samples: Iterable[MedicalSample], task: TaskType) -> Iterator[MedicalSample]:
    """Yield samples, raising if any belongs to a different task type."""
    for s in samples:
        if s.task_type != task:
            raise SchemaError(
                f"Sample {s.sample_id} is task '{s.task_type.value}', expected '{task.value}'. "
                "Task-specific datasets are not interchangeable."
            )
        yield s


def write_jsonl(samples: Iterable[MedicalSample], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for s in samples:
            fh.write(json.dumps(s.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> Iterator[MedicalSample]:
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield MedicalSample.from_dict(json.loads(line))
