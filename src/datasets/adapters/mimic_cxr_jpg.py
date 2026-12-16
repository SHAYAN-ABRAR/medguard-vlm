"""MIMIC-CXR-JPG v2.1.0 adapter (credentialed; local authorized use only).

Implemented against the PUBLIC documentation schema and tested only on
synthetic fixtures. Never run on real data inside a hosted assistant.

Files (documented): mimic-cxr-2.0.0-split.csv.gz (dicom_id, study_id,
subject_id, split), mimic-cxr-2.0.0-metadata.csv.gz (dicom_id, ViewPosition,
Rows, Columns, ...), mimic-cxr-2.0.0-chexpert.csv.gz (subject_id, study_id +
14 labels: 1.0 positive, 0.0 negative, -1.0 uncertain, blank = not mentioned).
Images: files/p<first 2 digits>/p<subject_id>/s<study_id>/<dicom_id>.jpg.
Reports (optional) come from the separate MIMIC-CXR project:
<reports_dir>/files/p<xx>/p<subject_id>/s<study_id>.txt.

Blank CheXpert labels stay missing (absent from ``clinical_claims``); they are
never converted to negatives.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from ..schema import MedicalSample, TaskType, normalize_split
from ._tabular import find_ci, pick, read_csv, to_float
from .base import DatasetAdapter, register

SPLIT_CSV = "mimic-cxr-2.0.0-split.csv.gz"
META_CSV = "mimic-cxr-2.0.0-metadata.csv.gz"
LABEL_CSV = "mimic-cxr-2.0.0-chexpert.csv.gz"
ID_COLUMNS = {"subject_id", "study_id", "dicom_id"}
LABEL_STATUS = {1.0: "positive", 0.0: "negative", -1.0: "uncertain"}


def image_relpath(subject_id: str, study_id: str, dicom_id: str) -> str:
    return f"files/p{subject_id[:2]}/p{subject_id}/s{study_id}/{dicom_id}.jpg"


@register
class MIMICCXRJPGAdapter(DatasetAdapter):
    name = "mimic_cxr_jpg"
    restricted = True

    def __init__(self, raw_dir, spec=None, reports_dir: str | Path | None = None) -> None:
        super().__init__(raw_dir, spec)
        self.reports_dir = Path(reports_dir) if reports_dir else None

    def expected_files(self) -> list[str]:
        return [SPLIT_CSV, LABEL_CSV]

    def _labels(self) -> dict[str, list[dict]]:
        path = find_ci(self.raw_dir, LABEL_CSV, LABEL_CSV[:-3])
        out: dict[str, list[dict]] = {}
        if path is None:
            return out
        for row in read_csv(path):
            study = pick(row, "study_id")
            if study is None:
                continue
            claims = []
            for col, val in row.items():
                if col is None or col.lower() in ID_COLUMNS:
                    continue
                num = to_float(val)
                if num in LABEL_STATUS:
                    claims.append({"finding": col, "status": LABEL_STATUS[num],
                                   "negated": num == 0.0, "uncertain": num == -1.0})
            out[study] = claims
        return out

    def _meta(self) -> dict[str, dict]:
        path = find_ci(self.raw_dir, META_CSV, META_CSV[:-3])
        if path is None:
            return {}
        return {pick(r, "dicom_id"): {"view_position": pick(r, "ViewPosition"),
                                      "rows": pick(r, "Rows"), "columns": pick(r, "Columns")}
                for r in read_csv(path) if pick(r, "dicom_id")}

    def _report(self, subject_id: str, study_id: str) -> str | None:
        if not self.reports_dir:
            return None
        path = self.reports_dir / "files" / f"p{subject_id[:2]}" / f"p{subject_id}" / f"s{study_id}.txt"
        return path.read_text(encoding="utf-8").strip() if path.exists() else None

    def iter_samples(self) -> Iterator[MedicalSample]:
        split_path = find_ci(self.raw_dir, SPLIT_CSV, SPLIT_CSV[:-3])
        if split_path is None:
            return
        labels = self._labels()
        meta = self._meta()
        for row in read_csv(split_path):
            dicom_id, study_id, subject_id = pick(row, "dicom_id"), pick(row, "study_id"), pick(row, "subject_id")
            if not (dicom_id and study_id and subject_id):
                continue
            raw_split = pick(row, "split")
            report = self._report(subject_id, study_id)
            claims = labels.get(study_id)
            common = dict(
                dataset_name=self.dataset_name, dataset_version=self.dataset_version,
                split=normalize_split(raw_split), source_split=raw_split,
                license_reference=self.license_reference, access_category=self.access_category,
                patient_id=subject_id, study_id=study_id, image_id=dicom_id,
                local_image_path=image_relpath(subject_id, study_id, dicom_id),
                modality="X-ray", modality_provenance="dataset documentation: all images are chest radiographs",
                anatomical_region="chest",
                extra={"view_position": (meta.get(dicom_id) or {}).get("view_position")},
            )
            if claims is not None:
                yield MedicalSample(sample_id=f"mimic_cxr_jpg:cls:{dicom_id}", task_type=TaskType.CLASSIFICATION,
                                    clinical_claims=claims, reference_report=report,
                                    annotation_source="CheXpert labeler (automatic, report-derived)", **common)
            if report is not None:
                yield MedicalSample(sample_id=f"mimic_cxr_jpg:rep:{dicom_id}", task_type=TaskType.REPORT_GENERATION,
                                    reference_report=report, annotation_source="radiologist report (MIMIC-CXR)",
                                    **common)
