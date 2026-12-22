"""MIMIC-Ext-MIMIC-CXR-VQA v1.0.0 adapter (credentialed; local authorized use only).

Written against the PUBLIC field list in the authors' README and tested only on synthetic
fixtures. Files: mimiccxrvqa/dataset/{train,valid,test}.json. The images belong to
MIMIC-CXR-JPG; the needed ones are stored in this dataset's folder under their original
paths (files/p<xx>/p<subject>/s<study>/<image>.jpg).

test.json is an official test split: it is skipped unless ``include_test=True``, which
needs Phase C approval. Answers come from report-derived scene graphs, not from reading
the image, and every sample says so.
"""

from __future__ import annotations

import json
from typing import Iterator

from ...preprocessing.text import canonical_yes_no
from ..schema import MedicalSample, TaskType, normalize_split
from .base import DatasetAdapter, register
from .mimic_cxr_jpg import image_relpath

DATA_SUBDIR = "mimiccxrvqa/dataset"
LABEL_SOURCE = {"test": "Chest ImaGenome gold scene graphs (annotators validated report sentences)"}


@register
class MIMICExtMIMICCXRVQAAdapter(DatasetAdapter):
    name = "mimic_ext_mimic_cxr_vqa"
    restricted = True

    def __init__(self, raw_dir, spec=None, include_test: bool = False) -> None:
        super().__init__(raw_dir, spec)
        self.files = ["train", "valid"] + (["test"] if include_test else [])

    def expected_files(self) -> list[str]:
        return [f"{DATA_SUBDIR}/{f}.json" for f in self.files]

    def iter_samples(self) -> Iterator[MedicalSample]:
        for f in self.files:
            path = self.raw_dir / DATA_SUBDIR / f"{f}.json"
            if not path.exists():
                continue
            for r in json.loads(path.read_text(encoding="utf-8")):
                answer = r.get("answer")
                answers = [str(a) for a in answer] if isinstance(answer, list) else [] if answer is None else [str(answer)]
                subject, study, image = (str(r[k]) if r.get(k) is not None else None for k in ("subject_id", "study_id", "image_id"))
                yes_no = len(answers) == 1 and canonical_yes_no(answers[0]) in ("yes", "no")
                yield MedicalSample(
                    dataset_name=self.dataset_name, dataset_version=self.dataset_version, sample_id=f"{self.name}:{f}:{r['idx']}",
                    task_type=TaskType.VQA, split=normalize_split(r.get("split") or f), source_split=f,
                    license_reference=self.license_reference, access_category=self.access_category,
                    patient_id=subject, study_id=study, image_id=image,
                    local_image_path=image_relpath(subject, study, image) if subject and study and image else None,
                    modality="X-ray", modality_provenance="dataset documentation: all images are chest radiographs", anatomical_region="chest",
                    question=r.get("question"), reference_answer=", ".join(answers) or None,
                    answer_type="closed" if r.get("semantic_type") == "verify" and yes_no else "open",
                    annotation_source=LABEL_SOURCE.get(f, "Chest ImaGenome silver scene graphs (automatic, report-derived)"),
                    extra={k: r.get(k) for k in ("semantic_type", "content_type", "template", "template_arguments")})
