"""PMC-VQA adapter (RadGenome/PMC-VQA; CC BY-SA per the authors' README).

Verified on the downloaded CSVs (2026-12-14): columns Figure_path, Question,
Answer, Choice A..D, Answer_label. Choices carry "A:" style prefixes. A few
rows have malformed Answer_label values (quote characters); they are kept and
flagged (``extra.answer_label_valid = False``), never repaired by guessing.
No per-sample modality: modality stays missing.
``local_image_path`` is ``images/<Figure_path>``; verified 2026-12-16 (all
149,075 referenced images present). Version 2 (train_2.csv, test_2.csv,
images_2.zip) is not read.
"""

from __future__ import annotations

import csv
from typing import Iterator

from ..schema import MedicalSample, Split, TaskType
from .base import DatasetAdapter, register

SPLIT_FILES = [("train.csv", Split.TRAIN, "train"), ("test.csv", Split.TEST, "test"),
               ("test_clean.csv", Split.TEST, "test_clean")]
VALID_LABELS = {"A", "B", "C", "D"}


@register
class PMCVQAAdapter(DatasetAdapter):
    name = "pmc_vqa"
    restricted = False
    default_license = "CC BY-SA (version unstated; authors' README)"
    image_subdir = "images"

    def expected_files(self) -> list[str]:
        return ["train.csv", "test.csv"]

    def iter_samples(self, files: list[str] | None = None) -> Iterator[MedicalSample]:
        for fname, split, source_split in SPLIT_FILES:
            if files and fname not in files:
                continue
            path = self.raw_dir / fname
            if not path.exists():
                continue
            with open(path, "r", encoding="utf-8", newline="") as fh:
                for idx, row in enumerate(csv.DictReader(fh)):
                    label = (row.get("Answer_label") or "").strip()
                    fig = (row.get("Figure_path") or "").strip()
                    yield MedicalSample(
                        dataset_name=self.dataset_name,
                        dataset_version=self.dataset_version,
                        sample_id=f"pmc_vqa:{source_split}:{idx:06d}",
                        task_type=TaskType.VQA,
                        split=split,
                        source_split=source_split,
                        license_reference=self.license_reference,
                        access_category=self.access_category,
                        image_id=fig or None,
                        local_image_path=f"{self.image_subdir}/{fig}" if fig else None,
                        modality=None,
                        modality_provenance="not provided by source",
                        question=(row.get("Question") or "").strip() or None,
                        reference_answer=(row.get("Answer") or "").strip() or None,
                        answer_type="multiple_choice",
                        annotation_source="auto-generated from PMC captions (Zhang et al.); test_clean manually checked",
                        extra={
                            "choices": {k: (row.get(f"Choice {k}") or "").strip() for k in "ABCD"},
                            "answer_label": label,
                            "answer_label_valid": label in VALID_LABELS,
                            "pmc_article": fig.split("_")[0] if "_" in fig else None,
                        },
                    )
