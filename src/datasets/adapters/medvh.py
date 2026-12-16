"""MedVH v1.0.1 adapter (credentialed; local authorized use only).

Documented layout: MedVH/multi_choices/<task>/test_*_src.json and
MedVH/text_generation/<task>/..., images medvh_<id>.jpg next to the JSON.
JSON keys (documented): question_id, img_id, question, img_name, choices,
correct_answer. Text-generation tasks may use different keys: records without
a reference answer are counted (``unparsed_records``) and skipped, never
filled in.
"""

from __future__ import annotations

import json
from typing import Iterator

from ..schema import MedicalSample, Split, TaskType
from ._tabular import find_ci
from .base import DatasetAdapter, register


@register
class MedVHAdapter(DatasetAdapter):
    name = "medvh"
    restricted = True

    def __init__(self, raw_dir, spec=None) -> None:
        super().__init__(raw_dir, spec)
        self.unparsed_records = 0

    def expected_files(self) -> list[str]:
        return ["MedVH"]

    def iter_samples(self) -> Iterator[MedicalSample]:
        root = find_ci(self.raw_dir, "MedVH")
        if root is None:
            return
        for json_path in sorted(root.rglob("test_*_src.json")):
            family = json_path.parent.parent.name          # multi_choices | text_generation
            task = json_path.parent.name                    # e.g. wrongful_image, baseline_cli
            with open(json_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            records = data if isinstance(data, list) else list(data.values()) if isinstance(data, dict) else []
            for rec in records:
                if not isinstance(rec, dict) or rec.get("correct_answer") is None or rec.get("question") is None:
                    self.unparsed_records += 1
                    continue
                img = rec.get("img_name")
                rel = json_path.parent.relative_to(self.raw_dir).as_posix() + f"/{img}" if img else None
                yield MedicalSample(
                    dataset_name=self.dataset_name, dataset_version=self.dataset_version,
                    sample_id=f"medvh:{task}:{rec.get('question_id')}", task_type=TaskType.VQA,
                    split=Split.TEST, source_split="test",
                    license_reference=self.license_reference, access_category=self.access_category,
                    image_id=str(rec.get("img_id")) if rec.get("img_id") is not None else None,
                    local_image_path=rel, question=str(rec["question"]),
                    reference_answer=str(rec["correct_answer"]), answer_type="multiple_choice",
                    annotation_source="MedVH benchmark construction (Gu et al.)",
                    extra={"medvh_family": family, "medvh_task": task,
                           "is_baseline_variant": task.startswith("baseline_"),
                           "choices": rec.get("choices")},
                )
