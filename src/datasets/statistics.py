"""Aggregate dataset statistics (non-identifying; safe for reports)."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from ..preprocessing.text import is_yes_no_reference, normalize_answer
from .schema import MedicalSample, TaskType


def _counter(values) -> dict[str, int]:
    return dict(sorted(Counter("<missing>" if v is None else str(v) for v in values).items()))


def dataset_statistics(samples: list[MedicalSample]) -> dict[str, Any]:
    stats: dict[str, Any] = {"n_samples": len(samples)}
    stats["by_task"] = _counter(s.task_type.value for s in samples)
    stats["by_split"] = _counter(s.split.value for s in samples)
    stats["by_source_split"] = _counter(s.source_split for s in samples)
    stats["by_modality"] = _counter(s.modality for s in samples)
    stats["by_region"] = _counter(s.anatomical_region for s in samples)
    stats["n_distinct_images"] = len({s.local_image_path or s.image_id for s in samples
                                      if (s.local_image_path or s.image_id)})
    stats["n_patients"] = len({s.patient_id for s in samples if s.patient_id}) or None
    stats["n_studies"] = len({s.study_id for s in samples if s.study_id}) or None
    vqa = [s for s in samples if s.task_type == TaskType.VQA]
    if vqa:
        stats["vqa_answer_type"] = _counter(s.answer_type for s in vqa)
        lang = [s.extra.get("q_lang") for s in vqa if s.extra.get("q_lang")]
        if lang:
            stats["vqa_language"] = _counter(lang)
        yn = [normalize_answer(s.reference_answer) for s in vqa if is_yes_no_reference(s.reference_answer)]
        stats["vqa_yes_no_questions"] = len(yn)
        stats["vqa_yes_fraction"] = round(sum(a == "yes" for a in yn) / len(yn), 4) if yn else None
        q_len = [len((s.question or "").split()) for s in vqa]
        stats["question_length_words"] = {"mean": round(float(np.mean(q_len)), 2), "median": float(np.median(q_len))}
        per_image = Counter(s.local_image_path or s.image_id for s in vqa)
        stats["questions_per_image"] = {"mean": round(float(np.mean(list(per_image.values()))), 2),
                                        "max": max(per_image.values())}
        qtypes = [s.extra.get("question_type") or s.extra.get("content_type") for s in vqa]
        if any(qtypes):
            stats["question_type_top10"] = dict(Counter(q for q in qtypes if q).most_common(10))
    boxes = [s for s in samples if s.bounding_boxes is not None]
    if boxes:
        stats["localization_images"] = len(boxes)
        stats["n_boxes"] = sum(len(s.bounding_boxes) for s in boxes)
        stats["images_annotated_empty"] = sum(1 for s in boxes if len(s.bounding_boxes) == 0)
        stats["box_labels_top10"] = dict(Counter(b.label for s in boxes for b in s.bounding_boxes).most_common(10))
    stats["fields_always_missing"] = sorted(
        name for name in ("patient_id", "study_id", "modality", "anatomical_region", "reference_report",
                          "bounding_boxes", "clinical_claims")
        if all(getattr(s, name) is None for s in samples)
    )
    return stats
