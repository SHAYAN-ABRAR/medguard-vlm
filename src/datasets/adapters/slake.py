"""SLAKE adapter (BoKelvin/SLAKE, CC BY 4.0 per the authors' HF card).

Verified on the downloaded release (2026-12-14):
* train.json / validation.json / test.json, fields: img_id, img_name, question,
  answer, q_lang, location, modality, answer_type, base_type, content_type,
  triple, qid.
* Images at imgs/<folder>/source.jpg with detection.json = list of
  {label: [x, y, w, h]} (all 1,622 boxes consistent with x,y,width,height in
  pixel coordinates, none with x1,y1,x2,y2 semantics).
* Per-sample ``modality`` (CT / MRI / X-Ray) and ``location``.
* Images are shared across official splits (train/validation/test overlap),
  contrary to the paper's image-level split: localization samples for images
  in more than one split are marked UNASSIGNED.
"""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Iterator

from ..schema import BoundingBox, MedicalSample, Split, TaskType, normalize_split
from .base import DatasetAdapter, register

SPLIT_FILES = {"train": "train.json", "validation": "validation.json", "test": "test.json"}
LEGACY_SPLIT_FILES = {"validation": "validate.json"}


@register
class SLAKEAdapter(DatasetAdapter):
    name = "slake"
    restricted = False
    default_license = "CC BY 4.0 (authors' Hugging Face card)"

    def expected_files(self) -> list[str]:
        return ["train.json", "test.json", "imgs"]

    def _split_file(self, split: str):
        path = self.raw_dir / SPLIT_FILES[split]
        if not path.exists() and split in LEGACY_SPLIT_FILES:
            path = self.raw_dir / LEGACY_SPLIT_FILES[split]
        return path

    def load_split(self, split: str) -> list[dict]:
        path = self._split_file(split)
        if not path.exists():
            return []
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    def iter_samples(self, include_localization: bool = True) -> Iterator[MedicalSample]:
        image_splits: dict[str, set[str]] = defaultdict(set)
        image_meta: dict[str, dict] = {}
        for split in SPLIT_FILES:
            for r in self.load_split(split):
                img = r["img_name"]
                image_splits[img].add(split)
                image_meta.setdefault(img, {"modality": r.get("modality"), "location": r.get("location"),
                                            "img_id": r.get("img_id")})
                yield MedicalSample(
                    dataset_name=self.dataset_name,
                    dataset_version=self.dataset_version,
                    sample_id=f"slake:{split}:{r.get('qid')}",
                    task_type=TaskType.VQA,
                    split=normalize_split(split),
                    source_split=split,
                    license_reference=self.license_reference,
                    access_category=self.access_category,
                    image_id=img,
                    local_image_path=f"imgs/{img}",
                    modality=r.get("modality") or None,
                    modality_provenance="source field 'modality'" if r.get("modality") else None,
                    anatomical_region=r.get("location") or None,
                    question=(r.get("question") or "").strip() or None,
                    reference_answer=str(r.get("answer")).strip() if r.get("answer") is not None else None,
                    answer_type=str(r.get("answer_type")).strip().lower() if r.get("answer_type") else None,
                    annotation_source="SLAKE annotators (Liu et al. 2021)",
                    extra={
                        "qid": r.get("qid"),
                        "img_id": r.get("img_id"),
                        "q_lang": r.get("q_lang"),
                        "content_type": r.get("content_type"),
                        "base_type": r.get("base_type"),
                        "triple": r.get("triple"),
                    },
                )
        if not include_localization:
            return
        for img, splits in sorted(image_splits.items()):
            det_path = self.raw_dir / "imgs" / img.rsplit("/", 1)[0] / "detection.json"
            if not det_path.exists():
                continue  # boxes not provided -> no localization sample (never invented)
            with open(det_path, "r", encoding="utf-8") as fh:
                items = json.load(fh)
            boxes = []
            for item in items:
                for label, coords in item.items():
                    x, y, w, h = (float(c) for c in coords)
                    boxes.append(BoundingBox(label=label, x_min=x, y_min=y, x_max=x + w, y_max=y + h,
                                             coordinate_system="pixel"))
            split_label = next(iter(splits)) if len(splits) == 1 else None
            meta = image_meta[img]
            yield MedicalSample(
                dataset_name=self.dataset_name,
                dataset_version=self.dataset_version,
                sample_id=f"slake:det:{img}",
                task_type=TaskType.LOCALIZATION,
                split=normalize_split(split_label) if split_label else Split.UNASSIGNED,
                source_split=",".join(sorted(splits)),
                license_reference=self.license_reference,
                access_category=self.access_category,
                image_id=img,
                local_image_path=f"imgs/{img}",
                modality=meta["modality"],
                modality_provenance="source field 'modality' (from QA records of this image)",
                anatomical_region=meta["location"],
                bounding_boxes=boxes,
                annotation_source="SLAKE detection.json (dataset annotators)",
                extra={"img_id": meta["img_id"], "box_format_source": "x,y,width,height (pixels)",
                       "image_in_multiple_splits": len(splits) > 1},
            )
