"""VinDr-CXR v1.0.0 adapter (credentialed; local authorized use only).

Documented: annotations/annotations_{train,test}.csv (image_id, rad_id (train
only), class_name, x_min, y_min, x_max, y_max) and image_labels_*.csv;
images {train,test}/<image_id>.dicom. Folder capitalisation differs between
sources, so paths are resolved case-insensitively.

"No finding" rows carry no coordinates: an image whose readers only report
"No finding" gets ``bounding_boxes=[]`` (annotated, empty) - distinct from
``None`` (not annotated). Patient IDs were removed by the provider.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterator

from ..schema import BoundingBox, MedicalSample, Split, TaskType
from ._tabular import find_ci, pick, read_csv, to_float
from .base import DatasetAdapter, register

SPLITS = {"train": Split.TRAIN, "test": Split.TEST}


@register
class VinDrCXRAdapter(DatasetAdapter):
    name = "vindr_cxr"
    restricted = True

    def expected_files(self) -> list[str]:
        return ["annotations"]

    def iter_samples(self) -> Iterator[MedicalSample]:
        for split_name, split in SPLITS.items():
            ann_path = find_ci(self.raw_dir, f"annotations/annotations_{split_name}.csv")
            if ann_path is None:
                continue
            boxes: dict[str, list[BoundingBox]] = defaultdict(list)
            no_finding_readers: dict[str, set[str]] = defaultdict(set)
            readers: dict[str, set[str]] = defaultdict(set)
            for row in read_csv(ann_path):
                image_id = pick(row, "image_id")
                if image_id is None:
                    continue
                rad = pick(row, "rad_id") or "consensus"
                readers[image_id].add(rad)
                label = pick(row, "class_name") or "UNKNOWN"
                coords = [to_float(pick(row, k)) for k in ("x_min", "y_min", "x_max", "y_max")]
                if any(c is None for c in coords):
                    if label.lower() == "no finding":
                        no_finding_readers[image_id].add(rad)
                    continue
                boxes[image_id].append(BoundingBox(label=label, x_min=coords[0], y_min=coords[1], x_max=coords[2],
                                                   y_max=coords[3], coordinate_system="pixel", annotator_id=rad))
            image_dir = find_ci(self.raw_dir, split_name)
            for image_id in sorted(readers):
                rel = None
                if image_dir is not None:
                    rel = f"{image_dir.name}/{image_id}.dicom"
                yield MedicalSample(
                    dataset_name=self.dataset_name, dataset_version=self.dataset_version,
                    sample_id=f"vindr_cxr:{split_name}:{image_id}", task_type=TaskType.LOCALIZATION,
                    split=split, source_split=split_name,
                    license_reference=self.license_reference, access_category=self.access_category,
                    patient_id=None, study_id=None, image_id=image_id, local_image_path=rel,
                    modality="X-ray", modality_provenance="dataset documentation: adult chest radiographs",
                    anatomical_region="chest", bounding_boxes=boxes.get(image_id, []),
                    annotation_source=("radiologists (3 independent readers)" if split is Split.TRAIN
                                       else "radiologists (5-reader consensus)"),
                    extra={"n_readers": len(readers[image_id]),
                           "readers_reporting_no_finding": len(no_finding_readers[image_id])},
                )
