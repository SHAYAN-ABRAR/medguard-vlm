"""Chest ImaGenome v1.0.0 adapter (credentialed; local authorized use only).

Built from the PUBLIC documentation; tested only on synthetic fixtures.

Documented: silver_dataset/scene_graph/<dicom_id>_SceneGraph.json with keys
image_id, viewpoint, patient_id, study_id, objects, attributes, relationships;
silver_dataset/splits/{train,valid,test}.csv (exact names unverified) and
images_to_avoid.csv.

ASSUMPTION (verify on the first authorized run; the adapter counts schema
mismatches without printing content): each object carries ``bbox_name`` and
original-resolution coordinates ``original_x1/original_y1/original_x2/original_y2``.
Objects without them are skipped and counted, never guessed.
"""

from __future__ import annotations

import json
from typing import Iterator

from ..schema import BoundingBox, MedicalSample, TaskType, normalize_split
from ._tabular import find_ci, pick, read_csv, to_float
from .base import DatasetAdapter, register

ORIGINAL_KEYS = ("original_x1", "original_y1", "original_x2", "original_y2")


@register
class ChestImaGenomeAdapter(DatasetAdapter):
    name = "chest_imagenome"
    restricted = True

    def __init__(self, raw_dir, spec=None) -> None:
        super().__init__(raw_dir, spec)
        self.schema_mismatches = 0

    def expected_files(self) -> list[str]:
        return ["silver_dataset/scene_graph", "silver_dataset/splits"]

    def _splits(self) -> dict[str, str]:
        split_dir = find_ci(self.raw_dir, "silver_dataset/splits")
        out: dict[str, str] = {}
        if split_dir is None:
            return out
        for csv_path in sorted(split_dir.glob("*.csv")):
            if csv_path.stem.lower() == "images_to_avoid":
                continue
            for row in read_csv(csv_path):
                dicom = pick(row, "dicom_id", "image_id")
                if dicom:
                    out[dicom] = csv_path.stem
        return out

    def _avoid(self) -> set[str]:
        path = find_ci(self.raw_dir, "silver_dataset/splits/images_to_avoid.csv")
        return {pick(r, "dicom_id") for r in read_csv(path)} - {None} if path else set()

    def iter_samples(self) -> Iterator[MedicalSample]:
        graph_dir = find_ci(self.raw_dir, "silver_dataset/scene_graph")
        if graph_dir is None:
            return
        splits = self._splits()
        avoid = self._avoid()
        for path in sorted(graph_dir.glob("*_SceneGraph.json")):
            with open(path, "r", encoding="utf-8") as fh:
                graph = json.load(fh)
            dicom = str(graph.get("image_id") or path.name.replace("_SceneGraph.json", ""))
            boxes = []
            for obj in graph.get("objects") or []:
                coords = [to_float(obj.get(k)) for k in ORIGINAL_KEYS]
                if obj.get("bbox_name") is None or any(c is None for c in coords):
                    self.schema_mismatches += 1
                    continue
                boxes.append(BoundingBox(label=str(obj["bbox_name"]), x_min=coords[0], y_min=coords[1],
                                         x_max=coords[2], y_max=coords[3], coordinate_system="pixel"))
            raw_split = splits.get(dicom)
            yield MedicalSample(
                dataset_name=self.dataset_name, dataset_version=self.dataset_version,
                sample_id=f"chest_imagenome:{dicom}", task_type=TaskType.LOCALIZATION,
                split=normalize_split(raw_split), source_split=raw_split,
                license_reference=self.license_reference, access_category=self.access_category,
                patient_id=str(graph["patient_id"]) if graph.get("patient_id") is not None else None,
                study_id=str(graph["study_id"]) if graph.get("study_id") is not None else None,
                image_id=dicom, local_image_path=None,  # pixels live in MIMIC-CXR(-JPG); joined later by dicom_id
                modality="X-ray", modality_provenance="dataset documentation: frontal chest radiographs",
                anatomical_region="chest", bounding_boxes=boxes,
                annotation_source="Chest ImaGenome silver scene graph (automatic pipeline)",
                extra={"viewpoint": graph.get("viewpoint"), "in_images_to_avoid": dicom in avoid,
                       "n_attributes": len(graph.get("attributes") or []),
                       "n_relationships": len(graph.get("relationships") or [])},
            )
