"""VQA-RAD adapter (OSF project 89kps, CC0 1.0).

Source facts used (verified on the downloaded JSON, 2026-12-14):
* One JSON list of QA records with fields qid, phrase_type, qid_linked_id,
  image_case_url, image_name, image_organ, evaluation, question,
  question_rephrase, question_relation, question_frame, question_type,
  answer, answer_type.
* ``phrase_type`` values starting with ``test`` mark the official test split;
  everything else is training data. There is no validation split.
* ``answer_type`` has inconsistent whitespace (e.g. "CLOSED "): normalized to
  lower-case; the raw value is preserved in ``extra``.
* No patient identifiers. ``image_case_url`` points to the MedPix case; images
  connected through a shared case URL are grouped into a derived
  ``case_group`` (documented derivation, not a patient ID).
* No per-sample modality field. Chest X-ray status is derived from the
  dataset's own MODALITY questions about the same image, with provenance.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Iterator

from ..schema import MedicalSample, Split, TaskType
from .base import DatasetAdapter, register

IMAGE_DIR = "VQA_RAD Image Folder"
JSON_NAME = "VQA_RAD Dataset Public.json"
REGION_MAP = {"CHEST": "chest", "HEAD": "head", "ABD": "abdomen"}

# Modality vocabulary used to interpret the dataset's own modality QA.
_XRAY_STRICT = r"x-?\s?rays?|xrays?|radiograph\w*|plain\s+film|cxr|xr"
_XRAY_VIEW = r"\bpa\b|\bap\b|\bfilm\b"          # radiographic view terms: positive-only cues
_OTHER = {
    "CT": r"\bct\b|computed\s+tomograph\w*|cat\s+scan",
    "MRI": r"\bmri\b|\bmr\b|magnetic\s+resonance|\bt1\b|\bt2\b|flair",
    "ultrasound": r"ultrasound|sonograph\w*|\bus\b",
}
_YES, _NO = {"yes"}, {"no"}


def _norm(text: str | None) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def modality_evidence(records: list[dict]) -> dict[str, dict[str, int]]:
    """Per-image counts of modality evidence from MODALITY-type questions."""
    ev: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in records:
        if "MODALITY" not in str(r.get("question_type", "")).upper():
            continue
        img, q, a = r["image_name"], _norm(r.get("question")), _norm(r.get("answer"))
        if a in _YES | _NO:
            yes = a in _YES
            if re.search(_XRAY_STRICT, q):
                ev[img]["xray_pos" if yes else "xray_neg"] += 1
            elif re.search(_XRAY_VIEW, q) and yes:
                ev[img]["xray_pos"] += 1
            for mod, pat in _OTHER.items():
                if re.search(pat, q):
                    ev[img][f"{mod}_pos" if yes else f"{mod}_neg"] += 1
        else:  # open answer naming a modality
            if re.search(_XRAY_STRICT, a) or re.search(_XRAY_VIEW, a):
                ev[img]["xray_pos"] += 1
            for mod, pat in _OTHER.items():
                if re.search(pat, a):
                    ev[img][f"{mod}_pos"] += 1
    return {k: dict(v) for k, v in ev.items()}


def resolve_cxr_status(organ: str, ev: dict[str, int] | None) -> tuple[str, str | None, str]:
    """Return (cxr_status, modality, provenance) for an image.

    cxr_status: corroborated | uncorroborated | conflicting | not_chest
    """
    if organ != "CHEST":
        return "not_chest", None, "not stated by source (non-chest image; modality not derived)"
    ev = ev or {}
    other_pos = {k[:-4]: v for k, v in ev.items() if k.endswith("_pos") and not k.startswith("xray")}
    if other_pos or ev.get("xray_neg"):
        mods = sorted(other_pos) or ["not-x-ray"]
        return ("conflicting", None,
                f"derived: dataset MODALITY QA conflicts with chest radiograph ({', '.join(mods)}); modality left missing")
    if ev.get("xray_pos"):
        return ("corroborated", "X-ray",
                f"derived: {ev['xray_pos']} dataset MODALITY QA answer(s) about this image indicate radiograph")
    return ("uncorroborated", None,
            "not stated per image; organ=CHEST and Lau et al. (2018) describe chest images as radiographs")


def case_groups(records: list[dict]) -> dict[str, str]:
    """Union-find over images sharing a MedPix case URL -> stable group IDs."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    by_case: dict[str, list[str]] = defaultdict(list)
    for r in records:
        by_case[r.get("image_case_url") or f"nocase:{r['image_name']}"].append(r["image_name"])
    for imgs in by_case.values():
        for other in imgs[1:]:
            ra, rb = find(imgs[0]), find(other)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    return {img: f"casegroup:{find(img)}" for img in {r["image_name"] for r in records}}


@register
class VQARADAdapter(DatasetAdapter):
    name = "vqa_rad"
    restricted = False
    default_license = "CC0 1.0 Universal (https://creativecommons.org/publicdomain/zero/1.0/legalcode)"

    def expected_files(self) -> list[str]:
        return [JSON_NAME, IMAGE_DIR]

    def load_records(self) -> list[dict]:
        with open(self.raw_dir / JSON_NAME, "r", encoding="utf-8") as fh:
            return json.load(fh)

    def iter_samples(self) -> Iterator[MedicalSample]:
        records = self.load_records()
        evidence = modality_evidence(records)
        groups = case_groups(records)
        for idx, r in enumerate(records):
            phrase_type = str(r.get("phrase_type", "")).strip()
            split = Split.TEST if phrase_type.lower().startswith("test") else Split.TRAIN
            organ = str(r.get("image_organ", "")).strip().upper()
            status, modality, provenance = resolve_cxr_status(organ, evidence.get(r["image_name"]))
            rephrase = r.get("question_rephrase")
            raw_answer_type = r.get("answer_type")
            yield MedicalSample(
                dataset_name=self.dataset_name,
                dataset_version=self.dataset_version,
                sample_id=f"vqa_rad:{idx:05d}:{r.get('qid')}",
                task_type=TaskType.VQA,
                split=split,
                source_split=phrase_type or None,
                license_reference=self.license_reference,
                access_category=self.access_category,
                patient_id=None,          # not distributed by the source
                study_id=None,            # not distributed by the source
                image_id=r["image_name"],
                local_image_path=f"{IMAGE_DIR}/{r['image_name']}",
                modality=modality,
                modality_provenance=provenance,
                anatomical_region=REGION_MAP.get(organ),
                question=(r.get("question") or "").strip() or None,
                reference_answer=(str(r.get("answer")).strip() if r.get("answer") is not None else None),
                answer_type=str(raw_answer_type).strip().lower() if raw_answer_type else None,
                annotation_source="clinician-generated QA (VQA-RAD, Lau et al. 2018)",
                extra={
                    "qid": r.get("qid"),
                    "phrase_type": phrase_type,
                    "question_type": str(r.get("question_type", "")).strip(),
                    "question_rephrase": None if rephrase in (None, "", "NULL") else rephrase,
                    "qid_linked_id": r.get("qid_linked_id"),
                    "question_relation": r.get("question_relation"),
                    "question_frame": r.get("question_frame"),
                    "evaluation": r.get("evaluation"),
                    "raw_answer_type": raw_answer_type,
                    "medpix_case_url": r.get("image_case_url"),
                    "case_group": groups.get(r["image_name"]),
                    "cxr_status": status,
                    "image_organ_raw": r.get("image_organ"),
                },
            )
