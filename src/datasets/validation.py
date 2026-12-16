"""Data integrity and leakage validation.

Checks (each returns a ``CheckResult``):
  schema validity, duplicate sample IDs, missing image files, corrupted
  images, exact duplicate images (SHA-256), potential near-duplicates
  (perceptual hash), split overlap by image / content hash / patient / study /
  derived case group, patient-level limitation, annotation validity (boxes vs
  image size, empty answers), image-report/question consistency (orphan or
  unreferenced images), and modality consistency.

Restricted datasets: results contain counts only; identifiers are withheld.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from ..preprocessing.images import perceptual_hash, verify_image
from ..utils.hashing import sha256_file
from ..utils.privacy import aggregate_only
from .schema import MedicalSample, Split, TaskType, validate_sample

PASS, WARN, FAIL, NA, LIMITATION = "PASS", "WARN", "FAIL", "NOT_APPLICABLE", "LIMITATION"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".dcm", ".dicom"}


@dataclass
class CheckResult:
    check: str
    status: str
    count: int | None
    detail: str
    examples: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ImageRecord:
    key: str
    path: Path
    exists: bool
    ok: bool | None = None
    width: int | None = None
    height: int | None = None
    sha256: str | None = None
    phash: str | None = None
    error: str | None = None


def _popcount64(x: np.ndarray) -> np.ndarray:
    return np.unpackbits(x.view(np.uint8).reshape(*x.shape, 8), axis=-1).sum(axis=-1)


def near_duplicate_pairs(hashes: list[str], threshold: int, chunk: int = 512) -> list[tuple[int, int, int]]:
    """All index pairs (i<j) whose 64-bit perceptual hashes differ in <= threshold bits."""
    if len(hashes) < 2:
        return []
    arr = np.array([int(h, 16) for h in hashes], dtype=np.uint64)
    chunk = min(chunk, max(1, 2**24 // len(arr)))  # keep each block's temporaries near 128 MB
    pairs: list[tuple[int, int, int]] = []
    for start in range(0, len(arr), chunk):
        block = arr[start:start + chunk]
        dist = _popcount64(block[:, None] ^ arr[None, :])
        ii, jj = np.nonzero(dist <= threshold)
        for i, j in zip(ii.tolist(), jj.tolist()):
            gi = start + i
            if gi < j:
                pairs.append((gi, j, int(dist[i, j])))
    return pairs


class DatasetValidator:
    def __init__(self, samples: list[MedicalSample], raw_dir: Path | None, dataset: str, restricted: bool,
                 near_dup_threshold: int = 4, scan_unreferenced: bool = True, images_available: bool = True) -> None:
        self.samples = samples
        # images_available=False (e.g. metadata-only download): image checks report NOT_APPLICABLE
        self.raw_dir = Path(raw_dir) if (raw_dir and images_available) else None
        self.images_available = images_available
        self.dataset = dataset
        self.restricted = restricted
        self.near_dup_threshold = near_dup_threshold
        self.scan_unreferenced = scan_unreferenced
        self._images: dict[str, ImageRecord] | None = None

    # ------------------------------------------------------------------
    def _ex(self, items: Iterable) -> str:
        return aggregate_only(sorted(map(str, items)), self.restricted)

    def images(self) -> dict[str, ImageRecord]:
        if self._images is not None:
            return self._images
        recs: dict[str, ImageRecord] = {}
        if self.raw_dir is None:
            self._images = recs
            return recs
        for s in self.samples:
            key = s.local_image_path
            if key is None or key in recs:
                continue
            path = self.raw_dir / key
            rec = ImageRecord(key=key, path=path, exists=path.exists())
            if rec.exists and path.suffix.lower() not in {".dcm", ".dicom"}:
                chk = verify_image(path)
                rec.ok, rec.width, rec.height, rec.error = chk.ok, chk.width, chk.height, chk.error
                rec.sha256 = sha256_file(path)
                if chk.ok:
                    rec.phash = perceptual_hash(path)
            elif rec.exists:
                rec.sha256 = sha256_file(path)
            recs[key] = rec
        self._images = recs
        return recs

    # ------------------------------------------------------------------
    def check_schema(self) -> CheckResult:
        bad = Counter()
        for s in self.samples:
            for p in validate_sample(s):
                bad[p] += 1
        n = sum(bad.values())
        detail = "; ".join(f"{k} x{v}" for k, v in bad.most_common(5)) or "all samples valid"
        return CheckResult("schema_validity", FAIL if n else PASS, n, detail)

    def check_duplicate_sample_ids(self) -> CheckResult:
        counts = Counter(s.sample_id for s in self.samples)
        dups = [k for k, v in counts.items() if v > 1]
        return CheckResult("duplicate_sample_ids", FAIL if dups else PASS, len(dups),
                           f"{len(counts)} unique IDs over {len(self.samples)} samples", self._ex(dups))

    def check_missing_images(self) -> CheckResult:
        if not self.images_available:
            return CheckResult("missing_image_files", NA, None,
                               "images not downloaded (metadata-only acquisition); image checks not run")
        imgs = self.images()
        refs = [s for s in self.samples if s.local_image_path is not None]
        if not refs:
            return CheckResult("missing_image_files", NA, None, "no local image paths in samples")
        missing = [k for k, r in imgs.items() if not r.exists]
        return CheckResult("missing_image_files", FAIL if missing else PASS, len(missing),
                           f"{len(imgs)} distinct referenced images", self._ex(missing))

    def check_corrupted_images(self) -> CheckResult:
        if not self.images_available:
            return CheckResult("corrupted_images", NA, None, "images not downloaded")
        imgs = [r for r in self.images().values() if r.exists and r.ok is not None]
        if not imgs:  # nothing decoded: a PASS here would claim a check that never ran
            n_undecoded = sum(1 for r in self.images().values() if r.exists)
            detail = (f"{n_undecoded} DICOM file(s) present but not decoded (no DICOM reader in this pipeline)"
                      if n_undecoded else "no local image files referenced")
            return CheckResult("corrupted_images", NA, None, detail)
        bad = [r.key for r in imgs if not r.ok]
        return CheckResult("corrupted_images", FAIL if bad else PASS, len(bad),
                           f"{len(imgs)} images fully decoded", self._ex(bad))

    def check_exact_duplicates(self) -> CheckResult:
        if not self.images_available:
            return CheckResult("exact_duplicate_images_sha256", NA, None, "images not downloaded")
        by_hash: dict[str, list[str]] = defaultdict(list)
        for r in self.images().values():
            if r.sha256:
                by_hash[r.sha256].append(r.key)
        if not by_hash:
            return CheckResult("exact_duplicate_images_sha256", NA, None, "no local image files hashed")
        groups = [v for v in by_hash.values() if len(v) > 1]
        n_files = sum(len(g) for g in groups)
        return CheckResult("exact_duplicate_images_sha256", WARN if groups else PASS, len(groups),
                           f"{len(groups)} groups / {n_files} files with identical bytes under different paths",
                           self._ex(["|".join(sorted(g)) for g in groups]))

    def check_near_duplicates(self) -> CheckResult:
        recs = [r for r in self.images().values() if r.phash]
        if len(recs) < 2:
            return CheckResult("near_duplicate_images_phash", NA, None, "fewer than 2 hashable images")
        pairs = near_duplicate_pairs([r.phash for r in recs], self.near_dup_threshold)
        pairs = [(i, j, d) for i, j, d in pairs if recs[i].sha256 != recs[j].sha256]
        split_of = self._image_splits()
        cross = [(i, j, d) for i, j, d in pairs if split_of.get(recs[i].key, set()) != split_of.get(recs[j].key, set())]
        return CheckResult(
            "near_duplicate_images_phash", WARN if pairs else PASS, len(pairs),
            f"pHash Hamming <= {self.near_dup_threshold}/64 among {len(recs)} images: {len(pairs)} candidate pairs "
            f"({len(cross)} span different split sets). Candidates require visual review; pHash is not proof.",
            self._ex([f"{recs[i].key}~{recs[j].key}(d={d})" for i, j, d in pairs]))

    def _image_splits(self) -> dict[str, set[str]]:
        out: dict[str, set[str]] = defaultdict(set)
        for s in self.samples:
            if s.local_image_path:
                out[s.local_image_path].add(s.split.value)
        return out

    def check_split_overlap(self, key: str) -> CheckResult:
        """Items (by key) that appear in more than one official split."""
        getters = {
            "image": lambda s: s.local_image_path or s.image_id,
            "sha256": lambda s: (self.images().get(s.local_image_path).sha256
                                 if s.local_image_path in self.images() else None),
            "patient_id": lambda s: s.patient_id,
            "study_id": lambda s: s.study_id,
            "case_group": lambda s: s.extra.get("case_group"),
        }
        get = getters[key]
        splits: dict[str, set[str]] = defaultdict(set)
        for s in self.samples:
            if s.split == Split.UNASSIGNED:
                continue
            value = get(s)
            if value is not None:
                splits[str(value)].add(s.split.value)
        if not splits:
            return CheckResult(f"split_overlap_by_{key}", NA, None, f"no '{key}' values available")
        overlap = {k: v for k, v in splits.items() if len(v) > 1}
        pairs = Counter(" & ".join(sorted(v)) for v in overlap.values())
        detail = (f"{len(overlap)} of {len(splits)} distinct {key} values occur in >1 split"
                  + (f" ({', '.join(f'{k}: {n}' for k, n in pairs.items())})" if pairs else ""))
        status = FAIL if overlap and key in {"patient_id", "study_id"} else (WARN if overlap else PASS)
        return CheckResult(f"split_overlap_by_{key}", status, len(overlap), detail, self._ex(overlap))

    def check_patient_level(self) -> CheckResult:
        if any(s.patient_id for s in self.samples):
            return self.check_split_overlap("patient_id")
        return CheckResult("patient_level_separation", LIMITATION, None,
                           "No patient identifiers distributed: patient-level separation cannot be verified; "
                           "image/case-level grouping is the finest available unit.")

    def check_annotations(self) -> CheckResult:
        issues = Counter()
        imgs = self.images()
        for s in self.samples:
            if s.task_type == TaskType.VQA:
                if not (s.reference_answer or "").strip():
                    issues["empty reference answer"] += 1
                if not (s.question or "").strip():
                    issues["empty question"] += 1
            for box in s.bounding_boxes or []:
                rec = imgs.get(s.local_image_path) if s.local_image_path else None
                for p in box.problems(rec.width if rec else None, rec.height if rec else None):
                    issues[f"box: {p}"] += 1
        raw_types = Counter(str(s.extra.get("raw_answer_type")) for s in self.samples
                            if s.extra.get("raw_answer_type") is not None)
        padded = sum(v for k, v in raw_types.items() if k != k.strip())
        if padded:
            issues["answer_type label with stray whitespace (normalized)"] += padded
        bad_labels = sum(1 for s in self.samples if s.extra.get("answer_label_valid") is False)
        if bad_labels:
            issues["malformed multiple-choice answer label (kept, flagged)"] += bad_labels
        n = sum(issues.values())
        return CheckResult("annotation_validity", WARN if n else PASS, n,
                           "; ".join(f"{k} x{v}" for k, v in issues.most_common()) or "no annotation problems found")

    def check_unreferenced_images(self) -> CheckResult:
        if self.raw_dir is None or not self.scan_unreferenced:
            return CheckResult("unreferenced_image_files", NA, None, "not scanned")
        referenced = {s.local_image_path for s in self.samples if s.local_image_path}
        if not referenced:
            return CheckResult("unreferenced_image_files", NA, None, "no image references")
        roots = {Path(r).parts[0] for r in referenced}
        on_disk = set()
        for root in roots:
            base = self.raw_dir / root
            if base.is_dir():
                for p in base.rglob("*"):
                    if p.suffix.lower() in IMAGE_SUFFIXES and p.name not in {"mask.png"}:
                        on_disk.add(p.relative_to(self.raw_dir).as_posix())
        orphans = sorted(on_disk - referenced)
        return CheckResult("unreferenced_image_files", WARN if orphans else PASS, len(orphans),
                           f"{len(on_disk)} image files on disk; {len(orphans)} not referenced by any sample",
                           self._ex(orphans))

    def check_modality(self) -> CheckResult:
        per_image: dict[str, set[str]] = defaultdict(set)
        for s in self.samples:
            if s.local_image_path and s.modality:
                per_image[s.local_image_path].add(s.modality)
        inconsistent = [k for k, v in per_image.items() if len(v) > 1]
        notes = []
        xray_nonchest = [s for s in self.samples if (s.modality or "").lower().replace("-", "") in {"xray"}
                         and s.anatomical_region and not any(t in s.anatomical_region.lower()
                                                             for t in ("lung", "chest", "heart", "mediast"))]
        if xray_nonchest:
            notes.append(f"{len(xray_nonchest)} X-ray samples with non-chest region")
        status_counts = Counter(s.extra.get("cxr_status") for s in self.samples if s.extra.get("cxr_status"))
        if status_counts:
            notes.append("cxr_status (QA records): " + ", ".join(f"{k}={v}" for k, v in sorted(status_counts.items())))
            conflicting_imgs = {s.local_image_path for s in self.samples if s.extra.get("cxr_status") == "conflicting"}
            notes.append(f"{len(conflicting_imgs)} chest image(s) with conflicting modality evidence")
        missing = sum(1 for s in self.samples if s.modality is None)
        notes.append(f"{missing}/{len(self.samples)} samples without a source-stated modality")
        status = FAIL if inconsistent else (WARN if xray_nonchest or status_counts.get("conflicting") else PASS)
        return CheckResult("modality_consistency", status, len(inconsistent),
                           f"{len(inconsistent)} images with >1 modality; " + "; ".join(notes), self._ex(inconsistent))

    def check_report_consistency(self) -> CheckResult:
        report_tasks = {TaskType.REPORT_GENERATION, TaskType.REPORT_EVALUATION}
        rel = [s for s in self.samples if s.task_type in report_tasks]
        if not rel:
            return CheckResult("image_report_consistency", NA, None, "no report-type samples")
        problems = Counter()
        for s in rel:
            if s.reference_report is None:
                problems["missing reference report"] += 1
            if s.task_type == TaskType.REPORT_GENERATION and s.local_image_path is None and s.image_id is None:
                problems["report without image link"] += 1
            if s.task_type == TaskType.REPORT_EVALUATION and s.study_id is None:
                problems["evaluation pair without study link"] += 1
        studies: dict[str, set[str]] = defaultdict(set)
        for s in rel:
            if s.study_id and s.patient_id:
                studies[s.study_id].add(s.patient_id)
        multi = sum(1 for v in studies.values() if len(v) > 1)
        if multi:
            problems["study linked to >1 patient"] += multi
        n = sum(problems.values())
        return CheckResult("image_report_consistency", FAIL if n else PASS, n,
                           "; ".join(f"{k} x{v}" for k, v in problems.items()) or f"{len(rel)} report samples consistent")

    def run_all(self) -> list[CheckResult]:
        results = [
            self.check_schema(), self.check_duplicate_sample_ids(), self.check_missing_images(),
            self.check_corrupted_images(), self.check_exact_duplicates(), self.check_near_duplicates(),
            self.check_split_overlap("image"), self.check_split_overlap("sha256"),
            self.check_patient_level(), self.check_split_overlap("study_id"),
        ]
        if any(s.extra.get("case_group") for s in self.samples):
            results.append(self.check_split_overlap("case_group"))
        results += [self.check_annotations(), self.check_unreferenced_images(),
                    self.check_modality(), self.check_report_consistency()]
        return results


def cross_dataset_overlap(hash_maps: dict[str, dict[str, str]], phash_maps: dict[str, dict[str, str]],
                          threshold: int = 4) -> list[CheckResult]:
    """Exact (SHA-256) and near (pHash) overlap between datasets.

    ``hash_maps[dataset] = {image_key: sha256}``; ``phash_maps`` likewise.
    """
    results = []
    names = sorted(hash_maps)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ha, hb = set(hash_maps[a].values()), set(hash_maps[b].values())
            exact = ha & hb
            pa, pb = list(phash_maps.get(a, {}).values()), list(phash_maps.get(b, {}).values())
            near = 0
            if pa and pb:
                arr_b = np.array([int(h, 16) for h in pb], dtype=np.uint64)
                for start in range(0, len(pa), 256):
                    block = np.array([int(h, 16) for h in pa[start:start + 256]], dtype=np.uint64)
                    near += int((_popcount64(block[:, None] ^ arr_b[None, :]) <= threshold).sum())
            status = WARN if (exact or near) else PASS
            results.append(CheckResult(f"cross_dataset_overlap:{a}|{b}", status, len(exact),
                                       f"{len(exact)} identical images (SHA-256); {near} pHash pairs <= {threshold} bits"))
    return results
