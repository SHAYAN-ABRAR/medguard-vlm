"""ReXVal v1.0.0 adapter (credentialed; local authorized use only).

Documented files: 50_samples_gt_and_candidates.csv (study_id, gt_report, and
one candidate-report column per retrieval method: bleu, bertscore, s_emb,
radgraph) and 6_valid_raters_per_rater_error_categories.csv (study_number,
candidate_type, error_category 1-6, rater_index, clinically_significant,
num_errors).

ASSUMPTION (verify on first authorized run): ``study_number`` is the 0-based
row index of the 50-sample CSV. Error-category codes are kept as integers;
their names must be mapped from the official documentation, not from memory.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterator

from ..schema import MedicalSample, Split, TaskType
from ._tabular import find_ci, pick, read_csv, to_float
from .base import DatasetAdapter, register

SAMPLES_CSV = "50_samples_gt_and_candidates.csv"
RATINGS_CSV = "6_valid_raters_per_rater_error_categories.csv"
CANDIDATE_COLUMNS = ("bleu", "bertscore", "s_emb", "radgraph")


@register
class ReXValAdapter(DatasetAdapter):
    name = "rexval"
    restricted = True

    def expected_files(self) -> list[str]:
        return [SAMPLES_CSV, RATINGS_CSV]

    def iter_samples(self) -> Iterator[MedicalSample]:
        samples_path = find_ci(self.raw_dir, SAMPLES_CSV)
        ratings_path = find_ci(self.raw_dir, RATINGS_CSV)
        if samples_path is None or ratings_path is None:
            return
        ratings: dict[tuple[int, str], list[dict]] = defaultdict(list)
        for row in read_csv(ratings_path):
            num = to_float(pick(row, "study_number"))
            cand = pick(row, "candidate_type")
            if num is None or cand is None:
                continue
            sig = pick(row, "clinically_significant")
            ratings[(int(num), cand.lower())].append({
                "rater_index": pick(row, "rater_index"),
                "error_category_code": pick(row, "error_category"),
                "clinically_significant": None if sig is None else sig.strip().lower() in {"true", "1", "yes"},
                "num_errors": to_float(pick(row, "num_errors")),
            })
        for idx, row in enumerate(read_csv(samples_path)):
            study_id = pick(row, "study_id")
            gt = pick(row, "gt_report")
            for cand in CANDIDATE_COLUMNS:
                text = pick(row, cand)
                if text is None:
                    continue
                anns = ratings.get((idx, cand))
                yield MedicalSample(
                    dataset_name=self.dataset_name, dataset_version=self.dataset_version,
                    sample_id=f"rexval:{idx:02d}:{cand}", task_type=TaskType.REPORT_EVALUATION,
                    split=Split.UNASSIGNED, source_split=None,
                    license_reference=self.license_reference, access_category=self.access_category,
                    study_id=study_id, modality="X-ray",
                    modality_provenance="dataset documentation: MIMIC-CXR chest radiograph reports",
                    anatomical_region="chest", reference_report=gt, candidate_output=text,
                    error_annotations=anns if anns is not None else None,
                    annotation_source="board-certified radiologists (ReXVal, 6 raters)",
                    extra={"candidate_type": cand, "study_number": idx},
                )
