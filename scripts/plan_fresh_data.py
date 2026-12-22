"""Build a locked, patient-separated question pool from a fresh dataset, and the list of images it needs.

Reads only the question or annotation files, so the researcher can size the image download
before making it. Real data: run in your own authorized terminal, never through a hosted
assistant (the adapter refuses otherwise). Official test splits are refused; they need Phase C
approval. --synthetic runs the whole path on the artificial fixtures.

Writes next to the processed data (git-ignored): pool.jsonl, image_list.txt, provenance.json.
Prints aggregate numbers only.

  python scripts/plan_fresh_data.py --dataset mimic_ext_mimic_cxr_vqa --questions 4000
  python scripts/download_datasets.py --dataset mimic_cxr_jpg --files-from <image_list.txt> --into mimic_ext_mimic_cxr_vqa --dry-run
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
from collections import Counter
from datetime import datetime, timezone

from build_pilot_claims import write_items
from src.claim_extraction.abnormality_polarity import RULES_VERSION
from src.datasets.adapters import get_adapter_class
from src.datasets.fresh_data import AVERAGE_IMAGE_BYTES, balance_by_finding, blind_error_rate, select_and_partition, vindr_items, vqa_items
from src.datasets.registry import get_dataset
from src.datasets.schema import Split
from src.utils.env_info import git_info
from src.utils.hashing import sha256_file
from src.utils.paths import INTERIM_DIR, SYNTHETIC_FIXTURES_DIR, dataset_processed_dir
from src.utils.privacy import RestrictedDataError

IMAGES_FROM = {"mimic_ext_mimic_cxr_vqa": "mimic_cxr_jpg", "vindr_cxr": "vindr_cxr"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", choices=list(IMAGES_FROM), required=True)
    ap.add_argument("--questions", type=int, default=4000)
    ap.add_argument("--per-patient", type=int, default=2, help="cap on questions per patient; keeps clusters small")
    ap.add_argument("--calibration-fraction", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args(argv)

    spec = get_dataset(args.dataset)
    raw = SYNTHETIC_FIXTURES_DIR / args.dataset if args.synthetic else spec.raw_dir
    try:
        adapter = get_adapter_class(args.dataset)(raw, spec)
    except RestrictedDataError as exc:
        print(f"BLOCKED: {exc}")
        return 3
    missing = adapter.check_layout()
    if missing:
        print(f"BLOCKED_PENDING_AUTHORIZATION: {len(missing)} expected file(s) are not on disk")
        return 3
    samples = [s for s in adapter.iter_samples() if s.split is not Split.TEST]
    items, dropped = vindr_items(samples, args.seed) if args.dataset == "vindr_cxr" else vqa_items(samples)
    balanced = balance_by_finding(items, args.seed)                 # VinDr questions are already matched; this leaves them as they are
    fractions = {"calibration": args.calibration_fraction, "evaluation": 1 - args.calibration_fraction}
    chosen = select_and_partition(balanced, samples, fractions, args.questions, args.per_patient, args.seed)

    out = (INTERIM_DIR / "fresh_data_synthetic" / args.dataset) if args.synthetic else dataset_processed_dir(args.dataset, True) / "fresh_pool"
    if (out / "pool.jsonl").exists() and not args.synthetic:
        print("refusing to overwrite a locked pool")
        return 2
    write_items(chosen, out / "pool.jsonl")
    images = sorted({it.local_image_path for it in chosen})
    (out / "image_list.txt").write_text("\n".join(images) + "\n", encoding="utf-8")
    summary = {"dataset": args.dataset, "synthetic": args.synthetic, "samples_read": len(samples), "usable_questions": len(items), "dropped": dropped, "after_balancing_yes_and_no_per_finding": len(balanced),
               "selected_questions": len(chosen), "error_of_guessing_from_the_wording": round(blind_error_rate(chosen), 3), "patients_or_images": len({i.case_group for i in chosen}), "grouping": "patient" if any(s.patient_id for s in samples) else "image (the provider removed patient IDs)",
               "partitions": {p: {"questions": sum(i.partition == p for i in chosen), "groups": len({i.case_group for i in chosen if i.partition == p}),
                                  "reference_abnormal": sum(i.reference_asserts_abnormality for i in chosen if i.partition == p)} for p in fractions},
               "official_splits_used": dict(Counter(i.official_split for i in chosen)), "official_test_split": "refused",
               "images": len(images), "estimated_image_gb": round(len(images) * AVERAGE_IMAGE_BYTES[IMAGES_FROM[args.dataset]] / 1e9, 2), "pool_sha256": sha256_file(out / "pool.jsonl")}
    provenance = {**summary, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "version": spec.version, "license": spec.license_reference,
                  "landing_page": spec.source.get("landing_page"), "label_sources": sorted({s.annotation_source for s in samples}), "polarity_rules": RULES_VERSION,
                  "seed": args.seed, "per_patient": args.per_patient, "source_files_sha256": {f: sha256_file(raw / f) for f in adapter.expected_files() if (raw / f).is_file()},
                  "code": git_info()}
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
