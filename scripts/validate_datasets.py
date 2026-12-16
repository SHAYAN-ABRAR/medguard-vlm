#!/usr/bin/env python
"""Run integrity and leakage checks and write DATASET_VALIDATION_REPORT.md.

Checks: schema validity, duplicate IDs, missing/corrupted images, exact
(SHA-256) and near (pHash) duplicates, split overlap by image / content hash /
patient / study / case group, patient-level limitation, annotation validity,
unreferenced images, modality consistency, image-report consistency, and
cross-dataset overlap.

Public and synthetic results go to docs/handoff/DATASET_VALIDATION_REPORT.md.
Restricted-dataset results (aggregate counts only) go to the git-ignored
docs/local_only/ folder for the researcher to review before sharing.

Examples
--------
  python scripts/validate_datasets.py
  python scripts/validate_datasets.py --dataset vqa_rad --near-dup-threshold 4
  python scripts/validate_datasets.py --synthetic
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

import _bootstrap  # noqa: F401

from src.datasets.pipeline import images_downloaded, load_processed, processed_samples_path, synthetic_fixture_dir
from src.datasets.registry import load_registry
from src.datasets.validation import DatasetValidator, cross_dataset_overlap
from src.utils.paths import HANDOFF_DIR, LOCAL_ONLY_DOCS_DIR, ensure_dir

SUBSET_FILES = {"vqa_rad": ["cxr_vqa"], "slake": ["cxr_vqa_en"]}


def render(results, title: str) -> list[str]:
    lines = [f"### {title}", "", "| Check | Status | Count | Detail | Examples |", "|---|---|---|---|---|"]
    for r in results:
        detail = r.detail.replace("|", "/")
        ex = (r.examples or "").replace("|", "/")
        lines.append(f"| {r.check} | {r.status} | {'' if r.count is None else r.count} | {detail} | {ex} |")
    return lines + [""]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", action="append")
    ap.add_argument("--synthetic", action="store_true", help="validate synthetic fixtures")
    ap.add_argument("--near-dup-threshold", type=int, default=4)
    ap.add_argument("--out", default=None, help="report path (default depends on data category)")
    args = ap.parse_args(argv)

    registry = load_registry()
    names = args.dataset or sorted(registry)
    public_lines: list[str] = []
    restricted_lines: list[str] = []
    hash_maps, phash_maps = {}, {}
    summary = {}
    for name in names:
        spec = registry[name]
        if not processed_samples_path(spec, args.synthetic).exists():
            continue
        samples = load_processed(spec, args.synthetic)
        raw_dir = synthetic_fixture_dir(name) if args.synthetic else spec.raw_dir
        restricted = spec.restricted and not args.synthetic
        validator = DatasetValidator(samples, raw_dir, name, restricted, args.near_dup_threshold,
                                     images_available=images_downloaded(spec, raw_dir))
        results = validator.run_all()
        target = restricted_lines if restricted else public_lines
        label = f"synthetic_{name}" if args.synthetic else name
        target += render(results, f"{label} — all samples ({len(samples)})")
        summary[label] = {r.check: r.status for r in results}
        print(f"[{label}] " + ", ".join(f"{r.check}={r.status}" for r in results))
        imgs = validator.images()
        hash_maps[label] = {k: r.sha256 for k, r in imgs.items() if r.sha256}
        phash_maps[label] = {k: r.phash for k, r in imgs.items() if r.phash}
        if not args.synthetic:
            from src.datasets.schema import read_jsonl
            from src.utils.paths import MANIFESTS_DIR
            for subset in SUBSET_FILES.get(name, []):
                path = MANIFESTS_DIR / f"{name}_{subset}.jsonl"
                if path.exists():
                    sub = list(read_jsonl(path))
                    sv = DatasetValidator(sub, raw_dir, name, restricted, args.near_dup_threshold,
                                          scan_unreferenced=False)
                    sv._images = {k: v for k, v in imgs.items() if k in {s.local_image_path for s in sub}}
                    checks = [sv.check_split_overlap("image"), sv.check_split_overlap("sha256"),
                              sv.check_near_duplicates(), sv.check_modality()]
                    if any(s.extra.get("case_group") for s in sub):
                        checks.append(sv.check_split_overlap("case_group"))
                    target += render(checks, f"{label} — chest X-ray VQA subset '{subset}' ({len(sub)})")
                    print(f"   [{subset}] " + ", ".join(f"{r.check}={r.status}({r.count})" for r in checks))
    cross = cross_dataset_overlap(hash_maps, phash_maps, args.near_dup_threshold) if len(hash_maps) > 1 else []
    for r in cross:
        print(f"[cross] {r.check}: {r.detail}")

    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    header = [
        "# Dataset Validation Report", "",
        f"Generated: {stamp} by `python scripts/validate_datasets.py{' --synthetic' if args.synthetic else ''}`.",
        "", "Aggregate, non-identifying results only. Status legend: PASS, WARN (needs attention / documented "
        "limitation), FAIL (violates an integrity requirement), NOT_APPLICABLE, LIMITATION.",
        "Example identifiers are shown only for public datasets.", "",
    ]
    if public_lines or cross:
        out = args.out or str(HANDOFF_DIR / ("SYNTHETIC_VALIDATION_REPORT.md" if args.synthetic
                                             else "DATASET_VALIDATION_REPORT.md"))
        body = header + ["## Per-dataset checks", ""] + public_lines
        if cross:
            body += ["## Cross-dataset overlap", ""] + render(cross, "Pairwise overlap")
        body += ["## Restricted datasets", "",
                 "Not validated on real data: access is BLOCKED_PENDING_AUTHORIZATION. Adapters and validators were "
                 "exercised on synthetic fixtures only (see TEST_REPORT.md).", ""]
        out_dir = Path(out).parent  # the summary JSON goes next to the report (--out never overwrites docs/handoff)
        ensure_dir(out_dir)
        with open(out, "w", encoding="utf-8") as fh:
            fh.write("\n".join(body))
        with open(out_dir / ("synthetic_validation_summary.json" if args.synthetic
                                 else "dataset_validation_summary.json"), "w", encoding="utf-8") as fh:
            json.dump({"generated": stamp, "summary": summary,
                       "cross_dataset": [r.to_dict() for r in cross]}, fh, indent=2)
        print(f"Report written to {out}")
    if restricted_lines:
        ensure_dir(LOCAL_ONLY_DOCS_DIR)
        path = LOCAL_ONLY_DOCS_DIR / "RESTRICTED_DATASET_VALIDATION_REPORT.md"
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(header + ["**LOCAL ONLY — review before sharing.**", ""] + restricted_lines))
        print(f"Restricted (aggregate) report written to {path} (git-ignored)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
