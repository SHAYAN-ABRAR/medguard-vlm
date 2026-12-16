#!/usr/bin/env python
"""Convert downloaded datasets into the unified schema and build manifests.

Outputs (all git-ignored):
  data/processed/<public|restricted>/<dataset>/samples.jsonl     unified samples
  data/processed/<...>/<dataset>/statistics.json                 aggregate stats
  data/manifests/<dataset>_manifest.csv                          compact manifest
  data/manifests/<dataset>_cxr_vqa*.jsonl                         chest X-ray VQA subsets
  data/manifests/vqa_rad_pilot_partitions.json                   grouped dev partitions
Aggregate statistics for the handoff: docs/handoff/dataset_statistics.json

Restricted datasets are processed only when the researcher has authorized the
local environment (MEDGUARD_AUTHORIZED_RESTRICTED_ENV=1); console output is
aggregate-only. --synthetic processes the in-repo synthetic fixtures instead.

Examples
--------
  python scripts/prepare_datasets.py                       # all locally available datasets
  python scripts/prepare_datasets.py --dataset vqa_rad
  python scripts/prepare_datasets.py --synthetic           # fixtures only (safe anywhere)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys

import _bootstrap  # noqa: F401

from src.datasets.adapters import get_adapter_class
from src.datasets.pipeline import (
    processed_samples_path, raw_data_present, synthetic_fixture_dir, synthetic_fixture_present,
)
from src.datasets.registry import load_registry
from src.datasets.schema import Split, write_jsonl
from src.datasets.splits import grouped_partition, group_by_image
from src.datasets.statistics import dataset_statistics
from src.preprocessing.text import is_yes_no_reference
from src.utils.paths import HANDOFF_DIR, MANIFESTS_DIR, ensure_dir
from src.utils.privacy import RestrictedDataError

PILOT_SEED = 20261214


def merge_handoff_stats(path, public: dict) -> None:
    """Update the handoff statistics; datasets not prepared in this run keep their entries."""
    old = json.loads(path.read_text(encoding="utf-8"))["datasets"] if path.exists() else {}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"note": "Aggregate statistics only (public datasets).", "datasets": {**old, **public}}, fh, indent=2)


def write_manifest_csv(samples, path) -> None:
    ensure_dir(path.parent)
    cols = ["sample_id", "task_type", "split", "source_split", "image_id", "local_image_path",
            "modality", "anatomical_region", "answer_type"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for s in samples:
            d = s.to_dict()
            w.writerow([d.get(c) for c in cols])


def cxr_subsets(name: str, samples) -> dict[str, list]:
    """Chest X-ray VQA subsets with documented inclusion rules."""
    vqa = [s for s in samples if s.task_type.value == "vqa"]
    if name.endswith("vqa_rad"):
        broad = [s for s in vqa if s.extra.get("cxr_status") in {"corroborated", "uncorroborated"}]
        strict = [s for s in vqa if s.extra.get("cxr_status") == "corroborated"]
        return {"cxr_vqa": broad, "cxr_vqa_strict": strict}
    if name.endswith("slake"):
        return {"cxr_vqa_en": [s for s in vqa if (s.modality or "") == "X-Ray" and s.extra.get("q_lang") == "en"]}
    return {}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", action="append", help="dataset name (repeatable); default: all available")
    ap.add_argument("--synthetic", action="store_true", help="process synthetic fixtures instead of real data")
    args = ap.parse_args(argv)

    registry = load_registry()
    names = args.dataset or sorted(registry)
    all_stats = {}
    code = 0
    for name in names:
        spec = registry[name]
        if args.synthetic:
            if not synthetic_fixture_present(name):
                print(f"[{name}] no synthetic fixture - skipped")
                continue
            raw_dir = synthetic_fixture_dir(name)
        else:
            if not raw_data_present(spec):
                print(f"[{name}] raw data not present locally ({spec.config_status.value}) - skipped")
                continue
            raw_dir = spec.raw_dir
        try:
            adapter = get_adapter_class(name)(raw_dir, spec)
        except RestrictedDataError as exc:
            print(f"[{name}] BLOCKED: {exc}")
            code = max(code, 3)
            continue
        missing = adapter.check_layout()
        if missing:
            print(f"[{name}] expected files missing: {missing} - skipped")
            code = max(code, 1)
            continue
        samples = list(adapter.iter_samples())
        out = processed_samples_path(spec, synthetic=args.synthetic)
        n = write_jsonl(samples, out)
        stats = dataset_statistics(samples)
        with open(out.parent / "statistics.json", "w", encoding="utf-8") as fh:
            json.dump(stats, fh, indent=2)
        label = adapter.dataset_name
        all_stats[label] = stats
        print(f"[{label}] {n} samples -> {out.relative_to(out.parents[3]) if len(out.parents) > 3 else out}")
        print(f"   by_task={stats['by_task']} by_split={stats['by_split']} images={stats['n_distinct_images']}")

        if args.synthetic:
            continue
        write_manifest_csv(samples, MANIFESTS_DIR / f"{name}_manifest.csv")
        for subset, items in cxr_subsets(name, samples).items():
            write_jsonl(items, MANIFESTS_DIR / f"{name}_{subset}.jsonl")
            by_split = {sp.value: sum(1 for s in items if s.split == sp) for sp in Split}
            print(f"   subset {subset}: {len(items)} samples, {len({s.local_image_path for s in items})} images, "
                  f"by split {by_split}")
            all_stats[label][f"subset_{subset}"] = {"n": len(items), "by_split": by_split,
                                                     "n_images": len({s.local_image_path for s in items})}
        if name == "vqa_rad":
            # Pilot partitions: official TRAIN split only, chest X-ray, closed yes/no questions,
            # grouped by derived case group so no image/case straddles partitions.
            pool = [s for s in cxr_subsets(name, samples)["cxr_vqa"]
                    if s.split == Split.TRAIN and is_yes_no_reference(s.reference_answer)]
            parts = grouped_partition(pool, {"calibration": 0.5, "pilot_eval": 0.5}, seed=PILOT_SEED,
                                      group_fn=group_by_image)
            manifest = {
                "description": "VQA-RAD pilot partitions from the official TRAIN split (chest X-ray, closed yes/no), "
                               "grouped by derived MedPix case group. Official TEST split untouched.",
                "seed": PILOT_SEED,
                "partitions": {k: sorted(s.sample_id for s in v) for k, v in parts.items()},
            }
            with open(MANIFESTS_DIR / "vqa_rad_pilot_partitions.json", "w", encoding="utf-8") as fh:
                json.dump(manifest, fh, indent=2)
            sizes = {k: len(v) for k, v in parts.items()}
            groups = {k: len({group_by_image(s) for s in v}) for k, v in parts.items()}
            print(f"   pilot partitions (questions): {sizes}; case groups: {groups}")
            all_stats[label]["pilot_partitions"] = {"questions": sizes, "case_groups": groups}

    if all_stats and not args.synthetic:
        ensure_dir(HANDOFF_DIR)
        public = {k: v for k, v in all_stats.items() if not registry.get(k, None) or not registry[k].restricted}
        merge_handoff_stats(HANDOFF_DIR / "dataset_statistics.json", public)
    return code


if __name__ == "__main__":
    sys.exit(main())
