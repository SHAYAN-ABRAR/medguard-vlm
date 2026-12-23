"""Matched-pair pools (Sprint 5, task 6): count from the labels first, then lock pools from the films on disk.

  1. --labels-only     reads label files only; prints how many pairs are possible and writes images.txt, the films to fetch
  2. (researcher)      python scripts/download_datasets.py --dataset vindr_cxr --files-from <images.txt> --dry-run
  3. without the flag  reads the films on disk, drops small and near-duplicate ones, matches again and checks the development pairs
  4. the same command  once the configuration says ``status: approved``: locks one file per partition, for good

Real data: only in the researcher's own authorized terminal, never through a hosted assistant. The official test split is
never opened. Prints aggregate numbers only. Shortcuts are looked for in the development partition alone, and the rules may
change only while they are a draft: if the locked evaluation partition turns out to contain a shortcut, that is a result to report.
--synthetic runs the same steps on artificial films.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from evaluation.pairs import item_metrics, metadata_logodds
from evaluation.protocol_tools import lock
from src.datasets.adapters import get_adapter_class
from src.datasets.adapters._tabular import find_ci
from src.datasets.fresh_data import AVERAGE_IMAGE_BYTES
from src.datasets.matched_pairs import (Film, balance, dicom_traits, draw_unmatched, drop_near_duplicates, match_pairs, mimic_films,
                                        one_film_per_patient, stored, vindr_films)
from src.datasets.registry import get_dataset
from src.datasets.splits import grouped_partition
from src.datasets.synthetic_fixtures import make_vindr_pairs
from src.preprocessing.images import perceptual_hash
from src.utils.config import load_yaml
from src.utils.env_info import git_info
from src.utils.hashing import sha256_file
from src.utils.paths import CONFIGS_DIR, INTERIM_DIR, dataset_processed_dir
from src.utils.privacy import RestrictedDataError, assert_restricted_processing_authorized

CONFIG = CONFIGS_DIR / "sprint5" / "matched_pairs.yaml"
MIMIC_TABLES = [f"mimic-cxr-2.0.0-{t}.csv.gz" for t in ("chexpert", "negbio", "metadata")]
LABEL_FILES = {"vindr_cxr": ["annotations/image_labels_train.csv"],
               "mimic_ext_mimic_cxr_vqa": ["mimiccxrvqa/dataset/train.json", "mimiccxrvqa/dataset/valid.json", *MIMIC_TABLES]}


def folders(dataset: str, synthetic: bool, interim: Path) -> tuple[Path, Path]:
    """(films and labels, pools and answers). Real data needs the researcher's authorization; raises otherwise."""
    if synthetic:
        home = interim / "matched_pairs_synthetic" / dataset
        return home / "raw", home
    assert_restricted_processing_authorized(dataset)
    return get_dataset(dataset).raw_dir, dataset_processed_dir(dataset, True) / "matched_pairs"


def read_films(dataset: str, raw: Path, spec: dict) -> tuple[list[Film], dict[str, int]]:
    if dataset == "vindr_cxr":
        return vindr_films(raw, spec["findings"], spec["ask"])
    return mimic_films(get_adapter_class(dataset)(raw, get_dataset(dataset)).iter_samples(), raw, spec["findings"])


def inspect(films: list[Film], raw: Path, rules: dict) -> tuple[list[Film], dict[str, int]]:
    """Films that are on disk, large enough and not near-duplicates, with their header fields."""
    def one(f: Film) -> tuple[Film, str | None, str | None]:
        path = find_ci(raw, f.path)
        if path is None:
            return f, None, "not fetched"
        f.traits |= dicom_traits(path) if path.suffix.lower() == ".dicom" else {}
        if max(f.traits["width"] or 0, f.traits["height"] or 0) < rules["min_long_side"]:
            return f, None, "smaller than the size shown to the model"
        return f, perceptual_hash(path), None

    with ThreadPoolExecutor(4) as pool:
        seen = list(pool.map(one, films))
    lost = Counter(reason for _, _, reason in seen if reason)
    good = [f for f, _, reason in seen if not reason]
    kept = drop_near_duplicates(good, {f.path: h for f, h, _ in seen if h}, rules["near_duplicate_bits"])
    return kept, {**lost, "near-duplicate of another film": len(good) - len(kept)}


def shortcut_check(pairs: list[dict], folds: int = 5) -> float | str:
    """AUROC of question and metadata alone, each pair predicted by a model fitted on the others. 0.5 = nothing given away."""
    if len(pairs) < 20:
        return f"NOT_APPLICABLE ({len(pairs)} pairs; at least 20 needed)"
    Z = np.zeros((len(pairs), 2))
    for k in range(folds):
        test = np.arange(len(pairs)) % folds == k
        Z[test] = metadata_logodds([p for p, t in zip(pairs, test) if not t], [p for p, t in zip(pairs, test) if t])
    return round(item_metrics(Z.ravel(), np.tile([1, 0], len(Z)), 1.0)["finding_auroc"], 3)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", choices=["vindr_cxr", "mimic_ext_mimic_cxr_vqa"], required=True)
    ap.add_argument("--labels-only", action="store_true")
    ap.add_argument("--synthetic", action="store_true", help="artificial VinDr-CXR-like films")
    args = ap.parse_args(argv)
    if args.synthetic and args.dataset != "vindr_cxr":
        ap.error("the artificial films imitate vindr_cxr only")
    rules = load_yaml(CONFIG)
    spec, seed = rules["datasets"][args.dataset], rules["seed"]
    try:
        raw, home = folders(args.dataset, args.synthetic, INTERIM_DIR)
        if args.synthetic:
            rules |= {"min_long_side": 0, "unmatched_films": {p: 20 for p in rules["partitions"]}, "partitions": {p: 1 / 3 for p in rules["partitions"]}}
            if args.labels_only or not raw.exists():
                make_vindr_pairs(raw, list(spec["findings"]))
            shutil.rmtree(home / "pools", ignore_errors=True)
        films, dropped = read_films(args.dataset, raw, spec)
    except RestrictedDataError as exc:
        print(f"BLOCKED: {exc}")
        return 3
    except FileNotFoundError as exc:
        print(f"BLOCKED_PENDING_AUTHORIZATION: label file not on disk: {exc}")
        return 3
    if (home / "pools").exists():
        print("refusing to rebuild locked pools")
        return 2

    report = {"dataset": args.dataset, "synthetic": args.synthetic, "rules": rules["status"], "films_with_an_eligible_label": len(films), "labels_not_eligible": dropped}
    usable = {f.path for f in films}
    if not args.labels_only:
        good, report["films_lost"] = inspect(films, raw, rules)
        usable = {f.path for f in good}
    hashes = {f: sha256_file(find_ci(raw, f)) for f in LABEL_FILES[args.dataset]}
    parts = grouped_partition(one_film_per_patient(films, seed), rules["partitions"], seed, group_fn=lambda f: f.group)
    report["partitions"], wanted, pools = {}, set(), {}
    for name, members in parts.items():
        # Drawn from the labels alone, so it stays a random sample when only the films needed for pairs were fetched.
        apart = draw_unmatched(members, rules["unmatched_films"][name], seed)
        free = {f.path for f in members} & usable - {u["film"].path for u in apart}
        apart = [u for u in apart if u["film"].path in usable]
        cap = rules["pairs_per_finding"][name] * (rules["reserve"] if args.labels_only else 1)
        pairs = match_pairs([f for f in members if f.path in free], rules["matching"], seed, int(cap))
        count = Counter((q[0], a) for f in members for q, a in f.answers.items())
        eligible = {f: {"present": count[f, "yes"], "absent": count[f, "no"]} for f in sorted({k for k, _ in count})}
        report["partitions"][name] = {"films": len(members), "unmatched_sample": len(apart), "pairs": len(pairs),
                                      "by_finding": {f: {**n, "pairs": sum(p["finding"] == f for p in pairs)} for f, n in eligible.items()}}
        wanted |= {f.path for p in pairs for f in (p["yes"], p["no"])} | {u["film"].path for u in apart}
        pools[name] = {"partition": name, "dataset": args.dataset, "synthetic": args.synthetic, "rules": rules, "labels_sha256": hashes, "code": git_info(),
                       "eligible": eligible, "pairs": [stored(p) for p in pairs], "unmatched": [stored(u) for u in apart]}
    report["films_needed"], report["estimated_image_gb"] = len(wanted), round(len(wanted) * AVERAGE_IMAGE_BYTES[spec["images_from"]] / 1e9, 1)
    if args.labels_only:
        home.mkdir(parents=True, exist_ok=True)
        (home / "images.txt").write_text("\n".join(sorted(wanted)) + "\n", encoding="utf-8")
    else:
        if args.synthetic or rules["status"] == "approved":
            for name, content in pools.items():
                report["partitions"][name]["pool_sha256"] = lock(content, home / "pools" / f"{name}.json")
        dev = pools["development"]["pairs"]
        report["partitions"]["development"] |= {"balance": {k: round(v, 3) for k, v in balance(dev).items()}, "auroc_of_question_and_metadata_alone": shortcut_check(dev)}
    print("\n" + json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
