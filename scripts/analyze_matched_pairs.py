"""Score the matched-pair policies and controls (Sprint 5, tasks 4 and 5). Writes and prints aggregate numbers only.

Everything that is fitted (Platt scaling, the frozen threshold, the metadata predictor) uses the calibration partition;
--partition names the pool that is scored. Intervals are 95% bootstrap intervals over pairs, drawn within each finding.
Random selection needs no simulation: its expected both-correct rate is the rate among all pairs.

Usage: python scripts/analyze_matched_pairs.py --dataset vindr_cxr --partition development --models qwen2b qwen4b
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json

import numpy as np

import build_matched_pairs
from evaluation.pairs import frozen_items, frozen_policy, intervals, item_metrics, metadata_logodds, pair_metrics, recalibrate, substitution
from evaluation.protocol_tools import load_locked
from src.utils.config import load_yaml
from src.utils.privacy import RestrictedDataError

MIN_PAIRS_PER_FINDING = 20                                  # with fewer, a 95% interval is wider than 40 points
SHOWN = ("both_correct", "both_correct_kept", "gain", "follow_share", "follow_share_kept", "follow_share_gain", "same_answer", "same_answer_kept", "error", "error_kept",
         "missed", "false_alarm", "finding_auroc")


def answers(home, partition: str, model: str) -> dict[tuple, float]:
    with open(home / "answers" / f"{partition}_{model}.jsonl", encoding="utf-8") as fh:
        return {(r["condition"], r["question"], r["film"]): r["z"] for r in map(json.loads, fh)}


def pair_matrix(z: dict, pool: dict, condition: str) -> np.ndarray:
    return np.array([[z[condition, p["question"], None if condition == "no film" else p[side]["path"]] for side in ("yes", "no")] for p in pool["pairs"]])


def sample_vector(z: dict, pool: dict, condition: str) -> np.ndarray:
    return np.array([z[condition, u["question"], None if condition == "no film" else u["film"]["path"]] for u in pool["unmatched"]])


def analyse(cal: dict, pool: dict, z_cal: dict[str, dict], z: dict[str, dict], coverage: float, n_rep: int, seed: int) -> dict:
    finding, truth = np.array([p["finding"] for p in pool["pairs"]]), np.array([int(u["answer"] == "yes") for u in pool["unmatched"]])
    sample = [{"finding": u["finding"], "yes": u["film"], "no": u["film"]} for u in pool["unmatched"]]          # one film each; the second column is dropped
    paired, single, frozen, swapped = {"question and metadata": metadata_logodds(cal["pairs"], pool["pairs"])}, {}, {"matched_pairs": {}, "unmatched": {}}, {}
    if sample:
        single["question and metadata"] = metadata_logodds(cal["pairs"], sample)[:, 0]
        n = cal["eligible"]                                 # what a guesser would learn from how often each finding is present
        single["each finding's base rate"] = np.array([np.log((n[u["finding"]]["present"] + 0.5) / (n[u["finding"]]["absent"] + 0.5)) for u in sample])
    for m in z:
        for condition in ("no film", "blank film", "film"):
            paired[f"{m}: {condition}"] = pair_matrix(z[m], pool, condition)
            single[f"{m}: {condition}"] = sample_vector(z[m], pool, condition)
        Z_cal, Z = pair_matrix(z_cal[m], cal, "film"), paired[f"{m}: film"]
        name = f"{m}: film, calibrated"
        paired[name], single[name] = recalibrate(Z_cal, Z), recalibrate(Z_cal, single[f"{m}: film"])
        threshold = float(np.quantile(np.abs(recalibrate(Z_cal, Z_cal)), 1 - coverage))
        frozen["matched_pairs"][name] = intervals(lambda i: frozen_policy(paired[name][i], threshold), finding, n_rep, seed)
        if sample:
            frozen["unmatched"][name] = intervals(lambda i: frozen_items(single[name][i], truth[i], threshold), np.zeros(len(truth)), n_rep, seed)
        swapped[m] = substitution(Z, finding)
    enough = [f for f in np.unique(finding) if (finding == f).sum() >= MIN_PAIRS_PER_FINDING]
    return {"coverage": coverage, "pairs": len(finding), "calibration_pairs": len(cal["pairs"]), "unmatched_films": len(truth),
            "matched_pairs": {k: intervals(lambda i: pair_metrics(Z[i], finding[i], coverage), finding, n_rep, seed) for k, Z in paired.items()},
            "by_finding": {f: {k: intervals(lambda i: pair_metrics(Z[finding == f][i], finding[finding == f][i], coverage), finding[finding == f], n_rep, seed)
                               for k, Z in paired.items()} for f in enough},
            "frozen_threshold": frozen, "substitution": swapped,
            "unmatched": {k: intervals(lambda i: item_metrics(v[i], truth[i], coverage), np.zeros(len(truth)), n_rep, seed) for k, v in single.items()} if len(truth) else {}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--partition", choices=["development", "evaluation"], required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args(argv)
    try:
        _, home = build_matched_pairs.folders(args.dataset, args.synthetic, build_matched_pairs.INTERIM_DIR)
    except RestrictedDataError as exc:
        print(f"BLOCKED: {exc}")
        return 3
    rules = load_yaml(build_matched_pairs.CONFIG)
    cal, pool = (load_locked(home / "pools" / f"{p}.json") for p in ("calibration", args.partition))
    result = analyse(cal, pool, *({m: answers(home, p, m) for m in args.models} for p in ("calibration", args.partition)), rules["coverage"], args.bootstrap, rules["seed"])
    (home / f"analysis_{args.partition}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{result['pairs']} pairs, {result['coverage']:.0%} coverage" + (" | ARTIFICIAL FILMS: not a finding" if args.synthetic else ""))
    print("| policy | " + " | ".join(SHOWN) + " |\n|" + "---|" * (len(SHOWN) + 1))
    for k, m in result["matched_pairs"].items():
        print(f"| {k} | " + " | ".join("{:.2f} [{:.2f}, {:.2f}]".format(*m[s]) for s in SHOWN) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
