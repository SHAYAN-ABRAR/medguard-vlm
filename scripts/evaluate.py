"""Evaluate a pilot run: calibrated confidence vs. fixed second look vs. adaptive
rechecking, at matched coverage and matched inference budget.

Reads experiments/runs/<id>/looks.jsonl + the question pool named in run.json;
fits calibrators on calibration-partition claims; scores pilot_eval claims;
cluster bootstrap over case groups (calibrators refitted per replicate).

Writes AGGREGATE results to results/pilot/<id>/ (summary.json, metrics.csv,
differences.csv, risk_coverage.csv, reliability.csv) and appends to
docs/handoff/BASELINE_RESULTS.csv. Per-claim scores go to
results/pilot/<id>/per_sample_scores.csv (git-ignored) for local audit only.

Usage
  python scripts/evaluate.py --run <experiment_id> [--n-boot 2000]
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from evaluation.pilot_analysis import (LOOK_IDS, build_claims, cluster_bootstrap, evaluate_once, load_look_records,
                                       load_pool, summarize, to_arrays)
from evaluation.selective import reliability_table, risk_coverage_curve
from src.adaptive_inference.policies import fit_maps, score_methods
from src.utils.paths import REPO_ROOT

RESULTS_ROOT = REPO_ROOT / "results" / "pilot"
BASELINE_CSV = REPO_ROOT / "docs" / "handoff" / "BASELINE_RESULTS.csv"
BASELINE_COLUMNS = ["recorded_at_utc", "experiment_id", "phase", "role", "dataset", "population", "method",
                    "budget_calls_per_claim", "metric", "estimate", "ci95_low", "ci95_high", "n_claims",
                    "n_eval_case_groups", "model", "model_revision", "protocol_version", "notes"]
REPORT_METRICS_ORDER = ["risk@0.5", "risk@0.7", "risk@0.9", "aurc", "auroc", "ece", "brier"]


def _fmt(v):
    return None if v is None or (isinstance(v, float) and not np.isfinite(v)) else v


def look_diagnostics(claims) -> dict:
    if not claims:
        return {}
    z = np.array([[c.z[l] for l in LOOK_IDS] for c in claims])
    agree = {f"{a}_vs_{b}_same_sign": float(np.mean(np.sign(z[:, i]) == np.sign(z[:, j])))
             for i, a in enumerate(LOOK_IDS) for j, b in enumerate(LOOK_IDS) if i < j}
    corr = {}
    for i, a in enumerate(LOOK_IDS):
        for j, b in enumerate(LOOK_IDS):
            if i < j and np.std(z[:, i]) > 0 and np.std(z[:, j]) > 0:
                corr[f"pearson_z_{a}_{b}"] = float(np.corrcoef(z[:, i], z[:, j])[0, 1])
    return {**agree, **corr, "z_mean": {l: float(z[:, k].mean()) for k, l in enumerate(LOOK_IDS)},
            "z_sd": {l: float(z[:, k].std()) for k, l in enumerate(LOOK_IDS)}}


def run_population(label, cal, ev, coverages, n_boot, n_random, n_random_boot, seed, comparisons, metric_keys):
    point = evaluate_once(cal, ev, coverages, n_random, np.random.default_rng(seed), with_costs=True)
    maps = point.pop("_maps")
    boot = cluster_bootstrap(cal, ev, coverages, n_boot, n_random_boot, seed + 1) if n_boot > 0 else {}
    meta = boot.get("_meta", {})
    summ = summarize(point, boot, comparisons, metric_keys)
    return {"population": label, "n_cal_claims": len(cal), "n_eval_claims": len(ev),
            "n_eval_case_groups": int(len(set(ev.groups.tolist()))),
            "n_cal_case_groups": int(len(set(cal.groups.tolist()))),
            "bootstrap": {"n_requested": n_boot,
                          "n_skipped": int(meta.get("n_skipped", np.array([0]))[0]) if meta else 0},
            "calibration_maps": maps, "point": point, **summ}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="experiment_id (directory under experiments/runs)")
    ap.add_argument("--n-boot", type=int, default=None)
    ap.add_argument("--n-random", type=int, default=None)
    ap.add_argument("--n-random-boot", type=int, default=None)
    ap.add_argument("--no-baseline-csv", action="store_true")
    args = ap.parse_args()

    run_dir = REPO_ROOT / "experiments" / "runs" / args.run
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    rcfg = run["config"]
    cfg = rcfg["experiment"]
    ecfg = cfg["evaluation"]
    coverages = [float(c) for c in ecfg["coverages"]]
    seed = int(ecfg["bootstrap"]["seed"])
    n_boot = args.n_boot if args.n_boot is not None else int(ecfg["bootstrap"]["n_replicates"])
    n_random_boot = (args.n_random_boot if args.n_random_boot is not None
                     else int(ecfg["bootstrap"]["random_allocations_per_replicate"]))
    rmeth = next(m for m in cfg["methods"] if m["id"] == "R_random_recheck")
    n_random = args.n_random if args.n_random is not None else int(rmeth["n_allocations"])
    role = rcfg.get("role", "research_pilot")
    is_evidence = role == "research_pilot" and not rcfg.get("mock") and run["phase"] == "pilot"

    items = load_pool(REPO_ROOT / rcfg["pool_path"])
    records = load_look_records(run_dir / "looks.jsonl")
    cal_items = [it for it in items if it.partition == "calibration"]
    ev_items = [it for it in items if it.partition == "pilot_eval"]
    cal_build, ev_build = build_claims(cal_items, records), build_claims(ev_items, records)
    cal, ev = to_arrays(cal_build.claims), to_arrays(ev_build.claims)

    comparisons = [("C_adaptive_recheck", "B_fixed_second_look"), ("C_adaptive_recheck", "A_calibrated_confidence"),
                   ("B_fixed_second_look", "A_calibrated_confidence"), ("C_adaptive_recheck", "R_random_recheck"),
                   ("F_full_recheck", "C_adaptive_recheck"),
                   ("C_adaptive_recheck_policy_aware", "B_fixed_second_look")]
    metric_keys = [f"risk@{c:g}" for c in coverages] + ["aurc", "auroc", "ece", "brier"]

    pops = [run_population("all_organs", cal, ev, coverages, n_boot, n_random, n_random_boot, seed, comparisons,
                           metric_keys)]
    subgroup = cfg["data"].get("subgroup_secondary")
    if subgroup and len(ev):
        mask = np.array([c.item.organ == subgroup for c in ev_build.claims])
        if mask.sum() >= 4:
            pops.append(run_population(f"subgroup_{subgroup}", cal, ev.take(np.flatnonzero(mask)), coverages, n_boot,
                                       n_random, n_random_boot, seed + 100, comparisons, metric_keys))

    out_dir = RESULTS_ROOT / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    # risk-coverage curves + reliability tables (point estimates, all-organ population)
    maps = fit_maps(cal)
    outs = score_methods(ev, maps, rng=np.random.default_rng(seed), n_random=n_random)
    with open(out_dir / "risk_coverage.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "coverage", "selective_risk"])
        for name, o in outs.items():
            if isinstance(o.scores, list):
                curves = [risk_coverage_curve(s, ev.errors) for s in o.scores]
                cov, risk = curves[0][0], np.mean([c[1] for c in curves], axis=0)
            else:
                cov, risk = risk_coverage_curve(o.scores, ev.errors)
            for c_, r_ in zip(cov, risk):
                w.writerow([name, f"{c_:.6f}", f"{r_:.6f}"])
    with open(out_dir / "reliability.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["method", "bin_low", "bin_high", "n", "mean_predicted",
                                           "observed_supported"])
        w.writeheader()
        for name, o in outs.items():
            if isinstance(o.scores, list):
                continue
            for row in reliability_table(o.scores, 1 - ev.errors):
                w.writerow({"method": name, **row})
    with open(out_dir / "per_sample_scores.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        names = [n for n, o in outs.items() if not isinstance(o.scores, list)]
        w.writerow(["item_id", "case_group", "error", "z1", "z2", "z3"] + names)
        for i in range(len(ev)):
            w.writerow([ev.item_ids[i], ev.groups[i], int(ev.errors[i]), f"{ev.z1[i]:.4f}", f"{ev.z2[i]:.4f}",
                        f"{ev.z3[i]:.4f}"] + [f"{outs[n].scores[i]:.6f}" for n in names])

    def table_rows(pop):
        rows = []
        for r in pop["metrics"]:
            rows.append({"population": pop["population"], **{k: _fmt(v) for k, v in r.items()}})
        return rows

    with open(out_dir / "metrics.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["population", "method", "metric", "estimate", "ci95_low", "ci95_high"])
        w.writeheader()
        for pop in pops:
            for r in table_rows(pop):
                w.writerow(r)
    with open(out_dir / "differences.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["population", "comparison", "metric", "estimate", "ci95_low", "ci95_high",
                                           "bootstrap_frac_below_0", "verdict"])
        w.writeheader()
        for pop in pops:
            for r in pop["differences"]:
                w.writerow({"population": pop["population"], **{k: _fmt(v) for k, v in r.items()}})

    summary = {
        "experiment_id": args.run, "phase": run["phase"], "role": role, "evidence": is_evidence,
        "banner": ("EXPLORATORY PILOT - not confirmatory; no novelty claim" if is_evidence else
                   "PIPELINE TEST / DEBUG RUN - NOT EVIDENCE; do not report these numbers as results"),
        "run_status": run["status"], "model": run["model"], "model_revision": run["model_revision"],
        "protocol_version": cfg.get("protocol_version"), "experiment_config_sha256": rcfg.get("experiment_config_sha256"),
        "protocol_sha256": rcfg.get("protocol_sha256"), "pool_sha256": rcfg.get("pool_sha256"),
        "rules_version": rcfg.get("rules_version"), "coverages": coverages,
        "primary": {"coverage": ecfg["primary_coverage"], "comparison": ecfg["primary_comparison"]},
        "claims_calibration": cal_build.diagnostics, "claims_pilot_eval": ev_build.diagnostics,
        "look_diagnostics_pilot_eval": look_diagnostics(ev_build.claims),
        "look_diagnostics_calibration": look_diagnostics(cal_build.claims),
        "populations": [{k: v for k, v in p.items() if k not in ("metrics",)} for p in pops],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))

    if not args.no_baseline_csv:
        BASELINE_CSV.parent.mkdir(parents=True, exist_ok=True)
        new = not BASELINE_CSV.exists()
        budgets = {m["id"]: m["budget_calls_per_claim"] for m in cfg["methods"]}
        stamp = summary["generated_at_utc"]
        with open(BASELINE_CSV, "a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=BASELINE_COLUMNS)
            if new:
                w.writeheader()
            for pop in pops:
                for r in pop["metrics"]:
                    if r["metric"] not in REPORT_METRICS_ORDER + ["calls_per_claim", "error_rate_all_claims"]:
                        continue
                    w.writerow({"recorded_at_utc": stamp, "experiment_id": args.run, "phase": run["phase"],
                                "role": role, "dataset": items[0].dataset_name if items else "",
                                "population": pop["population"], "method": r["method"],
                                "budget_calls_per_claim": budgets.get(r["method"],
                                                                      budgets.get("C_adaptive_recheck")),
                                "metric": r["metric"], "estimate": _fmt(r["estimate"]),
                                "ci95_low": _fmt(r["ci95_low"]), "ci95_high": _fmt(r["ci95_high"]),
                                "n_claims": pop["n_eval_claims"], "n_eval_case_groups": pop["n_eval_case_groups"],
                                "model": run["model"], "model_revision": run["model_revision"],
                                "protocol_version": cfg.get("protocol_version"),
                                "notes": summary["banner"]})

    # console: compact primary view
    print(summary["banner"])
    for pop in pops:
        print(f"\n[{pop['population']}] calibration claims={pop['n_cal_claims']} eval claims={pop['n_eval_claims']} "
              f"eval case groups={pop['n_eval_case_groups']} bootstrap skipped={pop['bootstrap']['n_skipped']}")
        for meth in ["B0_unfiltered", "A_calibrated_confidence", "B_fixed_second_look", "C_adaptive_recheck",
                     "R_random_recheck", "F_full_recheck", "C_adaptive_recheck_policy_aware"]:
            p = pop["point"].get(meth)
            if not p:
                continue
            cells = []
            for k in REPORT_METRICS_ORDER:
                row = next((r for r in pop["metrics"] if r["method"] == meth and r["metric"] == k), None)
                lo, hi = (row["ci95_low"], row["ci95_high"]) if row else (None, None)
                ci = f" [{lo:.3f},{hi:.3f}]" if lo is not None and np.isfinite(lo) else ""
                cells.append(f"{k}={p[k]:.3f}{ci}")
            print(f"  {meth:32s} calls/claim={p['calls_per_claim']:.2f} " + " ".join(cells))
        for d in pop["differences"]:
            if d["metric"] in ("risk@0.7", "aurc"):
                print(f"  diff {d['comparison']:58s} {d['metric']:8s} {d['estimate']:+.3f} "
                      f"[{d['ci95_low']:+.3f},{d['ci95_high']:+.3f}] {d['verdict']}")
    print(f"\nwritten: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
