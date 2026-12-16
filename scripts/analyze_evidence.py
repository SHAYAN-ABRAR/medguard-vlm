"""Aggregate analysis of a Sprint 2 development run (tasks 5-8). Writes results/sprint2/<run>/analysis.json.

Sections:
  reproducibility   L1 answers and log-odds against the completed pilot's records of the same items
  costs             per operation: status counts, cold first call vs warm calls, tokens, peak memory
  regions           region-proposal success, box size, answer flips after cropping or masking
  semantic_entropy  per temperature and budget: unparsed rate, repeated confident errors, AUROC, risk@0.7
  diversity         pairwise statistics and incremental utility over L1 (and over L1+L2+L3)
  acquisition       policy simulation (cross-fitted) at several budgets in warm wall-clock seconds

Exploratory development-data analysis: about 160 claims, no confirmatory claim.
Usage: python scripts/analyze_evidence.py --run <experiment_id>
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

PILOT_RUN = "20261216T035443Z_pilot_fp_abnormality_claims__vqa_rad_41d492"
OPS = ["L2", "L3", "crop", "mask"]


def _f(v):
    return float(v) if v is not None else float("nan")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--n-rep", type=int, default=1000)
    args = ap.parse_args(argv)

    from evaluation.evidence_diversity import incremental_utility, pairwise
    from evaluation.selective import auroc, selective_risk
    from src.adaptive_inference.acquisition import (
        ConfidenceGuidedPolicy, CostGuidedPolicy, FixedOrderPolicy, RandomPolicy, UtilityGuidedPolicy, simulate,
    )
    from src.adaptive_inference.looks import abnormality_logodds
    from src.utils.paths import REPO_ROOT

    run_dir = REPO_ROOT / "experiments/runs" / args.run
    rows = [json.loads(l) for l in open(run_dir / "evidence.jsonl", encoding="utf-8") if l.strip()]
    meta = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8")) if (run_dir / "metrics.json").exists() else {}
    out: dict = {"run": args.run, "n_questions": len(rows), "n_claims": sum(r["claim"] for r in rows),
                 "model_load_s": meta.get("model_load_s"), "role": "exploratory development data (calibration partition)"}

    # --- reproducibility against the pilot's L1 -------------------------------------------------
    pilot = {}
    for l in open(REPO_ROOT / "experiments/runs" / PILOT_RUN / "looks.jsonl", encoding="utf-8"):
        rec = json.loads(l)
        pilot[rec["item_id"]] = rec
    same, dz = [], []
    for r in rows:
        if r["item_id"] in pilot:
            p1 = pilot[r["item_id"]]["looks"]["L1"]
            l1 = r["evidence"][0]
            same.append(p1["answer"] == l1["detail"]["answer"])
            if l1["score"] is not None:
                dz.append(abs(abnormality_logodds(p1, r["polarity"]) - l1["score"]))
    out["reproducibility"] = {"n_compared": len(same), "identical_L1_answers": int(sum(same)),
                              "max_abs_logodds_difference": round(max(dz), 4) if dz else None,
                              "median_abs_logodds_difference": round(float(np.median(dz)), 4) if dz else None}

    # --- costs ------------------------------------------------------------------------------------
    by_op: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        for e in r["evidence"]:
            by_op[e["operation"]].append(e)
    costs = {}
    for op, evs in by_op.items():
        ok = [e for e in evs if e["status"] == "ok"]
        warm = ok[1:] if len(ok) > 1 else ok
        avg = lambda k, xs: round(float(np.mean([x[k] for x in xs if x[k] is not None])), 4) if xs else None  # noqa: E731
        costs[op] = {"n": len(evs), "ok": len(ok), "failed": sum(e["status"] == "failed" for e in evs),
                     "not_applicable": sum(e["status"] == "not_applicable" for e in evs),
                     "cold_first_call_wall_s": round(ok[0]["wall_s"], 4) if ok else None,
                     "warm_wall_s": avg("wall_s", warm), "warm_generate_s": avg("latency_s", warm),
                     "input_tokens": avg("input_tokens", ok), "visual_tokens": avg("visual_tokens", ok),
                     "output_tokens": avg("output_tokens", ok),
                     "peak_gpu_mb": max((e["peak_gpu_mb"] or 0) for e in ok) if ok else None}
    out["costs"] = costs

    # --- claim-level features ------------------------------------------------------------------------
    claims = [r for r in rows if r["claim"]]
    y = np.array([0 if r["supported"] else 1 for r in claims])
    groups = np.array([r["case_group"] for r in claims])
    ev = [{e["operation"]: e for e in r["evidence"]} for r in claims]
    se_ops = sorted(o for o in by_op if o.startswith("semantic_entropy"))
    X = {"L1": np.array([_f(d["L1"]["score"]) for d in ev])}
    for op in OPS:
        X[op] = np.array([_f(d[op]["score"]) if d.get(op, {}).get("status") == "ok" else np.nan for d in ev])
    for op in se_ops:
        X[op] = np.array([_f(d[op]["detail"].get("claim_agreement")) if d[op]["status"] == "ok" else np.nan for d in ev])
    out["n_claims_errors"] = int(y.sum())
    dropped = [k for k, v in X.items() if k != "L1" and np.isfinite(v).sum() < 20]
    X = {k: v for k, v in X.items() if k not in dropped}
    out["operations_dropped_too_few_results"] = dropped

    # --- regions, crops and masks --------------------------------------------------------------------
    from PIL import Image

    paths = {}
    for l in open(REPO_ROOT / "data/manifests/pilot_fp_question_pool_vqa_rad.jsonl", encoding="utf-8"):
        it = json.loads(l)
        paths[it["item_id"]] = it["local_image_path"]
    areas, flips = [], {"crop": [], "mask": []}
    for r, d in zip(claims, ev):
        box = d.get("propose_region", {}).get("detail", {}).get("box")
        if box:  # box is in original-image pixels; the header gives the original size
            with Image.open(REPO_ROOT / "data/raw/public/vqa_rad" / paths[r["item_id"]]) as im:
                w, h = im.size
            areas.append((box[2] - box[0]) * (box[3] - box[1]) / (w * h))
        for op in flips:
            if d.get(op, {}).get("status") == "ok":
                flips[op].append(d[op]["detail"]["answer"] != d["L1"]["detail"]["answer"])
    n_ok = sum(1 for d in ev if d.get("propose_region", {}).get("status") == "ok")
    a = np.array(areas)
    out["regions"] = {"n_claims": len(claims), "region_ok": n_ok,
                      "box_area_fraction_median": round(float(np.median(a)), 3) if len(a) else None,
                      "boxes_over_half_the_image": int((a > 0.5).sum()), "boxes_under_2pct": int((a < 0.02).sum()),
                      "crop_answer_flip_rate": round(float(np.mean(flips["crop"])), 3) if flips["crop"] else None,
                      "mask_answer_flip_rate": round(float(np.mean(flips["mask"])), 3) if flips["mask"] else None}

    # --- single-operation discrimination --------------------------------------------------------------
    single = {}
    for name, s in X.items():
        ok = np.isfinite(s)
        single[name] = {"n": int(ok.sum()), "auroc_supported": round(auroc(s[ok], 1 - y[ok]), 3),
                        "risk_at_0.7": round(selective_risk(s[ok], y[ok], 0.7), 3),
                        "base_risk": round(float(y[ok].mean()), 3)}
    out["single_operation"] = single

    # --- unlearned fusion: mean log-odds of VLM looks (no fitting, so no overfitting) ----------------
    fusion = {}
    for subset in (["L1", "L2"], ["L1", "L3"], ["L1", "L2", "L3"], ["L1", "crop"], ["L1", "mask"],
                   ["L1", "L2", "L3", "crop"], ["L1", "L2", "L3", "crop", "mask"]):
        if all(c in X for c in subset):
            s = np.mean(np.column_stack([X[c] for c in subset]), axis=1)
            fusion["+".join(subset)] = {"auroc_supported": round(auroc(s, 1 - y), 3),
                                        "risk_at_0.7": round(selective_risk(s, y, 0.7), 3)}
    out["unlearned_fusion_mean_logodds"] = fusion

    # --- semantic entropy ---------------------------------------------------------------------------------
    se = {}
    for op in se_ops:
        ent = [d[op]["detail"] for d in ev if d[op]["status"] == "ok"]
        yy = np.array([yv for yv, d in zip(y, ev) if d[op]["status"] == "ok"])
        res = {"n": len(ent), "unparsed_answer_rate": round(sum(x["n_unparsed"] for x in ent) / max(1, sum(x["n_samples"] for x in ent)), 4)}
        for k in ("2", "3", "5", "10", "15"):
            h = np.array([x["entropy_by_budget"].get(k, np.nan) for x in ent], dtype=float)
            a = np.array([x["agreement_by_budget"].get(k, np.nan) for x in ent], dtype=float)
            if np.isfinite(h).all():
                res[f"budget_{k}"] = {
                    "auroc_neg_entropy": round(auroc(-h, 1 - yy), 3), "auroc_agreement": round(auroc(a, 1 - yy), 3),
                    "risk_at_0.7_agreement": round(selective_risk(a, yy, 0.7), 3),
                    "risk_at_0.7_neg_entropy": round(selective_risk(-h, yy, 0.7), 3),
                    "errors_with_unanimous_wrong_samples": round(float(np.mean((h[yy == 1] == 0) & (a[yy == 1] == 1))), 3),
                    "errors_with_entropy_zero": round(float(np.mean(h[yy == 1] == 0)), 3)}
        se[op] = res
    out["semantic_entropy"] = se

    # --- diversity --------------------------------------------------------------------------------------------
    out["diversity_pairwise"] = [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}
                                 for r in pairwise(X, y)]
    out["incremental_utility"] = [incremental_utility(X, y, groups, base, new, n_rep=args.n_rep)
                                  for base in (["L1"], ["L1", "L2", "L3"])
                                  for new in X if new not in base]

    # --- acquisition --------------------------------------------------------------------------------------------
    wall = {op: costs[op]["warm_wall_s"] for op in costs}
    region_s = wall.get("propose_region") or 0.0

    def cost(op: str, acquired: frozenset) -> float:
        extra = region_s if op in ("crop", "mask") and not ({"crop", "mask"} & acquired) else 0.0
        return float(wall[op]) + extra

    full = cost("L1", frozenset()) + sum(cost(o, frozenset({"L1"})) for o in X if o != "L1")
    budgets = [cost("L1", frozenset())] + [cost("L1", frozenset()) + b for b in (0.25, 0.5, 1.0, 2.0)] + [full]
    order = ["L2", "L3", "crop", "mask"] + se_ops
    policies = [RandomPolicy(), FixedOrderPolicy(order), CostGuidedPolicy(), ConfidenceGuidedPolicy(order, 0.4),
                UtilityGuidedPolicy(), UtilityGuidedPolicy(redundancy_penalty=1.0)]
    acq = []
    for b in budgets:
        for pol in policies:
            res = simulate(pol, X, y, groups, cost, b, k=5, seed=0)
            s = -res["p_error"]
            acq.append({"policy": res["policy"], "budget_s": round(b, 3), "mean_cost_s": round(float(res["cost"].mean()), 3),
                        "mean_ops": round(float(res["n_ops"].mean()), 2), "risk_at_0.7": round(selective_risk(s, y, 0.7), 3),
                        "auroc_supported": round(auroc(s, 1 - y), 3)})
    out["acquisition"] = {"budget_unit": "warm wall-clock seconds per claim (measured)", "results": acq}

    dest = REPO_ROOT / "results/sprint2" / args.run
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "analysis.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"wrote {dest / 'analysis.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
