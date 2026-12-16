"""Analysis of the false-positive-abnormality pilot (calibrated confidence vs.
fixed second look vs. adaptive rechecking at matched coverage and budget).

Inputs: the question pool (QuestionItem JSONL) and per-item look records
written by scripts/run_baseline.py. Outputs are aggregate tables only.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.adaptive_inference.looks import abnormality_logodds
from src.adaptive_inference.policies import ClaimArrays, MethodOutput, fit_maps, score_methods
from src.claim_extraction.claims import AbnormalityClaim, QuestionItem, tie_key

from .bootstrap import group_index, percentile_ci, resample_groups
from .selective import all_metrics

LOOK_IDS = ("L1", "L2", "L3")
COST_FIELDS = ("prompt_tokens", "generated_tokens", "latency_s", "total_latency_s", "peak_gpu_memory_mb")


def load_pool(path: Path) -> list[QuestionItem]:
    with open(path, encoding="utf-8") as fh:
        return [QuestionItem.from_dict(json.loads(line)) for line in fh if line.strip()]


def load_look_records(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not Path(path).exists():
        return out
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                out[rec["item_id"]] = rec
    return out


@dataclass
class ClaimBuild:
    claims: list[AbnormalityClaim]
    diagnostics: dict[str, Any]


def build_claims(items: list[QuestionItem], records: dict[str, dict[str, Any]]) -> ClaimBuild:
    """A claim = L1's canonical answer equals the item's abnormal answer."""
    diag: Counter = Counter()
    claims: list[AbnormalityClaim] = []
    for it in items:
        rec = records.get(it.item_id)
        if rec is None:
            diag["missing_record"] += 1
            continue
        looks = rec["looks"]
        l1 = looks.get("L1")
        if l1 is None:
            diag["missing_L1"] += 1
            continue
        if l1["answer"] not in ("yes", "no"):
            diag["L1_unparseable"] += 1
            continue
        z1 = abnormality_logodds(l1, it.polarity)
        if (z1 > 0) != (l1["answer"] == it.abnormal_answer):
            diag["L1_text_vs_logit_disagree"] += 1
        if l1["answer"] != it.abnormal_answer:
            diag["L1_normal_answer"] += 1
            continue
        missing = [lid for lid in LOOK_IDS[1:] if lid not in looks]
        if missing:
            diag["claim_missing_recheck_looks"] += 1
            continue
        z = {lid: abnormality_logodds(looks[lid], it.polarity) for lid in LOOK_IDS}
        costs = {lid: {f: looks[lid].get(f) for f in COST_FIELDS} for lid in LOOK_IDS}
        for lid in LOOK_IDS[1:]:
            if looks[lid]["answer"] not in ("yes", "no"):
                diag[f"{lid}_unparseable"] += 1
            elif looks[lid]["answer"] != it.abnormal_answer:
                diag[f"{lid}_flips_to_normal"] += 1
        claims.append(AbnormalityClaim(item=it, z=z, costs=costs))
    diag["n_items"] = len(items)
    diag["n_claims"] = len(claims)
    diag["n_unsupported_claims"] = sum(c.error for c in claims)
    return ClaimBuild(claims, dict(diag))


def to_arrays(claims: list[AbnormalityClaim]) -> ClaimArrays:
    cost = {}
    for lid in LOOK_IDS:
        for f in COST_FIELDS:
            vals = [c.costs[lid].get(f) for c in claims]
            cost[f"{lid}:{f}"] = np.array([np.nan if v is None else float(v) for v in vals], dtype=float)
    return ClaimArrays(
        item_ids=np.array([c.item.item_id for c in claims], dtype=object),
        groups=np.array([c.item.case_group for c in claims], dtype=object),
        z1=np.array([c.z["L1"] for c in claims], dtype=float),
        z2=np.array([c.z["L2"] for c in claims], dtype=float),
        z3=np.array([c.z["L3"] for c in claims], dtype=float),
        errors=np.array([c.error for c in claims], dtype=int),
        tie=np.array([tie_key(c.item.item_id) for c in claims], dtype=float),
        cost=cost,
    )


def _metrics_for(output: MethodOutput, ev: ClaimArrays, coverages: list[float]) -> dict[str, float]:
    if isinstance(output.scores, list):
        per = [all_metrics(s, ev.errors, coverages) for s in output.scores]
        return {k: float(np.mean([p[k] for p in per])) for k in per[0]}
    return all_metrics(output.scores, ev.errors, coverages)


def method_costs(output: MethodOutput, ev: ClaimArrays) -> dict[str, float]:
    n = len(ev)
    used = np.asarray(output.looks_used, dtype=float)   # (n, 3) in [0, 1]
    res = {"calls_per_claim": output.calls / n if n else float("nan")}
    for f in ("prompt_tokens", "generated_tokens", "latency_s", "total_latency_s"):
        tot = 0.0
        for j, lid in enumerate(LOOK_IDS):
            v = np.nan_to_num(ev.cost.get(f"{lid}:{f}", np.zeros(n)), nan=0.0)
            tot += float(np.sum(used[:, j] * v))
        res[f"{f}_per_claim"] = tot / n if n else float("nan")
    peaks = []
    for j, lid in enumerate(LOOK_IDS):
        v = ev.cost.get(f"{lid}:peak_gpu_memory_mb")
        if v is not None and np.any(used[:, j] > 0):
            vv = v[used[:, j] > 0]
            if np.any(np.isfinite(vv)):
                peaks.append(float(np.nanmax(vv)))
    res["peak_gpu_memory_mb"] = max(peaks) if peaks else float("nan")
    return res


def evaluate_once(cal: ClaimArrays, ev: ClaimArrays, coverages: list[float], n_random: int,
                  rng: np.random.Generator, with_costs: bool = False) -> dict[str, dict[str, float]]:
    maps = fit_maps(cal)
    outs = score_methods(ev, maps, rng=rng, n_random=n_random)
    res = {}
    for name, o in outs.items():
        m = _metrics_for(o, ev, coverages)
        m["n_claims"] = float(len(ev))
        m["error_rate_all_claims"] = float(ev.errors.mean()) if len(ev) else float("nan")
        if with_costs:
            m.update(method_costs(o, ev))
        res[name] = m
    if with_costs:
        res["_maps"] = {k: v.to_dict() for k, v in maps.items()}  # type: ignore[assignment]
    return res


def cluster_bootstrap(cal: ClaimArrays, ev: ClaimArrays, coverages: list[float], n_rep: int,
                      n_random: int, seed: int) -> dict[str, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    cal_idx, ev_idx = group_index(cal.groups), group_index(ev.groups)
    reps: dict[str, dict[str, list[float]]] = {}
    skipped = 0
    for _ in range(n_rep):
        c = cal.take(resample_groups(cal_idx, rng))
        e = ev.take(resample_groups(ev_idx, rng))
        if len(c) < 4 or len(e) < 4:
            skipped += 1
            continue
        r = evaluate_once(c, e, coverages, n_random, rng)
        for meth, metrics in r.items():
            if meth.startswith("_"):
                continue
            slot = reps.setdefault(meth, {})
            for k, v in metrics.items():
                slot.setdefault(k, []).append(v)
    out = {m: {k: np.asarray(v, dtype=float) for k, v in d.items()} for m, d in reps.items()}
    out["_meta"] = {"n_requested": np.asarray([n_rep]), "n_skipped": np.asarray([skipped])}
    return out


def summarize(point: dict[str, dict[str, float]], boot: dict[str, dict[str, np.ndarray]],
              comparisons: list[tuple[str, str]], metric_keys: list[str]) -> dict[str, Any]:
    rows = []
    boot = {k: v for k, v in boot.items() if not k.startswith("_")}
    for meth, metrics in point.items():
        if meth.startswith("_"):
            continue
        for k, v in metrics.items():
            lo, hi = percentile_ci(boot.get(meth, {}).get(k, np.array([]))) if k in metric_keys else (None, None)
            rows.append({"method": meth, "metric": k, "estimate": v, "ci95_low": lo, "ci95_high": hi})
    diffs = []
    for a, b in comparisons:
        for k in metric_keys:
            if a not in point or b not in point:
                continue
            est = point[a][k] - point[b][k]
            va, vb = boot.get(a, {}).get(k), boot.get(b, {}).get(k)
            if va is not None and vb is not None and va.size == vb.size and va.size:
                d = va - vb
                lo, hi = percentile_ci(d)
                frac_neg = float(np.mean(d[np.isfinite(d)] < 0)) if np.isfinite(d).any() else float("nan")
            else:
                lo = hi = frac_neg = float("nan")
            verdict = ("inconclusive" if not (np.isfinite(lo) and np.isfinite(hi)) or lo <= 0 <= hi
                       else ("first_lower" if hi < 0 else "first_higher"))
            diffs.append({"comparison": f"{a} - {b}", "metric": k, "estimate": est, "ci95_low": lo,
                          "ci95_high": hi, "bootstrap_frac_below_0": frac_neg, "verdict": verdict})
    return {"metrics": rows, "differences": diffs}
