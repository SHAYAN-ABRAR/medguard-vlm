"""Sprint 3 analysis (exploratory development data only): independent evidence for the primary
model's abnormality claims.

For each development pool, merges per-question evidence from one run per source (Qwen3-VL-2B,
Qwen3-VL-4B, BiomedCLIP) and reports aggregate numbers with counts and 95% cluster-bootstrap
intervals over image/case groups:
  models      2B vs 4B on every usable question (paired) and on their own and shared claims
  configs     E0-E7 on the 2B's claims: grouped 5-fold cross-fitted logistic models (features
              standardized inside folds; 10 fold assignments averaged)
  complement  raw-score discrimination, correlations, error overlap at 70% kept, conditional
              discrimination among high-confidence claims, incremental value beyond E0, strata
  confident   confidently unsupported claims (top-third L1 confidence, 15/15 unanimous samples)
  biomedclip  discrimination on all questions; prompt-family and synonym sensitivity; agreement
  costs       per operation (cold first call vs warm) and per configuration
Intervals resample groups of fixed cross-fitted predictions (folds are not refitted), so they are
somewhat optimistic. Nothing here is confirmatory.

Usage: python scripts/analyze_sprint3.py --qwen2b RUN --qwen4b RUN --biomedclip RUN
           --pools vqa_rad_dev slake_dev_a [--pooled] [--quant-runs NF4_RUN INT8_RUN] [--out NAME]
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
from collections import Counter

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from evaluation.bootstrap import group_index, percentile_ci, resample_groups
from evaluation.evidence_diversity import _log_loss, crossfit, incremental_utility, pairwise
from evaluation.selective import selective_risk
from src.utils.paths import REPO_ROOT

RUNS = REPO_ROOT / "experiments" / "runs"
SPRINT2_RUN = "20261216T052430Z_sprint2_verification_ops__vqa_rad_dev_eb8da9"
CONFIGS = {"E0": ["z2"], "E1": ["z4"], "E2": ["clip"], "E3": ["z2", "clip"], "E4": ["z2", "z4"],
           "E5": ["z2", "z4", "clip"], "E6": ["se"], "E7": ["fixed2"]}
SOURCES = ["z2", "z4", "clip", "se", "zL2", "zL3", "fixed2"]
COVERAGE, K, REPEATS = 0.7, 5, 10
GENERIC = {"abnormal", "abnormality", "abnormalities", "wrong"}
nan = float("nan")


def read(run: str, pool: str, repeat: int | None = 0) -> dict[str, dict]:
    with open(RUNS / run / f"evidence_{pool}.jsonl", encoding="utf-8") as fh:
        return {r["item_id"]: r for r in map(json.loads, fh) if repeat is None or r.get("repeat", 0) == repeat}


def ev(rec: dict, op: str) -> dict | None:
    return next((e for e in rec["evidence"] if e["operation"] == op and e["status"] == "ok"), None)


def num(e: dict | None, key: str = "score") -> float:
    v = None if e is None else (e.get(key) if key in e else e["detail"].get(key))
    return nan if v is None else float(v)


def mass(e: dict | None) -> float:
    return nan if e is None or e["detail"].get("lp_yes") is None else float(
        np.exp(e["detail"]["lp_yes"]) + np.exp(e["detail"]["lp_no"]))


def table(a: argparse.Namespace, pool: str) -> dict[str, np.ndarray]:
    r2, r4, rc = read(a.qwen2b, pool), read(a.qwen4b, pool), read(a.biomedclip, pool)
    ids = sorted(r2)
    if not set(ids) == set(r4) == set(rc):
        raise SystemExit(f"{pool}: the runs cover different questions")
    rows = []
    for i in ids:
        x2, x4, xc = r2[i], r4[i], rc[i]
        l1, l14, c = ev(x2, "L1"), ev(x4, "L1"), ev(xc, "biomedclip")
        normal = "no" if x2["polarity"] == "yes_is_abnormal" else "yes"
        pairs = c["detail"]["pairs"] if c else {}
        rows.append({
            "group": x2["case_group"], "modality": x2["modality"] or "unstated", "abn": bool(x2["supported"]),
            "finding": "generic" if (x2["polarity"] != "yes_is_abnormal" or (x2["matched"] or "").lower() in GENERIC)
            else (x2["matched"] or "").lower(),
            "claim2": bool(x2["claim"]), "claim4": bool(x4["claim"]),
            "normal2": (l1 or {}).get("detail", {}).get("answer") == normal,
            "normal4": (l14 or {}).get("detail", {}).get("answer") == normal,
            "z2": num(l1), "z4": num(l14), "zL2": num(ev(x2, "L2")), "zL3": num(ev(x2, "L3")),
            "se": num(ev(x2, "semantic_entropy@T1")), "se_agree": num(ev(x2, "semantic_entropy@T1"), "claim_agreement"),
            "mass2": mass(l1), "mass4": mass(l14), "clip": num(c),
            **{f"fam_{k[7:]}": v["margin"] for k, v in pairs.items() if k.startswith("family:")},
            **{f"pos_{k[7:]}": v["pos"] for k, v in pairs.items() if k.startswith("family:")},
            **{f"neg_{k[7:]}": v["neg"] for k, v in pairs.items() if k.startswith("family:")},
            "syn": {k[8:]: v["margin"] for k, v in pairs.items() if k.startswith("synonym:")},
        })
    T = {k: np.array([r[k] for r in rows], dtype=object if k == "syn" else None) for k in rows[0]}
    T["fixed2"] = (T["z2"] + T["zL2"]) / 2
    T["correct2"] = (T["claim2"] & T["abn"]) | (T["normal2"] & ~T["abn"])
    T["correct4"] = (T["claim4"] & T["abn"]) | (T["normal4"] & ~T["abn"])
    return T


def concat(tables: list[dict]) -> dict[str, np.ndarray]:
    return {k: np.concatenate([t[k] for t in tables]) for k in tables[0]}


def sub(T: dict, m: np.ndarray) -> dict:
    return {k: v[m] for k, v in T.items()}


def auc(y: np.ndarray, s: np.ndarray) -> float:
    y, s = np.asarray(y, bool), np.asarray(s, float)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else nan


def ap(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y, bool)
    return float(average_precision_score(y, s)) if 0 < y.sum() < len(y) else nan


def boot(fn, g: np.ndarray, n_rep: int, seed: int = 0) -> dict[str, list[float]]:
    """{key: [point, lo, hi]} with a cluster bootstrap over groups g."""
    point = fn(np.arange(len(g)))
    index, rng = group_index(g), np.random.default_rng(seed)
    reps = [fn(resample_groups(index, rng)) for _ in range(n_rep)]
    return {k: [round(point[k], 4)] + [round(x, 4) for x in percentile_ci(np.array([r[k] for r in reps]))]
            for k in point}


def cf(X: dict, y: np.ndarray, g: np.ndarray, cols: list[str]) -> np.ndarray:
    return np.mean([crossfit(X, y, g, cols, k=K, seed=s, scale=True) for s in range(REPEATS)], axis=0)


def models(T: dict, n_rep: int) -> dict:
    a, g = T["abn"], T["group"]

    def fn(i):
        o = {"acc2": T["correct2"][i].mean(), "acc4": T["correct4"][i].mean(), "auc2": auc(a[i], T["z2"][i]),
             "auc4": auc(a[i], T["z4"][i])}
        return {**o, "acc4-acc2": o["acc4"] - o["acc2"], "auc4-auc2": o["auc4"] - o["auc2"]}

    out = {"n_questions": len(a), "n_reference_abnormal": int(a.sum()), "paired_all_questions": boot(fn, g, n_rep),
           "claim_agreement": round(float(np.mean(T["claim2"] == T["claim4"])), 4)}
    for name, m, z in (("own_claims_2b", T["claim2"], "z2"), ("own_claims_4b", T["claim4"], "z4"),
                       ("shared_claims", T["claim2"] & T["claim4"], None)):
        y = ~a[m]
        fn = ((lambda i, y=y, m=m: {"auc_2b": auc(y[i], -T["z2"][m][i]), "auc_4b": auc(y[i], -T["z4"][m][i]),
                                    "auc_4b-2b": auc(y[i], -T["z4"][m][i]) - auc(y[i], -T["z2"][m][i])})
              if z is None else (lambda i, y=y, m=m, z=z: {"auc_error": auc(y[i], -T[z][m][i])}))
        out[name] = {"n_claims": int(m.sum()), "n_errors": int(y.sum()), "unsupported_rate": round(float(y.mean()), 4),
                     **boot(fn, g[m], n_rep)}
    for k in ("2", "4"):
        ms, z, cl = T[f"mass{k}"], T[f"z{k}"], T[f"claim{k}"]
        parsed = cl | T[f"normal{k}"]
        out[f"token_confidence_{k}b"] = {
            "yes_no_mass_median": round(float(np.nanmedian(ms)), 4), "yes_no_mass_p05": round(float(np.nanpercentile(ms, 5)), 4),
            "share_mass_below_0.9": round(float(np.nanmean(ms < 0.9)), 4), "unparsed_answers": int((~parsed).sum()),
            "answer_vs_logodds_sign_mismatch": int(((z > 0) != cl)[parsed].sum())}
    return out


def configs(T: dict, n_rep: int) -> dict:
    m = T["claim2"] & np.all([np.isfinite(T[c]) for c in ("z2", "z4", "clip", "se", "fixed2")], axis=0)
    y, g = (~T["abn"][m]).astype(float), T["group"][m]
    X = {c: T[c][m] for c in ("z2", "z4", "clip", "se", "fixed2")}
    P = {e: cf(X, y, g, cols) for e, cols in CONFIGS.items()}

    def fn(i):
        o = {}
        for e, p in P.items():
            for k, v in {"auroc": auc(y[i], p[i]), "auprc": ap(y[i], p[i]), "logloss": _log_loss(p[i], y[i]),
                         "brier": float(np.mean((p[i] - y[i]) ** 2)), "risk70": selective_risk(-p[i], y[i], COVERAGE)}.items():
                o[f"{e}.{k}"] = v
                if e != "E0":
                    o[f"{e}-E0.{k}"] = v - o[f"E0.{k}"]
        return o

    return {"n_claims": int(m.sum()), "n_errors": int(y.sum()), "n_groups": len(set(g)),
            "claims_dropped_missing": int(T["claim2"].sum() - m.sum()), "metrics": boot(fn, g, n_rep)}


def complement(T: dict, n_rep: int) -> dict:
    m = T["claim2"] & np.isfinite(T["z4"]) & np.isfinite(T["clip"])
    C = sub(T, m)
    y, g = ~C["abn"], C["group"]
    singles = boot(lambda i: {f"{s}.{k}": f(y[i], -C[s][i]) for s in SOURCES for k, f in (("auroc", auc), ("auprc", ap))
                              if np.isfinite(C[s]).all()}, g, n_rep)
    srcs = [s for s in ("z2", "z4", "clip", "se") if np.isfinite(C[s]).all()]
    corr = {f"{s}~{t}": round(float(spearmanr(C[s], C[t])[0]), 4) for j, s in enumerate(srcs) for t in srcs[j + 1:]}
    hi = C["z2"] >= np.quantile(C["z2"], 2 / 3)
    H = sub(C, hi)
    yh = ~H["abn"]
    conditional = {"n_claims": int(hi.sum()), "n_errors": int(yh.sum()),
                   **boot(lambda i: {s: auc(yh[i], -H[s][i]) for s in ("z4", "clip", "se")}, H["group"], n_rep)}
    incremental = [incremental_utility({s: C[s] for s in ("z2", "z4", "clip", "se", "zL2")}, y.astype(float), g, ["z2"], s,
                                       coverage=COVERAGE, n_rep=n_rep, scale=True) for s in ("z4", "clip", "se", "zL2")]
    strata = {}
    for key in ("modality", "finding"):
        for v, n in Counter(C[key]).most_common():
            s = C[key] == v
            if n >= 10 and 3 <= y[s].sum() <= n - 3:
                strata[f"{key}={v}"] = {"n": int(n), "n_errors": int(y[s].sum()),
                                        **{src: round(auc(y[s], -C[src][s]), 3) for src in ("z2", "z4", "clip", "se")}}
    return {"n_claims": int(m.sum()), "n_errors": int(y.sum()), "single_source_error_detection": singles,
            "spearman": corr, "overlap_at_70pct_kept": pairwise({s: C[s] for s in srcs}, y, COVERAGE),
            "high_confidence_top_third": conditional, "incremental_beyond_E0": incremental, "strata": strata}


def confident(T: dict, n_rep: int) -> dict:
    C = sub(T, T["claim2"])
    err, hi, unan = ~C["abn"], C["z2"] >= np.quantile(C["z2"], 2 / 3), C["se_agree"] >= 1.0
    S = sub(C, hi & unan)
    ys = ~S["abn"]
    below = C["clip"] < np.median(C["clip"])
    frac = lambda x, m: round(float(x[m].mean()), 4) if m.any() else nan  # noqa: E731
    return {"n_claims": len(err), "n_unsupported": int(err.sum()), "n_high_confidence": int(hi.sum()),
            "n_high_and_unanimous": int((hi & unan).sum()), "n_confidently_unsupported": int((err & hi & unan).sum()),
            "n_confidently_supported": int((~err & hi & unan).sum()), "n_unanimous_unsupported_any_confidence": int((err & unan).sum()),
            "share_4b_disagrees": {"confidently_unsupported": frac(~C["claim4"], err & hi & unan),
                                   "confidently_supported": frac(~C["claim4"], ~err & hi & unan)},
            "share_clip_below_median": {"confidently_unsupported": frac(below, err & hi & unan),
                                        "confidently_supported": frac(below, ~err & hi & unan)},
            "within_high_and_unanimous": boot(lambda i: {s: auc(ys[i], -S[s][i]) for s in ("z4", "clip")}, S["group"], n_rep)
            if 0 < ys.sum() < len(ys) else "not estimable (one class only)"}


def biomedclip(T: dict, n_rep: int) -> dict:
    a, g = T["abn"], T["group"]
    fams = sorted(k for k in T if k.startswith("fam_"))
    out = {"n_questions": len(a), "discrimination_all_questions": boot(
        lambda i: {"ensemble": auc(a[i], T["clip"][i]), **{f[4:]: auc(a[i], T[f][i]) for f in fams}}, g, n_rep),
        "mean_similarity": {f[4:]: {"pos": round(float(np.mean(T["pos_" + f[4:]])), 4), "neg": round(float(np.mean(T["neg_" + f[4:]])), 4),
                                    "margin": round(float(np.mean(T[f])), 4)} for f in fams},
        "family_spearman": {f"{f[4:]}~{h[4:]}": round(float(spearmanr(T[f], T[h])[0]), 4) for j, f in enumerate(fams) for h in fams[j + 1:]},
        "agreement_with_2b": {"spearman_clip_z2": round(float(spearmanr(T["clip"], T["z2"])[0]), 4),
                              "same_sign_share": round(float(np.mean(np.sign(T["clip"]) == np.sign(T["z2"]))), 4)},
        "by_modality": {v: {"n": int((T["modality"] == v).sum()), "auroc": round(auc(a[T["modality"] == v], T["clip"][T["modality"] == v]), 3)}
                        for v in sorted(set(T["modality"]))}}
    syn = {}
    for s in sorted({k for d in T["syn"] for k in d}):
        m = np.array([s in d for d in T["syn"]])
        vals = np.array([d[s] for d in T["syn"][m]])
        syn[s] = {"n": int(m.sum()), "auroc": round(auc(a[m], vals), 3),
                  "auroc_negation_family_same_questions": round(auc(a[m], T["fam_negation"][m]), 3),
                  "spearman_with_negation_family": round(float(spearmanr(vals, T["fam_negation"][m])[0]), 3) if m.sum() > 2 else nan}
    have = np.array([len(d) > 0 for d in T["syn"]])
    sd = [np.std([T["fam_negation"][i], *T["syn"][i].values()]) for i in np.flatnonzero(have)]
    out["synonyms"] = {"n_questions_with_synonyms": int(have.sum()), "mean_within_question_sd_of_margin": round(float(np.mean(sd)), 4),
                       "mean_abs_negation_margin": round(float(np.mean(np.abs(T["fam_negation"][have]))), 4), "by_synonym": syn}
    return out


def costs(a: argparse.Namespace, pools: list[str], T: dict) -> dict:
    out = {}
    for src, run, ops in (("qwen2b", a.qwen2b, ("L1", "L2", "L3", "semantic_entropy@T1")), ("qwen4b", a.qwen4b, ("L1",)),
                          ("biomedclip", a.biomedclip, ("biomedclip",))):
        recs = [r for p in pools for r in read(run, p).values()]
        info = json.loads((RUNS / run / "metrics.json").read_text(encoding="utf-8"))
        row = {k: info.get(k) for k in ("model_load_s", "gpu_allocated_after_load_mb", "rss_before_load_mb", "after_load_rss_mb",
                                        "after_load_peak_rss_mb", "end_peak_rss_mb", "peak_gpu_mb", "failed_operations", "records")}
        for op in ops:
            es = [e for r in recs for e in r["evidence"] if e["operation"] == op]
            ok = [e for e in es if e["status"] == "ok"]
            lat = np.array([e["latency_s"] for e in ok[1:]])  # first call of the run = cold, reported separately
            row[op] = {"n": len(es), "failure_rate": round(1 - len(ok) / max(len(es), 1), 4),
                       "cold_first_latency_s": round(ok[0]["latency_s"], 3) if ok else None,
                       "warm_latency_mean_s": round(float(lat.mean()), 4), "warm_latency_median_s": round(float(np.median(lat)), 4),
                       "wall_mean_s": round(float(np.mean([e["wall_s"] for e in ok[1:]])), 4),
                       "input_tokens_mean": round(float(np.mean([e["input_tokens"] for e in ok])), 1),
                       "visual_tokens_mean": round(float(np.mean([e["visual_tokens"] or 0 for e in ok])), 1),
                       "output_tokens_mean": round(float(np.mean([e["output_tokens"] for e in ok])), 2),
                       "peak_gpu_mb_max": round(max(e["peak_gpu_mb"] or 0 for e in ok))}
        out[src] = row
    per = {"E0": ["qwen2b.L1"], "E1": ["qwen4b.L1"], "E2": ["biomedclip.biomedclip"], "E3": ["qwen2b.L1", "biomedclip.biomedclip"],
           "E4": ["qwen2b.L1", "qwen4b.L1"], "E5": ["qwen2b.L1", "qwen4b.L1", "biomedclip.biomedclip"],
           "E6": ["qwen2b.L1", "qwen2b.semantic_entropy@T1"], "E7": ["qwen2b.L1", "qwen2b.L2"]}
    out["warm_gpu_seconds_per_claim"] = {e: round(sum(out[k.split(".")[0]][k.split(".", 1)[1]]["warm_latency_mean_s"] for k in ks), 4)
                                         for e, ks in per.items()}
    out["calls_per_claim"] = {e: len(ks) for e, ks in per.items()}
    return out


def reproducibility(a: argparse.Namespace) -> dict:
    s2 = {}
    with open(RUNS / SPRINT2_RUN / "evidence.jsonl", encoding="utf-8") as fh:
        for r in map(json.loads, fh):
            s2[r["item_id"]] = r
    s3 = read(a.qwen2b, "vqa_rad_dev")
    dz = [abs(num(ev(s3[i], "L1")) - num(ev(s2[i], "L1"))) for i in s3 if i in s2]
    same_se = [ev(s3[i], "semantic_entropy@T1")["detail"]["clusters"] == ev(s2[i], "semantic_entropy@T1")["detail"]["clusters"]
               for i in s3 if i in s2 and ev(s3[i], "semantic_entropy@T1") and ev(s2[i], "semantic_entropy@T1")]
    return {"n_items": len(dz), "max_abs_delta_L1_logodds": round(max(dz), 6),
            "semantic_entropy_identical_samples": f"{sum(same_se)}/{len(same_se)}"}


def quantization(a: argparse.Namespace) -> dict:
    out, z = {}, {}
    for run in a.quant_runs:
        info = json.loads((RUNS / run / "metrics.json").read_text(encoding="utf-8"))
        prec = json.loads((RUNS / run / "run.json").read_text(encoding="utf-8"))["config"]["precision"]
        r0, r1 = read(run, "vqa_rad_dev", 0), read(run, "vqa_rad_dev", 1)
        z0 = {i: num(ev(r, "L1")) for i, r in r0.items()}
        same = [ev(r0[i], "L1")["detail"]["answer"] == ev(r1[i], "L1")["detail"]["answer"] for i in r0 if i in r1]
        lat = [ev(r, "L1")["latency_s"] for r in list(r0.values())[1:] + list(r1.values())]
        out[prec] = {"n_items": len(r0), **{k: info.get(k) for k in ("model_load_s", "gpu_allocated_after_load_mb", "after_load_peak_rss_mb",
                                                                       "end_peak_rss_mb", "peak_gpu_mb", "failed_operations")},
                     "warm_latency_median_s": round(float(np.median(lat)), 4),
                     "repeat_answers_identical": f"{sum(same)}/{len(same)}",
                     "repeat_max_abs_delta_logodds": round(max(abs(z0[i] - num(ev(r1[i], "L1"))) for i in r0 if i in r1), 6)}
        z[prec] = z0
    if len(z) == 2:
        (p, zp), (q, zq) = z.items()
        common = sorted(set(zp) & set(zq))
        out[f"{p}_vs_{q}"] = {"n": len(common), "spearman_logodds": round(float(spearmanr([zp[i] for i in common], [zq[i] for i in common])[0]), 4),
                              "answer_sign_agreement": round(float(np.mean([(zp[i] > 0) == (zq[i] > 0) for i in common])), 4)}
    main_prec = json.loads((RUNS / a.qwen4b / "run.json").read_text(encoding="utf-8"))["config"]["precision"]
    main4 = {i: num(ev(r, "L1")) for i, r in read(a.qwen4b, "vqa_rad_dev").items()}
    if main_prec in z:  # same precision in a separate process: run-to-run reproducibility
        common = [i for i in z[main_prec] if i in main4]
        out[f"cross_process_{main_prec}_max_abs_delta_vs_main_run"] = round(max(abs(z[main_prec][i] - main4[i]) for i in common), 6)
    return out


def f3(v) -> str:
    return "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.3f}"


def ci(x: list[float]) -> str:
    return f"{f3(x[0])} [{f3(x[1])}, {f3(x[2])}]"


def markdown(res: dict) -> str:
    L = []
    for name, r in res["pools"].items():
        c = r["configs"]
        M = c["metrics"]
        L += [f"## {name}", "", f"E-configurations on the 2B's claims: n = {c['n_claims']} claims, {c['n_errors']} unsupported, "
              f"{c['n_groups']} groups. AUROC/AUPRC: detecting unsupported claims from cross-fitted P(error).", "",
              "| Config | AUROC [95% CI] | AUPRC | Log-loss | Brier | Risk at 70% kept | ΔAUROC vs E0 [95% CI] | ΔLog-loss vs E0 [95% CI] |",
              "|---|---|---|---|---|---|---|---|"]
        for e in CONFIGS:
            d = "" if e == "E0" else f"| {ci(M[f'{e}-E0.auroc'])} | {ci(M[f'{e}-E0.logloss'])} |"
            L.append(f"| {e} {'+'.join(CONFIGS[e])} | {ci(M[f'{e}.auroc'])} | {f3(M[f'{e}.auprc'][0])} | {f3(M[f'{e}.logloss'][0])} | "
                     f"{f3(M[f'{e}.brier'][0])} | {ci(M[f'{e}.risk70'])} " + (d or "| | |"))
        mo = r["models"]
        P = mo["paired_all_questions"]
        L += ["", f"Models on all {mo['n_questions']} usable questions ({mo['n_reference_abnormal']} reference-abnormal): "
              f"accuracy 2B {ci(P['acc2'])}, 4B {ci(P['acc4'])}, Δ {ci(P['acc4-acc2'])}; abnormality AUROC 2B {ci(P['auc2'])}, "
              f"4B {ci(P['auc4'])}, Δ {ci(P['auc4-auc2'])}. Own claims: 2B {mo['own_claims_2b']['n_claims']} "
              f"({mo['own_claims_2b']['n_errors']} unsupported, error AUROC {ci(mo['own_claims_2b']['auc_error'])}); 4B "
              f"{mo['own_claims_4b']['n_claims']} ({mo['own_claims_4b']['n_errors']} unsupported, error AUROC {ci(mo['own_claims_4b']['auc_error'])}). "
              f"Shared claims {mo['shared_claims']['n_claims']}: 2B {ci(mo['shared_claims']['auc_2b'])}, 4B {ci(mo['shared_claims']['auc_4b'])}, "
              f"Δ {ci(mo['shared_claims']['auc_4b-2b'])}.", "", "| Added to E0 | n | ΔLog-loss reduction [95% CI] | Δrisk reduction at 70% [95% CI] |",
              "|---|---|---|---|"]
        for inc in r["complement"]["incremental_beyond_E0"]:
            L.append(f"| {inc['new']} | {inc['n']} | {f3(inc['logloss_reduction'])} [{f3(inc['logloss_reduction_ci95'][0])}, "
                     f"{f3(inc['logloss_reduction_ci95'][1])}] | {f3(inc['risk_reduction_at_coverage'])} [{f3(inc['risk_reduction_ci95'][0])}, "
                     f"{f3(inc['risk_reduction_ci95'][1])}] |")
        L.append("")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap_ = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for s in ("qwen2b", "qwen4b", "biomedclip"):
        ap_.add_argument(f"--{s}", required=True)
    ap_.add_argument("--pools", nargs="+", required=True)
    ap_.add_argument("--pooled", action="store_true", help="also analyse the listed pools together")
    ap_.add_argument("--quant-runs", nargs="*", default=[])
    ap_.add_argument("--n-rep", type=int, default=1000)
    ap_.add_argument("--out", default="sprint3_exploration")
    a = ap_.parse_args(argv)
    tables = {p: table(a, p) for p in a.pools}
    if a.pooled and len(tables) > 1:
        tables["pooled:" + "+".join(a.pools)] = concat(list(tables.values()))
    res = {"runs": {"qwen2b": a.qwen2b, "qwen4b": a.qwen4b, "biomedclip": a.biomedclip, "quantization": a.quant_runs},
           "settings": {"coverage": COVERAGE, "folds": K, "fold_repeats": REPEATS, "n_rep": a.n_rep, "configs": CONFIGS},
           "pools": {}}
    for name, T in tables.items():
        print(f"analysing {name} ...", flush=True)
        res["pools"][name] = {"models": models(T, a.n_rep), "configs": configs(T, a.n_rep), "complement": complement(T, a.n_rep),
                              "confident": confident(T, a.n_rep), "biomedclip": biomedclip(T, a.n_rep)}
    res["costs"] = costs(a, a.pools, tables[a.pools[0]])
    if "vqa_rad_dev" in a.pools:
        res["reproducibility_vs_sprint2"] = reproducibility(a)
    if a.quant_runs:
        res["quantization"] = quantization(a)
    out = REPO_ROOT / "results" / "sprint3" / a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_text(json.dumps(res, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                                       encoding="utf-8")
    (out / "tables.md").write_text(markdown(res), encoding="utf-8")
    print(f"written: {out.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
