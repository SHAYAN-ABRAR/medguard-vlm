"""Sprint 4 analysis: the 2B and 4B used directly against a 2B -> 4B cascade, on the same questions.

Applies configs/sprint4/analysis_plan.yaml (committed before these numbers existed): costs come
from the Sprint 4 hardware benchmark, the primary escalation fraction f* is chosen from cost
alone, and the GO / RETHINK / STOP gate is evaluated mechanically. Predictions are the cached
Sprint 3 ones; the benchmark adds the missing 1024 px looks and re-checks the rest.
Exploratory: development data that earlier sprints already analysed, not independent validation.

Output: results/sprint4/{analysis.json, tables.md} (aggregate only).
Usage: python scripts/analyze_sprint4.py
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

import json
import re
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
from PIL import Image

from analyze_sprint3 import GENERIC, RUNS, ev, num, read
from evaluation.cascade import Policy, _prob, bootstrap_weights, evaluate, run_policies, with_ci
from evaluation.protocol_tools import required_n
from evaluation.selective import auroc
from run_sprint3_evidence import load_items
from src.adaptive_inference.acquisition import grouped_folds
from src.utils.config import load_yaml
from src.utils.paths import REPO_ROOT

RUN_2B = "20261217T170631Z_sprint3_qwen2b_bf16__vqa_rad_dev+slake_dev_a+slake_dev_b_ee641f"
RUN_4B = {"nf4": "20261217T175841Z_sprint3_qwen4b_nf4__vqa_rad_dev+slake_dev_a+slake_dev_b_08b2b5",
          "int8": "20261217T175006Z_sprint3_qwen4b_int8__vqa_rad_dev+slake_dev_a+slake_dev_b_584321"}
RUN_L2 = "20261222T153217Z_sprint4_bench_resident_f08fb9"          # the 257 looks Sprint 3 lacked; its timings straddle a power change
CAPPED = {"load_2b": "20261222T152210Z_sprint4_bench_load_2b_4bbfbd", "load_4b": "20261222T152457Z_sprint4_bench_load_4b_00114a",
          "switch": "20261222T152909Z_sprint4_bench_switch_c2718a"}        # without mains power, GPU held at 40 W
LOOKS = {"2b": "2b_L1", "4b": "4b_L1", "L2": "2b_L2"}
COVERAGES = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
VERSUS = ("4b", "random_escalation", "random_routing", "router", "recheck")
FIELDS = ("p", "conf", "abn", "cost", "used_4b")


def bench(mode: str) -> tuple[str, dict]:
    """Latest completed development run of one benchmark mode."""
    for d in sorted(RUNS.glob(f"*_sprint4_bench_{mode}_*"), reverse=True):
        if re.fullmatch(rf"\w+Z_sprint4_bench_{mode}_[0-9a-f]{{6}}", d.name) and (d / "metrics.json").exists():
            if json.loads((d / "run.json").read_text(encoding="utf-8"))["phase"] == "development":
                return d.name, json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    raise SystemExit(f"no completed benchmark run for mode {mode}")


def questions(plan: dict, precision: str, resident: str) -> tuple[dict, dict]:
    """The question table, and a check of cached against re-run log-odds on the timing subset."""
    regions = load_yaml(REPO_ROOT / "configs/sprint3/biomedclip_prompts.yaml")["context"]["region"]
    rows, delta, timed = [], {k: [] for k in LOOKS}, []
    for dataset, pools in plan["data"].items():
        for pool in pools:
            items, raw = load_items(pool)
            r2, r4, rl, rs = read(RUN_2B, pool), read(RUN_4B[precision], pool), read(RUN_L2, pool), read(resident, pool)
            for it in items:
                x2, x4, s = r2[it.item_id], r4[it.item_id], rs.get(it.item_id, {"evidence": [], "timed": False})
                l1, l2, l4 = ev(x2, "L1"), ev(x2, "L2") or ev(rl[it.item_id], "2b_L2"), ev(x4, "L1")
                w, h = Image.open(raw / it.local_image_path).size
                region = regions.get((it.organ or "").strip(), "other")
                generic = it.polarity != "yes_is_abnormal" or (it.polarity_matched or "").lower() in GENERIC
                rows.append({"y": it.reference_asserts_abnormality, "group": it.case_group, "dataset": dataset, "pool": pool, "z2": num(l1), "z4": num(l4),
                             "zL2": num(l2), "abn2": x2["claim"], "abn4": x4["claim"], "modality": it.modality or "unstated", "region": region,
                             "polarity": it.polarity, "generic": generic,
                             "F": [it.polarity == "yes_is_abnormal", generic, region == "chest", region == "abdomen", np.log2(w * h)]})
                if s["timed"]:
                    e = {k: ev(s, op) for k, op in LOOKS.items()}
                    timed.append({"row": len(rows) - 1, "dataset": dataset, **{f"{k}_{c}": e[k][c] for k in LOOKS for c in ("latency_s", "wall_s")}})
                    for k, cached in (("2b", l1), ("4b", l4 if precision == "nf4" else None), ("L2", l2)):
                        if cached:
                            delta[k].append(abs(cached["score"] - e[k]["score"]))
    T = {k: np.array([r[k] for r in rows], dtype=float if k in ("F", "z2", "z4", "zL2") else None) for k in rows[0]}
    if not all(np.isfinite(T[k]).all() for k in ("z2", "z4", "zL2")):
        raise SystemExit("some questions lack a look; run the resident benchmark first")
    check = {k: {"n": len(v), "max_abs_delta_logodds": round(max(v), 6), "identical": int(np.sum(np.array(v) == 0))} for k, v in delta.items() if v}
    return T, {"rows": timed, "check": check}


def hardware(timed: list[dict]) -> dict:
    runs = {m: bench(m) for m in ("load_2b", "load_4b", "switch", "resident", "batch_2b", "batch_4b")}
    M = {m: v[1] for m, v in runs.items()}
    dist = lambda x: {"mean_s": round(float(np.mean(x)), 4), "median_s": round(float(np.median(x)), 4), "p95_s": round(float(np.percentile(x, 95)), 4)}  # noqa: E731
    both = {k: {"gpu": dist([t[f"{k}_latency_s"] for t in timed]), "wall": dist([t[f"{k}_wall_s"] for t in timed])} for k in LOOKS}
    slow = {k: round(both[k]["gpu"]["mean_s"] / M[f"load_{k}"]["warm_gpu"]["mean_s"] - 1, 4) for k in ("2b", "4b")}
    trips = {to: {"unload_s": round(float(np.mean([t["unload_s"] for t in M["switch"]["trips"] if t["to"] == to])), 2),
                  "load_s": round(float(np.mean([t["load_s"] for t in M["switch"]["trips"] if t["to"] == to])), 2),
                  "first_call_s": round(float(np.mean([t["first_call_s"] for t in M["switch"]["trips"] if t["to"] == to])), 2)} for to in ("4b", "2b")}
    to_4b = sum(trips["4b"].values()) - both["4b"]["wall"]["median_s"]        # what one 2B -> 4B switch adds
    best = {k: min((v["gpu_s_per_question"], int(b)) for b, v in M[f"batch_{k}"]["batch"].items() if "gpu_s_per_question" in v) for k in ("2b", "4b")}
    c2, c4, b2, b4 = both["2b"]["gpu"]["mean_s"], both["4b"]["gpu"]["mean_s"], best["2b"][0], best["4b"][0]
    f_max = lambda a, b, extra=0.0: round(1 - (a + extra) / b, 3)  # noqa: E731
    old = {m: json.loads((RUNS / r / "metrics.json").read_text(encoding="utf-8")) for m, r in CAPPED.items()}
    capped = {"gpu_mean_s": {k: old[f"load_{k}"]["warm_gpu"]["mean_s"] for k in ("2b", "4b")}, "gpu_p95_s": {k: old[f"load_{k}"]["warm_gpu"]["p95_s"] for k in ("2b", "4b")},
              "load_s": {k: old[f"load_{k}"]["load_s"] for k in ("2b", "4b")}, "break_even_escalation": f_max(old["load_2b"]["warm_gpu"]["mean_s"], old["load_4b"]["warm_gpu"]["mean_s"])}
    return {"runs": {**{m: v[0] for m, v in runs.items()}, "missing_looks": RUN_L2, "power_capped": CAPPED}, "without_mains_power": capped, "fresh_process": {m: M[f"load_{m}"] for m in ("2b", "4b")}, "resident": M["resident"],
            "streaming_both_resident": both, "slowdown_when_sharing_gpu": slow, "switch": trips, "switch_to_4b_adds_s": round(to_4b, 2),
            "batch": {k: M[f"batch_{k}"]["batch"] for k in ("2b", "4b")}, "best_batch_gpu_s_per_question": {k: {"batch": b, "s": s} for k, (s, b) in best.items()},
            "break_even_escalation": {"streaming, both models resident": f_max(c2, c4), "batched, both models resident": f_max(b2, b4),
                                      **{f"batched, one switch per {n} questions": f_max(b2, b4, to_4b / n) for n in (100, 1000, 10000)},
                                      **{f"streaming calls, one switch per {n} questions": f_max(c2, c4, to_4b / n) for n in (100, 1000)}}}


def pick_f_star(c: dict, plan: dict) -> float | None:
    ok = [f for f in plan["escalation_grid"] if f >= 0.1 and c["2b"] + f * c["4b"] <= (1 - plan["cost_saving_required"]) * c["4b"]]
    return max(ok) if ok else None


def cut(q: Policy, m: np.ndarray) -> Policy:
    return Policy(*(getattr(q, k)[:, m] for k in FIELDS))


def assess(T: dict, pol: dict, plan: dict, detail: list, scopes: dict[str, np.ndarray]) -> dict:
    """Per scope: point metrics for every policy, intervals for the primary risk, its differences and the `detail` policies."""
    out = {}
    with ThreadPoolExecutor(6) as pool:                       # numpy releases the GIL in the heavy steps
        for name, m in scopes.items():
            y, W = T["y"][m].astype(bool), bootstrap_weights(T["group"][m], plan["bootstrap"], plan["seed"])
            P = {k: cut(q, m) for k, q in pol.items()}
            risk = dict(zip(P, pool.map(lambda k: evaluate(P[k], y, W, plan["coverage"], only_risk=True)["selective_risk"], P)))
            point = {k: {a: float(v[0]) for a, v in evaluate(q, y, W[:1], plan["coverage"]).items()} for k, q in P.items()}
            full = dict(zip(detail, pool.map(lambda k: evaluate(P[k], y, W, plan["coverage"]), detail)))
            diff = {b: {f: with_ci(risk[("adaptive", f)] - risk[(b, None if b == "4b" else f)]) for f in plan["escalation_grid"]} for b in VERSUS}
            out[name] = {"n": int(m.sum()), "n_groups": len(set(T["group"][m])), "n_abnormal": int(y.sum()),
                         "comparison": {label(k): {a: with_ci(v) for a, v in d.items()} for k, d in full.items()},
                         "frontier": {label(k): {"risk": with_ci(risk[k]), **{a: round(point[k][a], 4) for a in (
                             "cost_s", "share_using_4b", "abnormal_missed", "missed_abnormalities_per_100", "unsupported_claims_per_100",
                             "coverage_at_20pct_error", "aurc")}} for k in P},
                         "adaptive_minus": diff,
                         "router_minus_4b": {f: with_ci(risk[("router", f)] - risk[("4b", None)]) for f in plan["escalation_grid"]},
                         "verify_all_minus_4b": with_ci(risk[("verify_all", None)] - risk[("4b", None)]), "2b_minus_4b": with_ci(risk[("2b", None)] - risk[("4b", None)]),
                         "_se": {b: float(np.std((risk[("adaptive", plan["_f"])] - risk[(b, None if b == "4b" else plan["_f"])])[1:], ddof=1)) for b in VERSUS} if plan["_f"] else {}}
    return out


def blind_controls(T: dict, plan: dict, scopes: dict[str, np.ndarray]) -> dict:
    """How well do the answers follow from the question and the file, with no model looking at the image? (Post hoc.)"""
    y, n, R = T["y"].astype(int), len(T["y"]), plan["repeats"]
    kind, F = T["F"][:, :4], T["F"]                          # wording and body region; F adds the image size
    sets = {"majority_class": np.zeros((n, 1)), "blind_question_type_and_region": kind, "blind_plus_image_size": F, "2b": T["z2"][:, None], "4b": T["z4"][:, None],
            "4b_plus_question_type_and_region": np.c_[T["z4"], kind], "4b_plus_all_features": np.c_[T["z4"], F]}
    P = {k: np.zeros((R, n)) for k in sets}
    for r in range(R):
        for d in plan["data"]:
            b = np.flatnonzero(T["dataset"] == d)
            for test in grouped_folds(T["group"][b], plan["folds"], plan["seed"] + r):
                train = np.setdiff1d(np.arange(len(b)), test)
                for k, X in sets.items():
                    P[k][r, b[test]] = _prob(X[b], y[b], train)[test]
    out, jitter = {}, np.random.default_rng(plan["seed"]).random((R, n)) * 1e-9
    for s, m in scopes.items():
        W, zero = bootstrap_weights(T["group"][m], plan["bootstrap"], plan["seed"]), np.zeros((R, int(m.sum())))
        E = {k: evaluate(Policy(p[:, m], np.abs(p[:, m] - 0.5) + jitter[:, m], p[:, m] >= 0.5, zero, zero > 0), y[m], W, plan["coverage"]) for k, p in P.items()}
        out[s] = {k: {"error_at_70pct": with_ci(e["selective_risk"]), "error_full": with_ci(e["error_rate_full"]), "auroc": with_ci(e["auroc"]),
                      "minus_blind_plus_image_size": with_ci(e["selective_risk"] - E["blind_plus_image_size"]["selective_risk"])} for k, e in E.items()}
    return out


def sensitivity_run(job: tuple) -> tuple[str, dict]:
    name, table, c, options, plan, args, scopes = job
    g = pick_f_star({k: float(np.mean([v[k] for v in c.values()])) for k in ("2b", "4b", "L2")}, plan)
    q = {**plan, "_f": g, "escalation_grid": sorted({0.1, 0.2, 0.3, 0.5, *([g] if g else [])})}
    r = assess(table, run_policies(table, c, q["escalation_grid"], **args, **options), q, [], scopes)
    for x in r.values():
        x.pop("_se")
    return name, {"mean_cost_s": c[next(iter(c))], "f_star": g, "gate": gate(r, g, q), "pooled_adaptive_minus": r["pooled"]["adaptive_minus"],
                  "router_minus_4b": {s: x["router_minus_4b"] for s, x in r.items()},
                  "pooled_risk": {k: v["risk"] for k, v in r["pooled"]["frontier"].items() if k in ("2b", "4b", "verify_all") or k.startswith(("adaptive", "router"))}}


def by_coverage(T: dict, pol: dict, plan: dict, f: float) -> dict:
    """Does the conclusion depend on answering 70%? (Descriptive; the plan fixed 70% for the gate.)"""
    y, W = T["y"].astype(bool), bootstrap_weights(T["group"], plan["bootstrap"], plan["seed"])
    keys = {"adaptive": ("adaptive", f), "4b": ("4b", None), "random_escalation": ("random_escalation", f), "random_routing": ("random_routing", f), "router": ("router", f)}
    with ThreadPoolExecutor(8) as pool:
        R = dict(zip([(k, c) for k in keys for c in COVERAGES], pool.map(lambda a: evaluate(pol[keys[a[0]]], y, W, a[1], only_risk=True)["selective_risk"], [(k, c) for k in keys for c in COVERAGES])))
    return {c: {"risk": {k: with_ci(R[(k, c)]) for k in keys}, "adaptive_minus": {k: with_ci(R[("adaptive", c)] - R[(k, c)]) for k in keys if k != "adaptive"}} for c in COVERAGES}


def label(k: tuple) -> str:
    return k[0] if k[1] is None else f"{k[0]}@{k[1]:g}"


def gate(res: dict, f: float | None, plan: dict) -> dict:
    pooled, sets = res["pooled"], [s for s in res if s != "pooled"]
    F, c4, r4 = pooled["frontier"], pooled["frontier"]["4b"]["cost_s"], pooled["frontier"]["4b"]["risk"][0]
    if f is None:
        return {"f_star": None, "verdict": "STOP/PIVOT", "S1": True}
    d = pooled["adaptive_minus"]
    cheaper = [g for g in plan["escalation_grid"] if F[f"adaptive@{g:g}"]["cost_s"] < c4]
    g = {"f_star": f, "fractions_cheaper_than_4b": cheaper, "S1": False,
         "S2": all(F[f"adaptive@{x:g}"]["risk"][0] > r4 for x in cheaper) and d["random_routing"][f][0] >= 0,
         "S3": d["random_escalation"][f][2] >= 0, "G1": True, "G2": all(res[s]["adaptive_minus"]["4b"][f][0] <= 0 for s in res),
         "G3": d["random_escalation"][f][2] < 0 and all(res[s]["adaptive_minus"]["random_escalation"][f][0] < 0 for s in sets),
         "G4": all(d[b][f][0] <= 0 for b in ("random_routing", "router", "recheck"))}
    g["verdict"] = "STOP/PIVOT" if g["S2"] or g["S3"] else "GO" if all(g[k] for k in ("G1", "G2", "G3", "G4")) else "RETHINK"
    return g


def errors(T: dict, pol: dict, f: float) -> dict:
    """What escalation fixes and breaks, whether 2B confidence finds it, and who fails where (all questions answered)."""
    y = T["y"].astype(bool)
    wrong = {k: pol[key].abn != y for k, key in (("2b", ("2b", None)), ("4b", ("4b", None)), ("verify_all", ("verify_all", None)), ("adaptive", ("adaptive", f)))}
    fix, brk, E = wrong["2b"] & ~wrong["verify_all"], ~wrong["2b"] & wrong["verify_all"], pol[("adaptive", f)].used_4b
    out, share = {}, lambda x: round(float(np.mean(x)), 4)  # noqa: E731
    for s, m in {"pooled": np.ones(len(y), bool), **{d: T["dataset"] == d for d in np.unique(T["dataset"])}}.items():
        F, B, e = fix[:, m], brk[:, m], E[:, m]
        out[s] = {"n": int(m.sum()), "fixed_by_escalating_everything": share(F), "broken_by_escalating_everything": share(B), "both_models_wrong": share(wrong["2b"][:, m] & wrong["4b"][:, m]),
                  "escalated_share": share(e), "share_of_fixable_errors_escalated": round(float((F & e).sum() / F.sum()), 4),
                  "fixed_per_escalation": round(float((F & e).sum() / e.sum()), 4), "broken_per_escalation": round(float((B & e).sum() / e.sum()), 4),
                  "auroc_of_2b_uncertainty_for_fixable_errors": round(float(np.mean([auroc(-c[m], a) for c, a in zip(pol[("2b", None)].conf, F)])), 4)}
    sub = {}
    for key in ("dataset", "modality", "polarity", "generic", "region"):
        for v in np.unique(T[key]):
            m = T[key] == v
            fpr, fnr = ({k: share(w[:, m & side]) if (m & side).any() else None for k, w in wrong.items()} for side in (~y, y))
            sub[f"{key}={v}"] = {"n": int(m.sum()), "n_abnormal": int((m & y).sum()), "error": {k: share(w[:, m]) for k, w in wrong.items()}, "false_positive_rate": fpr, "false_negative_rate": fnr}
    claim, agree, sup = T["abn2"].astype(bool), T["abn4"].astype(bool), y
    out["verifier_only"] = {"2b_claims": int(claim.sum()), "unsupported": int((claim & ~sup).sum()), "4b_agrees": int((claim & agree).sum()),
                            "unsupported_when_4b_agrees": int((claim & agree & ~sup).sum()), "supported_claims_4b_rejects": int((claim & ~agree & sup).sum()),
                            "abnormal_questions_the_2b_never_claimed": int((~claim & sup).sum()), "of_those_4b_claims": int((~claim & agree & sup).sum())}
    return {"summary": out, "subgroups": sub}


def sample_sizes(planning: dict, groups: np.ndarray) -> dict:
    """Questions needed to exclude a margin when the true difference is 0, for 1, 2 or 5 questions per patient.

    The design effect 1 + (m - 1) * icc uses the within-group correlation implied by the development
    data, where a group is a case or near-duplicate image group (patients are unknown there)."""
    size = np.unique(groups, return_counts=True)[1]
    m = float((size**2).sum() / size.sum())                                 # group size seen by a random question
    out = {"mean_group_size_per_question": round(m, 2)}
    for b in ("4b", "random_escalation"):
        clustered, independent = planning["se_clustered"][b], planning["se_if_questions_were_independent"][b]
        icc = max(0.0, ((clustered / independent) ** 2 - 1) / (m - 1))
        out[f"adaptive_minus_{b}"] = {"design_effect_in_development_data": round((clustered / independent) ** 2, 3), "implied_icc": round(icc, 3), "questions_needed": {
            f"margin {d:.2f}, power {w:.0%}": {f"{k} per patient": int(np.ceil(required_n(independent, len(groups), margin=d, power=w) * (1 + (k - 1) * icc))) for k in (1, 2, 5)}
            for d in (0.02, 0.03, 0.05) for w in (0.8, 0.9)}}
    return out


def tables(res: dict) -> str:
    cell = lambda v, k=100: f"{k * v[0]:.1f} [{k * v[1]:.1f}, {k * v[2]:.1f}]"  # noqa: E731
    L = []
    for s, r in res["results"].items():
        L += [f"## {s}: {r['n']} questions ({r['n_abnormal']} reference-abnormal), {r['n_groups']} groups", "",
              "| Policy | GPU s/question | Error rate at 70% coverage, % | AURC | AUROC | Brier | Log-loss | ECE | Missed abnormalities, % of abnormal | Abstained, % of abnormal | Unsupported, % of positive claims |", "|" + "---|" * 11]
        for k, m in r["comparison"].items():
            L.append(f"| {k} | {m['cost_s'][0]:.3f} | {cell(m['selective_risk'])} | {m['aurc'][0]:.3f} | {m['auroc'][0]:.3f} | {m['brier'][0]:.3f} | {m['log_loss'][0]:.3f} | "
                     f"{m['ece'][0]:.3f} | {cell(m['abnormal_missed'])} | {cell(m['abnormal_abstained'])} | {cell(m['unsupported_share_of_positive_claims'])} |")
        L += ["", "| Escalated share | GPU s/question | Adaptive: error at 70%, % | minus direct 4B | minus random escalation | minus random routing | minus router | minus 2B recheck |", "|" + "---|" * 8]
        for f in res["plan"]["escalation_grid"]:
            a, d = r["frontier"][f"adaptive@{f:g}"], r["adaptive_minus"]
            L.append(f"| {f:g} | {a['cost_s']:.3f} | {cell(a['risk'])} | " + " | ".join(cell(d[b][f]) for b in VERSUS) + " |")
        L += ["", "| No-image controls (post hoc) | Error rate at 70% coverage, % | Error rate, all questions, % | AUROC | minus blind predictor, points |", "|" + "---|" * 5]
        for k, m in res["blind_controls"][s].items():
            L.append(f"| {k} | {cell(m['error_at_70pct'])} | {cell(m['error_full'])} | {m['auroc'][0]:.3f} | {cell(m['minus_blind_plus_image_size'])} |")
        L.append("")
    return "\n".join(L)


def main() -> int:
    plan = load_yaml(REPO_ROOT / "configs/sprint4/analysis_plan.yaml")
    resident = bench("resident")[0]
    T, timing = questions(plan, plan["primary_4b_precision"], resident)
    hw = hardware(timing["rows"])
    mean = {k: hw["streaming_both_resident"][k]["gpu"]["mean_s"] for k in LOOKS}
    cost = {d: {k: float(np.mean([t[f"{k}_latency_s"] for t in timing["rows"] if t["dataset"] == d])) for k in LOOKS} for d in plan["data"]}
    fits = hw["resident"]["fits_together"] and max(hw["slowdown_when_sharing_gpu"].values()) <= 0.10
    if not fits:                                              # the plan's fallback: batched, one switch per 1000 questions
        cost = {d: {"2b": hw["best_batch_gpu_s_per_question"]["2b"]["s"] + hw["switch_to_4b_adds_s"] / 1000, "4b": hw["best_batch_gpu_s_per_question"]["4b"]["s"], "L2": mean["L2"]} for d in cost}
        mean = cost[next(iter(cost))]
    f = pick_f_star(mean, plan)
    plan["_f"] = f
    args = dict(folds=plan["folds"], repeats=plan["repeats"], random_draws=plan["random_draws"], seed=plan["seed"])
    scopes = {"pooled": np.ones(len(T["y"]), bool), **{d: T["dataset"] == d for d in plan["data"]}}
    workers = ProcessPoolExecutor(2)
    T8 = questions(plan, "int8", resident)[0]

    def sprint3_costs(folder: str) -> dict:                    # measured on 2026-12-17, each model in its own run
        s = json.loads((REPO_ROOT / "results/sprint3" / folder / "analysis.json").read_text(encoding="utf-8"))["costs"]
        return {"2b": s["qwen2b"]["L1"]["warm_latency_mean_s"], "4b": s["qwen4b"]["L1"]["warm_latency_mean_s"], "L2": s["qwen2b"]["L2"]["warm_latency_mean_s"]}

    c3, c8 = sprint3_costs("exploration_nf4"), sprint3_costs("exploration")
    b = hw["best_batch_gpu_s_per_question"]
    cb = {"2b": b["2b"]["s"] + hw["switch_to_4b_adds_s"] / 1000, "4b": b["4b"]["s"], "L2": mean["L2"]}
    jobs = [("Sprint 3 latencies", T, {d: c3 for d in cost}, {}), ("calibration fitted on both datasets together", T, cost, {"pooled_fit": True}),
            ("every calibrator also sees the question features (post hoc)", T, cost, {"question_features": True}),
            ("VQA-RAD only (post hoc: the dataset whose answers cannot be guessed blind)", {k: v[scopes["vqa_rad"]] for k, v in T.items()}, cost, {}),
            ("4B in int8 (Sprint 3 latencies)", T8, {d: c8 for d in cost}, {}), ("batched inference, one switch per 1000 questions", T, {d: cb for d in cost}, {})]
    pending = workers.map(sensitivity_run, [(*j, plan, args, {"pooled": np.ones(len(j[1]["y"]), bool)} if j[0].startswith("VQA") else scopes) for j in jobs])
    pol = run_policies(T, cost, plan["escalation_grid"], **args)
    at = f or 0.1
    detail = [(k, None) for k in ("2b_native", "4b_native", "2b", "4b", "verify_all")] + [(k, at) for k in ("adaptive", "random_escalation", "random_routing", "router", "recheck")]
    results = assess(T, pol, plan, detail, scopes)
    print("primary analysis done", flush=True)

    iid = {**T, "group": np.arange(len(T["y"])).astype(str)}
    planning = {"se_clustered": results["pooled"].pop("_se"), "se_if_questions_were_independent": assess(iid, {k: pol[k] for k in pol if k[1] in (None, at) or k[0] == "adaptive" and k[1] == at}, {**plan, "escalation_grid": [at]}, [], {"pooled": scopes["pooled"]})["pooled"]["_se"],
                "n_questions": len(T["y"]), "n_groups": len(set(T["group"]))}
    planning["sample_size"] = sample_sizes(planning, T["group"])
    for r in results.values():
        r.pop("_se", None)
    # latency a user would see when questions arrive one at a time and both models are loaded
    t = timing["rows"]
    esc = pol[("adaptive", at)].used_4b[:, [x["row"] for x in t]]
    seen = {"direct_4b": np.array([[x["4b_wall_s"] for x in t]]), "direct_2b": np.array([[x["2b_wall_s"] for x in t]]),
            "adaptive": np.array([x["2b_wall_s"] for x in t]) + esc * np.array([x["4b_wall_s"] for x in t])}
    stream = {k: {"mean_s": round(float(v.mean()), 4), "median_s": round(float(np.median(v)), 4), "p95_s": round(float(np.percentile(v, 95)), 4)} for k, v in seen.items()}
    res = {"plan": {k: v for k, v in plan.items() if k in ("version", "coverage", "escalation_grid", "folds", "repeats", "random_draws", "bootstrap", "seed", "calibration")},
           "inputs": {"2b": RUN_2B, "4b": RUN_4B, "benchmark": hw.pop("runs")}, "cached_vs_rerun": timing["check"], "hardware": hw,
           "cost_basis": {"mode": "streaming, both models resident" if fits else "batched, one switch per 1000 questions", "mean_s": mean, "per_dataset_s": cost},
           "f_star": f, "results": results, "gate": gate(results, f, plan), "blind_controls": blind_controls(T, plan, scopes), "by_coverage": by_coverage(T, pol, plan, at), "sensitivity": dict(pending), "errors": errors(T, pol, at), "streaming_latency_at_f_star": stream, "planning": planning}
    out = REPO_ROOT / "results" / "sprint4"
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    (out / "tables.md").write_text(tables(res), encoding="utf-8")
    print("cached vs re-run:", timing["check"])
    print("mean cost:", mean, "| f*:", f, "| gate:", res["gate"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
