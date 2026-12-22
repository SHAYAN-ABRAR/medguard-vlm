"""Question-level comparison of direct models, cascades and routers (Sprint 4; exploratory).

Every policy answers the SAME incoming yes/no questions and is scored against the same
reference. Calibrators, routers and thresholds are fitted in the training folds only.
An abstention is never counted as a "normal" answer.

Table ``T`` (arrays over questions): y (reference asserts the abnormality), group, dataset,
z2, z4, zL2 (abnormality log-odds of the 2B, the 4B and the 2B's 1024 px look), abn2, abn4
(generated answer asserts the abnormality) and F (router features known before inference).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.adaptive_inference.acquisition import grouped_folds

from .bootstrap import percentile_ci


@dataclass
class Policy:
    """Arrays of shape (draws, questions); a draw is one fold assignment (and random choice)."""
    p: np.ndarray            # P(abnormal)
    conf: np.ndarray         # ranks answers for selective prediction; ties broken at random
    abn: np.ndarray          # the answer asserts the abnormality
    cost: np.ndarray         # seconds spent on this question
    used_4b: np.ndarray


def _prob(F: np.ndarray, y: np.ndarray, train: np.ndarray) -> np.ndarray:
    return make_pipeline(StandardScaler(), LogisticRegression()).fit(F[train], y[train]).predict_proba(F)[:, 1]


def matched_shares(f: float, c: dict[str, float]) -> tuple[float, float]:
    """Shares for one-model routing and for the L2 recheck that cost as much as escalating a share f."""
    route = 1.0 if c["4b"] <= c["2b"] else min(1.0, f * c["4b"] / (c["4b"] - c["2b"]))
    return route, min(1.0, f * c["4b"] / c["L2"])


def run_policies(T: dict, cost: dict[str, dict[str, float]], grid: list[float], folds: int, repeats: int, random_draws: int,
                 seed: int, pooled_fit: bool = False, question_features: bool = False) -> dict[tuple[str, float | None], Policy]:
    """cost[dataset] = {"2b", "4b", "L2"}: mean seconds per call. Keys: (strategy, fraction or None).

    question_features: every calibrator also sees the router's inputs, so a router cannot look good
    merely because it is the only policy that knows what kind of question it is answering."""
    n, y = len(T["y"]), T["y"].astype(int)
    c = {k: np.array([cost[d][k] for d in T["dataset"]]) for k in ("2b", "4b", "L2")}
    blocks = [np.arange(n)] if pooled_fit else [np.flatnonzero(T["dataset"] == d) for d in np.unique(T["dataset"])]
    rows: dict[tuple[str, float | None], list[tuple]] = {}
    for r in range(repeats):
        rng = np.random.default_rng([seed, r])
        jitter = rng.random(n) * 1e-9
        out = {k: np.zeros(n) for k in ("2b", "4b", "both", "L2")}
        esc, rec, route = ({f: np.zeros(n, bool) for f in grid} for _ in range(3))
        rand_esc, rand_route = ({f: np.zeros((random_draws, n), bool) for f in grid} for _ in range(2))
        for block in blocks:
            sub = {k: T[k][block] for k in ("z2", "z4", "zL2", "F")}
            yb, cb = y[block], {k: float(np.mean(v[block])) for k, v in c.items()}
            for test in grouped_folds(T["group"][block], folds, seed + r):
                train = np.setdiff1d(np.arange(len(block)), test)
                extra = sub["F"] if question_features else sub["F"][:, :0]
                P = {k: _prob(np.column_stack([*(sub[s] for s in scores), extra]), yb, train)
                     for k, scores in (("2b", ["z2"]), ("4b", ["z4"]), ("both", ["z2", "z4"]), ("L2", ["z2", "zL2"]))}
                for k, v in P.items():
                    out[k][block[test]] = v[test]
                unsure = -np.abs(P["2b"] - 0.5) + jitter[block]            # higher = escalate first
                right = {k: ((P[k] >= 0.5) == yb).astype(int) for k in ("2b", "4b")}
                gain = sum(s * (_prob(sub["F"], right[k], train) if 0 < right[k][train].sum() < len(train) else right[k].mean())
                           for k, s in (("4b", 1), ("2b", -1))) + jitter[block]
                pick = lambda score, share: (np.zeros(len(test), bool) if share <= 0 else np.ones(len(test), bool) if share >= 1  # noqa: E731
                                             else score[test] >= np.quantile(score[train], 1 - share))
                for f in grid:
                    share_route, share_rec = matched_shares(f, cb)
                    e = pick(unsure, f)
                    esc[f][block[test]], rec[f][block[test]], route[f][block[test]] = e, pick(unsure, share_rec), pick(gain, share_route)
                    n_route = int(round(matched_shares(e.mean(), cb)[0] * len(test)))
                    for d in range(random_draws):
                        perm = rng.permutation(block[test])
                        rand_esc[f][d, perm[: e.sum()]] = rand_route[f][d, perm[:n_route]] = True

        def add(key: tuple, p: np.ndarray, spent: np.ndarray, used: np.ndarray) -> None:
            rows.setdefault(key, []).append((p, np.abs(p - 0.5) + jitter, p >= 0.5, spent, used))

        none, every = np.zeros(n, bool), np.ones(n, bool)
        for k, z, a, used in (("2b", T["z2"], T["abn2"], none), ("4b", T["z4"], T["abn4"], every)):
            rows.setdefault((f"{k}_native", None), []).append((0.5 * (1 + np.tanh(z / 2)), np.abs(z) + jitter, a.astype(bool), c[k], used))
            add((k, None), out[k], c[k], used)
        add(("verify_all", None), out["both"], c["2b"] + c["4b"], every)
        for f in grid:
            add(("adaptive", f), np.where(esc[f], out["both"], out["2b"]), c["2b"] + esc[f] * c["4b"], esc[f])
            add(("recheck", f), np.where(rec[f], out["L2"], out["2b"]), c["2b"] + rec[f] * c["L2"], none)
            add(("router", f), np.where(route[f], out["4b"], out["2b"]), np.where(route[f], c["4b"], c["2b"]), route[f])
            for d in range(random_draws):
                e, s = rand_esc[f][d], rand_route[f][d]
                add(("random_escalation", f), np.where(e, out["both"], out["2b"]), c["2b"] + e * c["4b"], e)
                add(("random_routing", f), np.where(s, out["4b"], out["2b"]), np.where(s, c["4b"], c["2b"]), s)
    return {k: Policy(*(np.stack(x) for x in zip(*v))) for k, v in rows.items()}


def bootstrap_weights(groups: np.ndarray, n_rep: int, seed: int) -> np.ndarray:
    """(1 + n_rep, questions): row 0 is the sample itself, the rest are cluster-bootstrap multiplicities."""
    _, gid = np.unique(groups, return_inverse=True)
    k, rng = gid.max() + 1, np.random.default_rng(seed)
    counts = np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(n_rep)])
    return np.vstack([np.ones(len(gid)), counts[:, gid]])


BLOCK = 128                  # weight rows handled at once, so the arrays stay in cache
TOLERATED_ERROR = 0.20       # for "how many questions can be answered with at most this error rate"


def evaluate(pol: Policy, y: np.ndarray, W: np.ndarray, coverage: float, only_risk: bool = False) -> dict[str, np.ndarray]:
    """Every metric for every weight row (row 0 = point estimate), averaged over the policy's draws."""
    if len(W) > BLOCK:
        parts = [evaluate(pol, y, W[i:i + BLOCK], coverage, only_risk) for i in range(0, len(W), BLOCK)]
        return {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}
    y, total = y.astype(bool), W.sum(1)
    Wt = np.ascontiguousarray(W.T)                                          # (questions, replicates): gathers and sums run along memory
    n_abn, n_norm = y @ Wt, ~y @ Wt
    acc: dict[str, np.ndarray] = {}

    def add(k: str, v: np.ndarray) -> None:
        acc[k] = acc.get(k, 0) + v / len(pol.p)

    for p, conf, abn, spent, used in zip(pol.p, pol.conf, pol.abn, pol.cost, pol.used_4b):
        order = np.argsort(-conf)
        Wo = Wt[order]
        cum = np.cumsum(Wo, 0)
        keep = np.clip(coverage * total - (cum - Wo), 0, Wo)                # the boundary question counts fractionally
        fp, fn, tp = (v[order].astype(float) for v in (abn & ~y, ~abn & y, abn & y))
        FP, FN, answered = fp @ keep, fn @ keep, keep.sum(0)
        add("selective_risk", (FP + FN) / answered)
        if only_risk:
            continue
        TP, err_cum = tp @ keep, np.cumsum(Wo * (fp + fn)[:, None], 0)
        add("aurc", (np.where(cum > 0, err_cum / np.maximum(cum, 1e-12), 0) * Wo).sum(0) / total)
        ok = (err_cum <= TOLERATED_ERROR * cum) & (Wo > 0)
        add("coverage_at_20pct_error", np.where(ok, cum, 0).max(0) / total)
        add("answered_sensitivity", TP / np.maximum(TP + FN, 1e-12))
        add("answered_specificity", 1 - FP / np.maximum(answered - TP - FN, 1e-12))
        add("abnormal_missed", FN / n_abn)                                  # answered "normal"
        add("abnormal_abstained", 1 - (TP + FN) / n_abn)
        add("abnormal_detected", TP / n_abn)
        add("unsupported_share_of_positive_claims", FP / np.maximum(FP + TP, 1e-12))
        add("unsupported_claims_per_100", 100 * FP / total)
        add("missed_abnormalities_per_100", 100 * FN / total)
        add("error_rate_full", (abn != y).astype(float) @ Wt / total)
        add("fpr_full", (abn & ~y).astype(float) @ Wt / n_norm)
        add("fnr_full", (~abn & y).astype(float) @ Wt / n_abn)
        add("brier", (p - y) ** 2 @ Wt / total)
        q = np.clip(p, 1e-6, 1 - 1e-6)
        add("log_loss", -np.where(y, np.log(q), np.log(1 - q)) @ Wt / total)
        bins = np.minimum((p * 10).astype(int), 9)
        add("ece", sum(np.abs((y - p)[bins == b] @ Wt[bins == b]) for b in range(10)) / total)
        up = np.argsort(p)                                                  # AUROC, ties count one half
        starts = np.flatnonzero(np.r_[True, np.diff(p[up]) > 0])
        neg, pos = (np.add.reduceat(Wt[up] * side[up][:, None], starts, 0) for side in (~y, y))
        add("auroc", (pos * (np.cumsum(neg, 0) - neg / 2)).sum(0) / np.maximum(n_abn * n_norm, 1e-12))
        add("cost_s", spent @ Wt / total)
        add("share_using_4b", used.astype(float) @ Wt / total)
    return acc


def with_ci(v: np.ndarray) -> list[float]:
    """[point, low, high] from a weight-row vector."""
    return [round(float(x), 4) for x in (v[0], *percentile_ci(v[1:]))]
