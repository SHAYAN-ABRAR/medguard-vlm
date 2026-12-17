"""Evidence-diversity analysis between verification operations (Sprint 2, task 6; exploratory).

Scores: higher = more support for the claim (the operation's evidence_type convention).
At a coverage c, each operation keeps its top-c claims and rejects the rest; agreement
statistics compare those keep/reject decisions on claims where both operations ran.
Low correlation alone is not evidence of usefulness: ``incremental_utility`` asks
whether an operation improves cross-fitted prediction after conditioning on others.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.adaptive_inference.acquisition import grouped_folds

from .bootstrap import group_index, percentile_ci, resample_groups
from .selective import auroc, selective_risk


def _rejects(score: np.ndarray, coverage: float) -> np.ndarray:
    order = np.argsort(-score, kind="stable")
    keep = np.zeros(len(score), dtype=bool)
    keep[order[: int(round(coverage * len(score)))]] = True
    return ~keep


def pairwise(X: dict[str, np.ndarray], errors: np.ndarray, coverage: float = 0.7) -> list[dict]:
    rows = []
    for a, b in combinations(X, 2):
        ok = np.isfinite(X[a]) & np.isfinite(X[b])
        if ok.sum() < 3:
            continue  # too few claims where both operations produced evidence
        sa, sb, e = X[a][ok], X[b][ok], errors[ok].astype(bool)
        ra, rb = _rejects(sa, coverage), _rejects(sb, coverage)
        rate = lambda m: float(e[m].mean()) if m.any() else float("nan")  # noqa: E731
        rows.append({
            "a": a, "b": b, "n": int(ok.sum()), "pearson": float(pearsonr(sa, sb)[0]),
            "spearman": float(spearmanr(sa, sb)[0]), "disagreement": float(np.mean(ra != rb)),
            "errors_rejected_by_both": float(np.mean(ra[e] & rb[e])) if e.any() else float("nan"),
            "errors_rejected_only_by_a": float(np.mean(ra[e] & ~rb[e])) if e.any() else float("nan"),
            "errors_rejected_only_by_b": float(np.mean(~ra[e] & rb[e])) if e.any() else float("nan"),
            "error_rate_kept_by_both": rate(~ra & ~rb), "error_rate_rejected_by_both": rate(ra & rb),
            "error_rate_only_a_rejects": rate(ra & ~rb), "error_rate_only_b_rejects": rate(~ra & rb),
        })
    return rows


def crossfit(X: dict[str, np.ndarray], y: np.ndarray, groups: np.ndarray, cols: list[str], k: int = 5,
             seed: int = 0, scale: bool = False) -> np.ndarray:
    """Grouped k-fold cross-fitted P(error) from a logistic model on ``cols``.

    scale=True standardizes features inside each training fold, so the default L2 penalty
    does not shrink small-scale features (e.g. encoder margins) more than log-odds.
    Sprint 2 ran without it; the default keeps those results reproducible.
    """
    Z = np.column_stack([X[c] for c in cols])
    p = np.full(len(y), np.nan)
    for test in grouped_folds(groups, k, seed):
        train = np.setdiff1d(np.arange(len(y)), test)
        model = make_pipeline(StandardScaler(), LogisticRegression()) if scale else LogisticRegression()
        p[test] = model.fit(Z[train], y[train]).predict_proba(Z[test])[:, 1]
    return p


def _log_loss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def incremental_utility(X: dict[str, np.ndarray], y: np.ndarray, groups: np.ndarray, base: list[str], new: str,
                        coverage: float = 0.7, n_rep: int = 1000, seed: int = 0, scale: bool = False) -> dict:
    """Does ``new`` improve cross-fitted prediction of errors after conditioning on ``base``?

    Rows where any needed score is missing are dropped. Intervals: cluster bootstrap over
    groups of the cross-fitted predictions (folds are not refitted, so they are optimistic).
    """
    ok = np.all([np.isfinite(X[c]) for c in base + [new]], axis=0)
    Xo, yo, go = {c: X[c][ok] for c in base + [new]}, y[ok].astype(float), groups[ok]
    p0, p1 = crossfit(Xo, yo, go, base, seed=seed, scale=scale), crossfit(Xo, yo, go, base + [new], seed=seed, scale=scale)

    def stats(idx: np.ndarray) -> np.ndarray:
        return np.array([_log_loss(p0[idx], yo[idx]) - _log_loss(p1[idx], yo[idx]),
                         selective_risk(-p0[idx], yo[idx], coverage) - selective_risk(-p1[idx], yo[idx], coverage)])

    point = stats(np.arange(len(yo)))
    index, rng = group_index(go), np.random.default_rng(seed)
    reps = np.array([stats(resample_groups(index, rng)) for _ in range(n_rep)])
    ci = [percentile_ci(reps[:, j]) for j in range(2)]
    return {"base": base, "new": new, "n": int(ok.sum()),
            "auroc_base": auroc(-p0, 1 - yo), "auroc_with_new": auroc(-p1, 1 - yo),
            "logloss_reduction": float(point[0]), "logloss_reduction_ci95": list(ci[0]),
            "risk_reduction_at_coverage": float(point[1]), "risk_reduction_ci95": list(ci[1]), "coverage": coverage}
