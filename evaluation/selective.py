"""Selective-prediction and calibration metrics.

Conventions
* ``scores``: estimated probability that a claim is supported (higher = keep first).
* ``errors``: 1 if the claim is unsupported by the reference (an error), else 0.
* Coverage c keeps exactly c*n claims: claims are taken in descending score
  order; the tie group (or single claim) that straddles the boundary is
  included fractionally, which equals the expected risk under uniformly random
  tie-breaking. Selective risk = expected number of errors kept / (c*n).

References (definitions only): Geifman Y, El-Yaniv R. Selective classification
for deep neural networks. NeurIPS 2017. Guo C, Pleiss G, Sun Y, Weinberger KQ.
On calibration of modern neural networks. ICML 2017.
"""

from __future__ import annotations

import numpy as np


def _tie_groups(scores: np.ndarray, errors: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(-scores, kind="mergesort")
    s = scores[order]
    e = errors[order].astype(float)
    new_group = np.r_[True, s[1:] != s[:-1]] if s.size else np.zeros(0, dtype=bool)
    gid = np.cumsum(new_group) - 1
    size = np.bincount(gid).astype(float)
    err = np.bincount(gid, weights=e)
    end = np.cumsum(size)
    start = end - size
    err_before = np.cumsum(err) - err
    return size, err, start, err_before


def risk_at_counts(scores: np.ndarray, errors: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Expected selective risk when keeping m (real, 0 < m <= n) claims."""
    scores = np.asarray(scores, dtype=float)
    errors = np.asarray(errors, dtype=float)
    m = np.atleast_1d(np.asarray(m, dtype=float))
    n = scores.size
    if n == 0:
        return np.full(m.shape, np.nan)
    if np.any(m <= 0) or np.any(m > n + 1e-9):
        raise ValueError("kept count must be in (0, n]")
    size, err, start, err_before = _tie_groups(scores, errors)
    end = start + size
    j = np.searchsorted(end, m - 1e-12, side="left")
    j = np.minimum(j, size.size - 1)
    kept_err = err_before[j] + err[j] * (m - start[j]) / size[j]
    return kept_err / m


def selective_risk(scores: np.ndarray, errors: np.ndarray, coverage: float) -> float:
    n = len(scores)
    if n == 0:
        return float("nan")
    if not 0 < coverage <= 1:
        raise ValueError("coverage must be in (0, 1]")
    return float(risk_at_counts(scores, errors, np.array([coverage * n]))[0])


def risk_coverage_curve(scores: np.ndarray, errors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(scores)
    k = np.arange(1, n + 1, dtype=float)
    return k / n, risk_at_counts(scores, errors, k)


def aurc(scores: np.ndarray, errors: np.ndarray) -> float:
    """Area under the risk-coverage curve: mean selective risk over coverages k/n, k=1..n."""
    if len(scores) == 0:
        return float("nan")
    return float(np.mean(risk_coverage_curve(scores, errors)[1]))


def _average_ranks(v: np.ndarray) -> np.ndarray:
    order = np.argsort(v, kind="mergesort")
    sv = v[order]
    ranks = np.empty(v.size, dtype=float)
    new_group = np.r_[True, sv[1:] != sv[:-1]]
    gid = np.cumsum(new_group) - 1
    first = np.flatnonzero(new_group)
    last = np.r_[first[1:], sv.size] - 1
    avg = (first + last) / 2.0 + 1.0
    ranks[order] = avg[gid]
    return ranks


def auroc(scores: np.ndarray, positives: np.ndarray) -> float:
    """P(score of a positive > score of a negative) + 0.5 P(tie); positives = supported claims."""
    scores = np.asarray(scores, dtype=float)
    pos = np.asarray(positives).astype(bool)
    n_pos = int(pos.sum())
    n_neg = int(pos.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = _average_ranks(scores)
    return float((r[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def ece(probs: np.ndarray, outcomes: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error with equal-width bins on [0, 1]."""
    p = np.asarray(probs, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    if p.size == 0:
        return float("nan")
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            total += mask.sum() / p.size * abs(y[mask].mean() - p[mask].mean())
    return float(total)


def brier(probs: np.ndarray, outcomes: np.ndarray) -> float:
    p = np.asarray(probs, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    return float(np.mean((p - y) ** 2)) if p.size else float("nan")


def reliability_table(probs: np.ndarray, outcomes: np.ndarray, n_bins: int = 10) -> list[dict[str, float]]:
    p = np.asarray(probs, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    rows = []
    for b in range(n_bins):
        mask = idx == b
        rows.append({"bin_low": b / n_bins, "bin_high": (b + 1) / n_bins, "n": int(mask.sum()),
                     "mean_predicted": float(p[mask].mean()) if mask.any() else float("nan"),
                     "observed_supported": float(y[mask].mean()) if mask.any() else float("nan")})
    return rows


def all_metrics(scores: np.ndarray, errors: np.ndarray, coverages: list[float]) -> dict[str, float]:
    scores = np.asarray(scores, dtype=float)
    errors = np.asarray(errors, dtype=float)
    supported = 1.0 - errors
    out = {f"risk@{c:g}": selective_risk(scores, errors, c) for c in coverages}
    out["aurc"] = aurc(scores, errors)
    out["auroc"] = auroc(scores, supported)
    out["ece"] = ece(scores, supported)
    out["brier"] = brier(scores, supported)
    return out
