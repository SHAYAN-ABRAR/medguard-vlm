"""Scoring yes/no answers on matched pairs of films (Sprint 5, tasks 4 and 5).

Every policy is reduced to Z, shape (pairs, 2): its log-odds of "yes" for the film WITH the
finding (column 0) and for the film WITHOUT it (column 1). The answer is "yes" when z > 0 and
the confidence is |z|, which ranks answers exactly as max(p, 1 - p) does. A pair is ranked by
the smaller of its two confidences. Ranking uses Z only, never the reference.

* both correct: the answer is right on both films, so it changed when the finding did.
* same answer: one answer for both films, right on one of them whatever the reason.
* gain (the endpoint in the Sprint 5 brief): both-correct rate among the kept pairs minus the rate among
  all pairs. The second term is the exact expectation of keeping the same number at random.
  It also rises when confidence merely tracks correctness.
* follow share: of the right answers, those whose partner film was answered correctly too, so they changed
  with the label (OFR in arXiv:2606.17710). Answers that change at random raise it as well.
* same-label flips: of the right answers, those that another film with the same finding and label would have
  changed (1 - UAR there).
* net follow share: follow share minus same-label flips (SSP there). For one finding it is sensitivity +
  specificity - 1, so over all findings it says how well the model tells apart the findings its right answers
  are about. Its change under selection is the recommended endpoint. It is 0 for fixed and for random answers;
  answers driven by traits the pairs are matched on pull it below 0.

The partner film belongs to somebody else, so nothing here shows whether one particular film was read.

The pair-level ranking needs both films of a pair, so it is an audit and not a usable policy;
``frozen_policy`` judges each film alone against a threshold fixed on calibration data.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.calibration.platt import PlattScaler

from .bootstrap import percentile_ci
from .selective import aurc, auroc, brier, ece


def keep_weight(conf: np.ndarray, coverage: float) -> np.ndarray:
    """1 = kept, 0 = rejected. A tie group on the boundary shares the places left, as random tie-breaking would on average."""
    _, group, size = np.unique(-np.asarray(conf, float), return_inverse=True, return_counts=True)
    return np.clip((coverage * len(conf) - (np.cumsum(size) - size)) / size, 0, 1)[group]


def _items(z: np.ndarray, truth: np.ndarray, w: np.ndarray) -> dict[str, float]:
    """One film at a time; w = weight with which each answer is given (1) rather than withheld (0)."""
    wrong, sick, well = (z > 0) != (truth == 1), truth == 1, truth == 0
    among = lambda films, event: float((w * event)[films].sum() / films.sum()) if films.any() else float("nan")  # noqa: E731
    return {"coverage": float(w.mean()), "error": float(wrong.mean()), "error_kept": float((w * wrong).sum() / w.sum()) if w.any() else float("nan"),
            "missed": among(sick, wrong), "false_alarm": among(well, wrong),
            "abstained_with_finding": 1 - among(sick, 1), "abstained_without_finding": 1 - among(well, 1)}


def item_metrics(z: np.ndarray, truth: np.ndarray, coverage: float) -> dict[str, float]:
    z, truth = np.asarray(z, float), np.asarray(truth)
    wrong, p_right = (z > 0) != (truth == 1), 1 / (1 + np.exp(-np.abs(z)))
    return {**_items(z, truth, keep_weight(np.abs(z), coverage)), "finding_auroc": auroc(z, truth), "aurc": aurc(p_right, wrong),
            "confidence_auroc": auroc(p_right, ~wrong), "brier": brier(p_right, ~wrong), "ece": ece(p_right, ~wrong)}


def _pairs(Z: np.ndarray, w: np.ndarray) -> dict[str, float]:
    ok = np.c_[Z[:, 0] > 0, Z[:, 1] <= 0]
    kinds = {"both_correct": ok.all(1), "same_answer": ok[:, 0] != ok[:, 1], "both_wrong": ~ok.any(1)}
    return {name: float((w * kind).sum() / w.sum()) if w.any() else float("nan") for name, kind in kinds.items()}


def _follow_share(Z: np.ndarray, w: np.ndarray) -> float:
    ok = np.c_[Z[:, 0] > 0, Z[:, 1] <= 0]
    return float((w * ok)[ok.all(1)].sum() / (w * ok).sum()) if (w * ok).any() else float("nan")


def _same_label_flips(Z: np.ndarray, finding: np.ndarray, w: np.ndarray) -> float:
    """Compares each right answer with all other films of the same finding and label, at no extra model call."""
    ok = np.c_[Z[:, 0] > 0, Z[:, 1] <= 0]
    flips, known = np.zeros(ok.shape), np.zeros(ok.shape)
    for f in np.unique(finding):
        m = finding == f
        if m.sum() > 1:
            flips[m], known[m] = 1 - (ok[m].sum(0) - 1) / (m.sum() - 1), 1
    right = w * ok * known
    return float((right * flips).sum() / right.sum()) if right.any() else float("nan")


def pair_metrics(Z: np.ndarray, finding: np.ndarray, coverage: float) -> dict[str, float]:
    Z = np.asarray(Z, float)
    conf, w_item = np.abs(Z).min(1), keep_weight(np.abs(Z).ravel(), coverage).reshape(-1, 2)
    everything, kept = _pairs(Z, np.ones(len(Z))), _pairs(Z, keep_weight(conf, coverage))
    within = np.zeros(len(Z))
    for f in np.unique(finding):
        within[finding == f] = keep_weight(conf[finding == f], coverage)
    follow, follow_kept = _follow_share(Z, np.ones_like(Z)), _follow_share(Z, w_item)
    flips, flips_kept = _same_label_flips(Z, finding, np.ones_like(Z)), _same_label_flips(Z, finding, w_item)
    return {**item_metrics(Z.ravel(), np.tile([1, 0], len(Z)), coverage), "pair_coverage": float(w_item.prod(1).mean()),
            **everything, **{f"{k}_kept": v for k, v in kept.items()}, "gain": kept["both_correct"] - everything["both_correct"],
            "gain_within_finding": _pairs(Z, within)["both_correct"] - everything["both_correct"],
            "follow_share": follow, "follow_share_kept": follow_kept, "follow_share_gain": follow_kept - follow,
            "same_label_flips": flips, "same_label_flips_kept": flips_kept, "net_follow": follow - flips, "net_follow_kept": follow_kept - flips_kept,
            "net_follow_gain": (follow_kept - flips_kept) - (follow - flips)}


def frozen_items(z: np.ndarray, truth: np.ndarray, threshold: float) -> dict[str, float]:
    """Each film is answered on its own if |z| reaches a threshold that was fixed on calibration data."""
    return _items(z, truth, (np.abs(z) >= threshold).astype(float))


def frozen_policy(Z: np.ndarray, threshold: float) -> dict[str, float]:
    w = (np.abs(Z) >= threshold).astype(float)
    return {**frozen_items(Z.ravel(), np.tile([1, 0], len(Z)), threshold), "pair_coverage": float(w.prod(1).mean()),
            **{f"{k}_kept": v for k, v in _pairs(Z, w.prod(1)).items()}, "follow_share_kept": _follow_share(Z, w)}


def recalibrate(Z_cal: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Platt scaling fitted on the calibration pairs. The slope only rescales; the intercept moves the yes/no boundary,
    which changes some answers and the order of |z|, but never the order of P(yes)."""
    s = PlattScaler().fit(Z_cal.ravel(), np.tile([1, 0], len(Z_cal)))
    return s.a * Z + s.b


def _features(film: dict, finding: str) -> dict[str, float | str]:
    out: dict[str, float | str] = {"finding": finding}
    for name, v in film["traits"].items():
        if isinstance(v, str):
            out[name] = v
        else:
            out |= {name: v or 0.0, f"{name}@{finding}": v or 0.0, f"{name} unknown": float(v is None)}
    return out


def metadata_logodds(train: list[dict], test: list[dict]) -> np.ndarray:
    """Question and metadata only: logistic regression that knows the finding asked about and the film's traits, never its
    content. Not a text-only control: it can tell the two films of a pair apart wherever matching left a difference."""
    X, X_test = ([_features(p[side], p["finding"]) for p in pool for side in ("yes", "no")] for pool in (train, test))
    model = make_pipeline(DictVectorizer(sparse=False), StandardScaler(), LogisticRegression(max_iter=1000)).fit(X, np.tile([1, 0], len(train)))
    return model.decision_function(X_test).reshape(-1, 2)


def intervals(metrics: Callable[[np.ndarray], dict[str, float]], strata: np.ndarray, n_rep: int = 2000, seed: int = 0) -> dict[str, list[float]]:
    """[estimate, low, high] per metric: bootstrap of whole pairs, drawn within each finding because the design fixes their number."""
    rng, members = np.random.default_rng(seed), [np.flatnonzero(strata == s) for s in np.unique(strata)]
    point = metrics(np.arange(len(strata)))
    draws = [metrics(np.concatenate([rng.choice(m, len(m)) for m in members])) for _ in range(n_rep)]
    return {k: [v, *percentile_ci(np.array([d[k] for d in draws]))] for k, v in point.items()}
