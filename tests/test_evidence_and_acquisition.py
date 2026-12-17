"""Evidence-diversity statistics and acquisition policies on synthetic data with known structure."""

from __future__ import annotations

import numpy as np
import pytest

from evaluation.evidence_diversity import _log_loss, crossfit, incremental_utility, pairwise
from src.adaptive_inference.acquisition import (
    ConfidenceGuidedPolicy, CostGuidedPolicy, FixedOrderPolicy, RandomPolicy, UtilityGuidedPolicy, simulate,
)


def _data(n: int = 300, seed: int = 0):
    """y = error. L1 and "dup" (a near copy of L1) are weak; "new" carries independent signal."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    l1 = -0.6 * y + rng.normal(0, 1, n)
    X = {"L1": l1, "dup": l1 + rng.normal(0, 0.05, n), "new": -1.5 * y + rng.normal(0, 1, n)}
    return X, y, np.repeat(np.arange(n // 2), 2)


def test_pairwise_flags_redundant_and_complementary_operations():
    X, y, _ = _data()
    rows = {(r["a"], r["b"]): r for r in pairwise(X, y)}
    assert rows[("L1", "dup")]["spearman"] > 0.95 and rows[("L1", "dup")]["disagreement"] < 0.05
    assert rows[("L1", "new")]["errors_rejected_only_by_b"] > rows[("L1", "dup")]["errors_rejected_only_by_b"]


def test_incremental_utility_separates_signal_from_redundancy():
    X, y, g = _data()
    useful = incremental_utility(X, y, g, ["L1"], "new", n_rep=200)
    redundant = incremental_utility(X, y, g, ["L1"], "dup", n_rep=200)
    assert useful["logloss_reduction_ci95"][0] > 0 and useful["auroc_with_new"] > useful["auroc_base"]
    assert redundant["logloss_reduction"] < useful["logloss_reduction"]


def test_policies_respect_budget_and_prefer_informative_evidence():
    X, y, g = _data(n=200)
    cost = lambda op, acquired: {"L1": 1.0, "dup": 1.0, "new": 1.0}[op]  # noqa: E731
    for policy in (RandomPolicy(), FixedOrderPolicy(["dup", "new"]), CostGuidedPolicy(),
                   ConfidenceGuidedPolicy(["new", "dup"], tau=0.3), UtilityGuidedPolicy(),
                   UtilityGuidedPolicy(redundancy_penalty=1.0)):
        out = simulate(policy, X, y, g, cost, budget=2.0, k=4)
        assert np.all(out["cost"] <= 2.0 + 1e-9) and np.all(np.isfinite(out["p_error"]))
    voi = simulate(UtilityGuidedPolicy(), X, y, g, cost, budget=2.0, k=4)
    picked_new = np.mean(voi["n_ops"] == 2)
    assert picked_new > 0.5          # with one extra call allowed, utility guidance buys evidence
    none = simulate(FixedOrderPolicy([]), X, y, g, cost, budget=1.0, k=4)
    assert np.all(none["n_ops"] == 1) and np.all(none["cost"] == pytest.approx(1.0))


def test_crossfit_scaling_keeps_a_small_scale_feature_informative():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200).astype(float)
    X = {"tiny": (y + rng.normal(0, 0.5, 200)) * 0.01}   # predictive, but on an encoder-margin scale
    g = np.arange(200).astype(str)
    raw, scaled = crossfit(X, y, g, ["tiny"]), crossfit(X, y, g, ["tiny"], scale=True)
    assert _log_loss(scaled, y) < _log_loss(raw, y) - 0.05   # unscaled L2 shrinks it towards the base rate
