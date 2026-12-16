import numpy as np
import pytest

from evaluation.selective import aurc, auroc, brier, ece, risk_at_counts, selective_risk


def test_selective_risk_integer_coverages():
    s = np.array([0.9, 0.8, 0.7, 0.6])
    e = np.array([0, 1, 0, 1])
    assert selective_risk(s, e, 0.5) == pytest.approx(0.5)
    assert selective_risk(s, e, 0.75) == pytest.approx(1 / 3)
    assert selective_risk(s, e, 1.0) == pytest.approx(0.5)
    assert selective_risk(s, e, 0.25) == pytest.approx(0.0)


def test_selective_risk_fractional_boundary():
    s = np.array([0.9, 0.8, 0.7, 0.6])
    e = np.array([0, 1, 1, 0])
    # keep 2.5 claims: errors 0 + 1 + 0.5*1 = 1.5 -> 1.5 / 2.5
    assert selective_risk(s, e, 0.625) == pytest.approx(1.5 / 2.5)


def test_selective_risk_ties_are_expected_value():
    s = np.array([0.9, 0.5, 0.5, 0.1])
    e = np.array([0, 1, 0, 1])
    # keep 2: first claim (0 errors) + half of the tied pair (1 error in 2) -> 0.5 / 2
    assert selective_risk(s, e, 0.5) == pytest.approx(0.25)
    const = np.full(10, 0.3)
    errs = np.array([1, 0, 0, 1, 0, 0, 0, 1, 0, 0])
    for c in (0.1, 0.35, 0.7, 1.0):
        assert selective_risk(const, errs, c) == pytest.approx(errs.mean())


def test_selective_risk_matches_brute_force_random():
    rng = np.random.default_rng(0)
    for _ in range(50):
        n = int(rng.integers(3, 40))
        s = rng.integers(0, 5, size=n) / 4.0          # many ties
        e = rng.integers(0, 2, size=n)
        k = int(rng.integers(1, n + 1))
        # brute force: average risk over many random tie-breaks
        acc = []
        for _ in range(400):
            order = np.lexsort((rng.random(n), -s))
            acc.append(e[order[:k]].mean())
        assert risk_at_counts(s, e, np.array([k]))[0] == pytest.approx(np.mean(acc), abs=0.05)


def test_aurc_perfect_ranking():
    s = np.array([0.9, 0.8, 0.3, 0.2])
    e = np.array([0, 0, 1, 1])
    assert aurc(s, e) == pytest.approx((0 + 0 + 1 / 3 + 1 / 2) / 4)
    assert aurc(s, e) < aurc(-s, e)


def test_auroc_matches_sklearn_with_ties():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(1)
    for _ in range(20):
        y = rng.integers(0, 2, size=60)
        if y.min() == y.max():
            continue
        s = rng.integers(0, 6, size=60) / 5.0
        assert auroc(s, y) == pytest.approx(roc_auc_score(y, s))
    assert np.isnan(auroc(np.array([0.1, 0.2]), np.array([1, 1])))


def test_ece_and_brier():
    p = np.array([0.25] * 4 + [0.75] * 4)
    y = np.array([1, 0, 0, 0, 1, 1, 1, 0])
    assert ece(p, y) == pytest.approx(0.0)
    assert brier(np.array([1.0, 0.0]), np.array([1, 0])) == 0.0
    assert ece(np.array([0.9, 0.9]), np.array([0, 0])) == pytest.approx(0.9)


def test_invalid_coverage():
    with pytest.raises(ValueError):
        selective_risk(np.array([0.1]), np.array([0]), 0.0)
