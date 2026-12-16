import numpy as np
import pytest

from src.adaptive_inference.policies import ClaimArrays, binary_entropy, fit_maps, recheck_selection, score_methods
from src.calibration.platt import PlattScaler
from evaluation.selective import selective_risk


def _claims(n, rng, informative_relook=True):
    z1 = rng.normal(0, 2, size=n)
    p = 1 / (1 + np.exp(-(0.8 * z1)))
    supported = (rng.random(n) < p).astype(int)
    noise = 1.0 if informative_relook else 0.0
    z2 = z1 + noise * rng.normal(0, 1, size=n)
    z3 = z1 + noise * rng.normal(0, 1, size=n)
    return ClaimArrays(item_ids=np.array([f"i{i}" for i in range(n)], dtype=object),
                       groups=np.array([f"g{i // 3}" for i in range(n)], dtype=object),
                       z1=z1, z2=z2, z3=z3, errors=1 - supported, tie=rng.random(n))


def test_platt_recovers_parameters():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 2, size=20000)
    y = (rng.random(x.size) < 1 / (1 + np.exp(-(1.5 * x - 0.5)))).astype(int)
    m = PlattScaler().fit(x, y)
    assert m.converged
    assert m.a == pytest.approx(1.5, abs=0.08)
    assert m.b == pytest.approx(-0.5, abs=0.08)


def test_platt_separable_and_single_class_are_finite():
    m = PlattScaler().fit(np.array([-2.0, -1.0, 1.0, 2.0]), np.array([0, 0, 1, 1]))
    assert np.isfinite(m.a) and np.isfinite(m.b)
    p = m.predict(np.array([-10.0, 10.0]))
    assert 0 < p[0] < 0.5 < p[1] < 1
    m1 = PlattScaler().fit(np.array([0.1, 0.5, 2.0]), np.array([1, 1, 1]))
    assert np.all(np.isfinite(m1.predict(np.array([0.0, 1.0]))))
    with pytest.raises(ValueError):
        PlattScaler().fit(np.array([]), np.array([]))


def test_budgets_match_and_adaptive_never_exceeds_fixed():
    rng = np.random.default_rng(1)
    for n in (5, 6, 51, 100):
        cal, ev = _claims(80, rng), _claims(n, rng)
        out = score_methods(ev, fit_maps(cal), rng=rng, n_random=5)
        assert out["A_calibrated_confidence"].calls == n
        assert out["B_fixed_second_look"].calls == 2 * n
        assert out["C_adaptive_recheck"].calls == n + 2 * (n // 2) <= 2 * n
        assert out["R_random_recheck"].calls == out["C_adaptive_recheck"].calls
        assert out["F_full_recheck"].calls == 3 * n
        used = out["C_adaptive_recheck"].looks_used
        assert used[:, 0].all() and used[:, 1].sum() == n // 2 and (used[:, 1] == used[:, 2]).all()


def test_recheck_selection_picks_most_uncertain():
    s1 = np.array([0.99, 0.5, 0.02, 0.45, 0.9, 0.6])
    sel = recheck_selection(s1, tie=np.zeros(6), k=3)
    assert set(sel.tolist()) == {1, 3, 5}
    assert binary_entropy(np.array([0.5]))[0] == pytest.approx(np.log(2))


def test_uninformative_relooks_make_adaptive_equal_to_single_look():
    rng = np.random.default_rng(2)
    cal, ev = _claims(200, rng, informative_relook=False), _claims(120, rng, informative_relook=False)
    out = score_methods(ev, fit_maps(cal))
    a, c = out["A_calibrated_confidence"].scores, out["C_adaptive_recheck"].scores
    assert np.allclose(a, c, atol=1e-6)


def test_b0_is_base_rate_at_every_coverage():
    rng = np.random.default_rng(3)
    cal, ev = _claims(100, rng), _claims(60, rng)
    out = score_methods(ev, fit_maps(cal))
    s = out["B0_unfiltered"].scores
    assert np.ptp(s) == 0
    for c in (0.5, 0.7, 0.9):
        assert selective_risk(s, ev.errors, c) == pytest.approx(ev.errors.mean())
