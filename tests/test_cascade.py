"""Question-level policies on synthetic data: metrics, bootstrap, leakage and cost accounting."""

import numpy as np
import pytest

from evaluation.cascade import bootstrap_weights, evaluate, matched_shares, run_policies
from evaluation.selective import aurc, auroc, ece, selective_risk

COST = {"a": {"2b": 0.2, "4b": 0.3, "L2": 0.4}, "b": {"2b": 0.25, "4b": 0.35, "L2": 0.45}}
GRID = [0.0, 0.2, 1.0]


def table(seed=0, n=240):
    rng = np.random.default_rng(seed)
    y = rng.random(n) < 0.5
    s = np.where(y, 1.0, -1.0)
    z2, z4 = s + rng.normal(0, 2, n), 1.5 * s + rng.normal(0, 1.5, n)
    return {"y": y, "group": np.array([f"g{i // 3}" for i in range(n)]), "dataset": np.repeat(["a", "b"], n // 2), "z2": z2, "z4": z4,
            "zL2": z2 + rng.normal(0, 1, n), "abn2": z2 > 0, "abn4": z4 > 0, "F": rng.normal(0, 1, (n, 2))}


@pytest.fixture(scope="module")
def ran():
    T = table()
    return T, run_policies(T, COST, GRID, folds=5, repeats=2, random_draws=3, seed=1)


def test_metrics_agree_with_the_existing_single_sample_functions(ran):
    T, pol = ran
    q, y = pol[("4b", None)], T["y"]
    one = type(q)(*(getattr(q, k)[:1] for k in ("p", "conf", "abn", "cost", "used_4b")))
    m = {k: v[0] for k, v in evaluate(one, y, np.ones((1, len(y))), 0.7).items()}
    err = one.abn[0] != y
    assert m["selective_risk"] == pytest.approx(selective_risk(one.conf[0], err, 0.7))
    assert m["aurc"] == pytest.approx(aurc(one.conf[0], err.astype(float)))
    assert m["auroc"] == pytest.approx(auroc(one.p[0], y)) and m["ece"] == pytest.approx(ece(one.p[0], y))
    # an abstention is neither a detection nor a miss
    assert m["abnormal_missed"] + m["abnormal_abstained"] + m["abnormal_detected"] == pytest.approx(1)


def test_weights_reproduce_literal_group_resampling(ran):
    T, pol = ran
    q, W = pol[("adaptive", 0.2)], bootstrap_weights(T["group"], 3, seed=5)
    got = evaluate(q, T["y"], W, 0.7)
    idx = np.repeat(np.arange(len(T["y"])), W[2].astype(int))
    y = T["y"][idx]
    want = np.mean([selective_risk(c[idx], a[idx] != y, 0.7) for c, a in zip(q.conf, q.abn)])
    assert got["selective_risk"][2] == pytest.approx(want)
    assert got["auroc"][2] == pytest.approx(np.mean([auroc(p[idx], y) for p in q.p]))


def test_a_questions_own_label_cannot_change_its_own_prediction(ran):
    T, pol = ran
    flipped = {**T, "y": np.where(T["group"] == "g0", ~T["y"], T["y"])}
    again = run_policies(flipped, COST, GRID, folds=5, repeats=2, random_draws=3, seed=1)
    mine = T["group"] == "g0"
    for key in (("4b", None), ("verify_all", None), ("adaptive", 0.2), ("router", 0.2), ("recheck", 0.2)):
        assert np.allclose(pol[key].p[:, mine], again[key].p[:, mine])


def test_costs_and_matched_compute(ran):
    T, pol = ran
    assert np.allclose(pol[("adaptive", 0.0)].p, pol[("2b", None)].p)
    assert np.allclose(pol[("adaptive", 1.0)].p, pol[("verify_all", None)].p)
    cost = {k: v.cost.mean() for k, v in pol.items()}
    assert cost[("random_escalation", 0.2)] == pytest.approx(cost[("adaptive", 0.2)])
    assert cost[("random_routing", 0.2)] == pytest.approx(cost[("adaptive", 0.2)], rel=0.03)
    assert cost[("adaptive", 1.0)] == pytest.approx(cost[("4b", None)] + cost[("2b", None)])
    route, recheck = matched_shares(0.2, COST["a"])      # 0.2 + 0.2 * 0.3 = 0.26 seconds either way
    assert 0.2 + route * 0.1 == pytest.approx(0.26) and 0.2 + recheck * 0.4 == pytest.approx(0.26)


@pytest.mark.parametrize("informative", [True, False])
def test_adaptive_beats_random_escalation_only_when_2b_confidence_is_informative(informative):
    rng = np.random.default_rng(3)
    n = 1500
    y = rng.random(n) < 0.5
    s, hard = np.where(y, 1.0, -1.0), rng.random(n) < 0.35
    # easy questions: the 2B is right and sure. Hard ones: it guesses, with low confidence only if `informative`.
    z2 = np.where(hard, rng.choice([-1, 1], n) * (0.2 if informative else 3.0), 3.0 * s) + rng.normal(0, 0.1, n)
    z4 = 3 * s + rng.normal(0, 1, n)
    T = {"y": y, "group": np.arange(n).astype(str), "dataset": np.repeat("a", n), "z2": z2, "z4": z4, "zL2": z2, "abn2": z2 > 0, "abn4": z4 > 0,
         "F": rng.normal(0, 1, (n, 2))}
    pol = run_policies(T, COST, [0.3], folds=5, repeats=2, random_draws=4, seed=0)
    err = {k: evaluate(pol[(k, 0.3)], y, np.ones((1, n)), 1.0)["error_rate_full"][0] for k in ("adaptive", "random_escalation")}
    gap = err["random_escalation"] - err["adaptive"]
    assert gap > 0.05 if informative else abs(gap) < 0.03
