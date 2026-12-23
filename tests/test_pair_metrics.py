"""Scoring matched pairs, on ARTIFICIAL numbers only. Z[i] = log-odds of "yes" for the film with the finding, then without it."""

import sys
from pathlib import Path

import numpy as np
import pytest

from evaluation.pairs import frozen_items, frozen_policy, intervals, item_metrics, keep_weight, metadata_logodds, pair_metrics, recalibrate
from evaluation.selective import selective_risk

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import endpoint_check  # noqa: E402

ONE = np.array(["a"] * 1000)


@pytest.fixture(scope="module")
def invented():
    return {name: endpoint_check.score(*reader) for name, reader in endpoint_check.readers(60000).items()}


def test_keep_weight_agrees_with_the_projects_selective_risk_also_under_ties():
    rng = np.random.default_rng(0)
    conf, err = rng.integers(0, 6, 200).astype(float), rng.random(200) < 0.3
    for c in (0.1, 0.5, 0.7, 1.0):
        w = keep_weight(conf, c)
        assert w.sum() == pytest.approx(200 * c) and (w * err).sum() / w.sum() == pytest.approx(selective_risk(conf, err, c))


def test_an_answer_that_ignores_the_image_gets_no_pair_right_at_any_coverage():
    z = np.random.default_rng(0).normal(0, 2, 300)
    for c in (0.3, 0.7, 1.0):
        m = pair_metrics(np.c_[z, z], ONE[:300], c)
        assert m["both_correct"] == m["both_correct_kept"] == m["gain"] == 0
        assert m["same_answer_kept"] == 1 and m["error"] == m["error_kept"] == 0.5


def test_gain_by_hand():
    # confidence of a pair = the smaller |z|: 5, 4, 3, 2, 1 -> 60% coverage keeps the first three pairs
    Z = np.array([[5, -6], [4, -4], [3, 3], [-2, 2], [1, -9]], float)            # the last pair is very sure of one film only
    m = pair_metrics(Z, ONE[:5], 0.6)
    assert m["both_correct"] == pytest.approx(3 / 5) and m["both_correct_kept"] == pytest.approx(2 / 3)
    assert m["gain"] == pytest.approx(2 / 3 - 3 / 5)
    assert m["same_answer"] == pytest.approx(1 / 5) and m["both_wrong"] == pytest.approx(1 / 5) and m["both_wrong_kept"] == 0


def test_the_gain_of_random_selection_is_exactly_zero():
    Z = np.random.default_rng(1).choice([-1.0, 1.0], (400, 2))                  # equal confidence everywhere: ties are kept at random
    assert pair_metrics(Z, ONE[:400], 0.7)["gain"] == pytest.approx(0)


def test_both_correct_minus_both_wrong_is_sensitivity_plus_specificity_minus_one():
    Z = np.random.default_rng(2).normal([0.8, -0.3], 1.5, (500, 2))
    m = pair_metrics(Z, ONE[:500], 0.7)
    assert m["both_correct"] - m["both_wrong"] == pytest.approx((Z[:, 0] > 0).mean() + (Z[:, 1] <= 0).mean() - 1)


def test_confidence_that_comes_from_the_question_lowers_the_rate_of_right_pairs():
    rng, finding = np.random.default_rng(3), np.repeat(["common", "rare"], 400)
    prior = np.where(finding == "common", 3.0, 0.0)[:, None]                    # sure of "yes" for one finding, whatever the film shows
    m = pair_metrics(prior + rng.normal([0.8, -0.8], 0.6, (800, 2)), finding, 0.5)
    assert m["gain"] < -0.3 and m["same_answer_kept"] > 0.9
    assert m["gain_within_finding"] > m["gain"] + 0.3                           # inside each finding, confidence still helps


def test_selection_never_looks_at_the_labels():
    Z = np.random.default_rng(4).normal([1, -1], 2, (300, 2))
    a, b = pair_metrics(Z, ONE[:300], 0.7), pair_metrics(Z[:, ::-1], ONE[:300], 0.7)      # swap which film carries the finding
    assert a["same_answer_kept"] == pytest.approx(b["same_answer_kept"]) and a["pair_coverage"] == pytest.approx(b["pair_coverage"])
    assert a["both_correct_kept"] == pytest.approx(b["both_wrong_kept"], abs=0.01)


def test_missed_findings_false_alarms_and_abstentions_are_kept_apart():
    z, truth = np.array([3, -2, 0.1, -4, 1, -0.1]), np.array([1, 1, 1, 0, 0, 0])
    m = item_metrics(z, truth, 4 / 6)                                           # keeps |z| = 4, 3, 2, 1
    assert (m["missed"], m["false_alarm"]) == (pytest.approx(1 / 3), pytest.approx(1 / 3))
    assert m["abstained_with_finding"] == m["abstained_without_finding"] == pytest.approx(1 / 3)
    assert m["error_kept"] == pytest.approx(2 / 4) and m["error"] == pytest.approx(2 / 6)


def test_a_platt_slope_keeps_the_ranking_and_an_intercept_changes_it():
    rng = np.random.default_rng(5)
    fair, biased = rng.normal([1, -1], 1, (4000, 2)), rng.normal([3, 1], 1, (4000, 2))    # the second one says "yes" too often
    rank = lambda Z: np.argsort(np.argsort(np.abs(Z).ravel()))  # noqa: E731
    assert np.corrcoef(rank(fair), rank(recalibrate(fair, fair)))[0, 1] > 0.999
    fixed = recalibrate(biased, biased)
    assert np.corrcoef(rank(biased), rank(fixed))[0, 1] < 0.5
    same = np.repeat("a", 4000)
    assert pair_metrics(fixed, same, 0.7)["both_correct"] > pair_metrics(biased, same, 0.7)["both_correct"] + 0.3
    order = np.argsort(biased.ravel())
    assert (np.diff(fixed.ravel()[order]) >= 0).all()                           # P(yes) itself is never reordered


def test_a_frozen_threshold_reports_the_coverage_it_really_gets():
    Z = np.array([[5, -6], [4, -1], [0.5, 3], [-2, 2]], float)
    m = frozen_policy(Z, 2.0)
    assert m["coverage"] == pytest.approx(6 / 8) and m["pair_coverage"] == pytest.approx(2 / 4)
    assert m["error_kept"] == pytest.approx(3 / 6) and m["both_correct_kept"] == pytest.approx(1 / 2)
    assert m["abstained_with_finding"] == pytest.approx(1 / 4) and m["abstained_without_finding"] == pytest.approx(1 / 4)
    alone = frozen_items(np.array([3.0, -0.5, -4.0]), np.array([1, 1, 1]), 2.0)                    # films outside any pair, all with the finding
    assert alone["coverage"] == pytest.approx(2 / 3) and alone["missed"] == pytest.approx(1 / 3) and alone["error_kept"] == pytest.approx(1 / 2)


def test_the_follow_share_is_the_published_opposite_label_flip_rate():
    m = pair_metrics(np.random.default_rng(6).normal([1, -0.5], 1.5, (300, 2)), ONE[:300], 0.7)
    assert m["follow_share"] == pytest.approx(m["both_correct"] / (1 - m["error"]))
    text = pair_metrics(np.ones((40, 2)), ONE[:40], 0.7)                        # one answer whatever the film shows
    assert text["follow_share"] == text["same_label_flips"] == text["net_follow_kept"] == 0


def test_same_label_flips_by_hand():
    Z = np.array([[5, -6], [4, 1], [3, 2]], float)                              # right on all 3 films with the finding, on 1 of 3 without it
    m = pair_metrics(Z, ONE[:3], 0.5)                                           # keeps |z| = 6, 5, 4: two right "yes", the one right "no"
    assert m["same_label_flips"] == pytest.approx(1 / 4) and m["same_label_flips_kept"] == pytest.approx(1 / 3)
    assert m["net_follow_kept"] == pytest.approx(2 / 3 - 1 / 3)
    alone = pair_metrics(np.r_[Z, [[9.0, -9.0]]], np.array(["a", "a", "a", "b"]), 1.0)      # a finding with one pair has no other film to compare with
    assert alone["same_label_flips"] == pytest.approx(1 / 4)


def test_the_truth_about_an_invented_reader_by_hand():
    Z, read = np.array([[5.0, -6.0], [4.0, 1.0]]), np.array([[True, False], [False, True]])
    # right: 5, -6 and 4, of which one came from reading; half coverage keeps -6 and 5, of which one did
    assert endpoint_check.score(Z, ONE[:2], read, 0.5)["truth"] == pytest.approx(1 / 2 - 1 / 3)


def test_the_net_follow_share_is_how_well_the_findings_behind_the_right_answers_are_told_apart():
    Z, finding, _ = endpoint_check.readers(60000)["sees 3 findings, very sure of 3 from the question"]
    right, kept = np.c_[Z[:, 0] > 0, Z[:, 1] <= 0], keep_weight(np.abs(Z).ravel(), 0.7).reshape(-1, 2)
    youden = np.array([right[finding == f].mean(0).sum() - 1 for f in range(6)])[finding][:, None]               # sensitivity + specificity - 1
    m = pair_metrics(Z, finding, 0.7)
    assert m["net_follow"] == pytest.approx((right * youden).sum() / right.sum(), abs=0.01)
    assert m["net_follow_kept"] == pytest.approx((kept * right * youden).sum() / (kept * right).sum(), abs=0.01)
    assert m["net_follow_gain"] == pytest.approx(m["net_follow_kept"] - m["net_follow"]) and m["net_follow_gain"] < -0.05


def test_the_net_change_stays_silent_where_the_other_measures_mislead(invented):
    for name, misled in (("reads every film equally well", "gain"), ("never reads: random but sure for 3, one fixed answer for 3", "gain"),
                         ("never reads: random but sure for 3, one fixed answer for 3", "follow_share_gain"), ("reads half the films, recalibrated", "follow_share_gain")):
        m = invented[name]
        assert m["truth"] < 0.005 and m[misled] > 0.03 and abs(m["net_follow_gain"]) < 0.01, name


def test_the_net_change_has_the_right_sign_when_confidence_prefers_some_findings(invented):
    good, bad = invented["sees 3 findings, unsure about 3"], invented["sees 3 findings, very sure of 3 from the question"]
    assert good["truth"] > 0.05 and good["net_follow_gain"] > 0.05
    assert bad["truth"] < -0.05 and bad["net_follow_gain"] < -0.05


def test_no_measure_from_another_persons_film_shows_which_films_were_read(invented):
    for name in ("reads half the films, very sure of no on the rest", "reads half the films, unsure no on the rest"):
        assert abs(invented[name]["truth"]) > 0.1 and abs(invented[name]["net_follow_gain"]) < 0.01, name


def test_recalibration_can_reverse_the_follow_share_and_the_gain_but_not_the_net_change(invented):
    raw, cal = invented["reads half the films, very sure of no on the rest"], invented["reads half the films, recalibrated"]
    assert all(raw[k] < -0.03 < 0.03 < cal[k] for k in ("gain", "follow_share_gain"))
    assert abs(raw["net_follow_gain"]) < 0.01 and abs(cal["net_follow_gain"]) < 0.01


def test_the_net_change_points_the_wrong_way_less_often_than_the_other_measures():
    said, wrong = {}, {}
    for recipe in endpoint_check.RECIPES:
        for seed in range(40):
            for rule, (s, w) in endpoint_check.judge((recipe, seed), pairs=3000).get("raw", {}).items():
                said[rule], wrong[rule] = said.get(rule, 0) + s, wrong.get(rule, 0) + w
    rate = {rule: wrong[rule] / said[rule] for rule in said}
    assert said["net follow share"] > 20 and rate["net follow share"] < min(rate["gain"], rate["follow share"])


def test_hiding_the_finding_on_the_same_film_is_tied_to_confidence_even_in_a_plain_reader():
    m = endpoint_check.hide_the_finding(100000)
    assert m["confidence_if_the_answer_changes"] < m["confidence_if_not"] - 0.05                                # looks as if confidence avoided the finding
    assert m["correlation_of_log_odds_with_the_drop"] > 0.2                                                     # looks as if it preferred it


def test_the_largest_possible_net_change():
    assert endpoint_check.largest_net_change([0.5] * 6) == pytest.approx(0)                                     # all findings read equally well: it cannot move
    # best-read finding first, 50% coverage: right answers 0.9 of it, then none of the other -> 0.8 minus (0.9 * 0.8 + 0.5 * 0) / 1.4
    assert endpoint_check.largest_net_change([0.0, 0.8], 0.5) == pytest.approx(0.8 - 0.72 / 1.4)


def rows(n, shift, seed):
    """Artificial pairs whose films with the finding are ``shift`` years older."""
    rng = np.random.default_rng(seed)
    age = lambda extra: {"traits": {"age": float(rng.normal(50 + extra, 10)) if rng.random() > 0.2 else None, "sex": str(rng.choice(["F", "M"]))}}  # noqa: E731
    return [{"finding": str(rng.choice(["a", "b"])), "yes": age(shift), "no": age(0)} for _ in range(n)]


def test_the_metadata_predictor_finds_a_planted_shortcut_and_nothing_in_a_matched_pool():
    auc = lambda shift: item_metrics(metadata_logodds(rows(300, shift, 0), rows(600, shift, 1)).ravel(), np.tile([1, 0], 600), 0.7)["finding_auroc"]  # noqa: E731
    assert auc(15) > 0.75 and auc(0) == pytest.approx(0.5, abs=0.05)


def test_intervals_resample_pairs_within_finding():
    Z = np.random.default_rng(7).normal([1, -1], 1.5, (400, 2))
    finding = np.repeat(["a", "b"], [100, 300])
    seen = []
    out = intervals(lambda i: seen.append((finding[i] == "a").sum()) or pair_metrics(Z[i], finding[i], 0.7), finding, n_rep=200, seed=0)
    est, lo, hi = out["both_correct"]
    assert lo < est < hi and hi - lo == pytest.approx(2 * 1.96 * (est * (1 - est) / 400) ** 0.5, rel=0.25)
    assert set(seen) == {100}                                                   # the number of pairs per finding is fixed by design


def world(n, prefers_following, seed=0, knows_right=0.6):
    """Pairs right on both films (40%), one answer for both (50%) or wrong on both (10%). Confidence always rises with
    "this answer is right"; ``prefers_following`` adds more for right answers that change with the finding."""
    rng = np.random.default_rng(seed)
    kind, first = rng.choice(3, n, p=[0.4, 0.5, 0.1]), rng.random(n) < 0.5
    ok = np.c_[(kind == 0) | (kind == 1) & first, (kind == 0) | (kind == 1) & ~first]
    size = np.exp(rng.normal(0, 1, (n, 2)) + knows_right * ok + prefers_following * (kind == 0)[:, None])
    return np.where(ok, size, -size) * [1, -1]


def test_the_follow_share_by_hand():
    Z = np.array([[5, -6], [4, 1], [-3, -2]], float)                            # right on both; "yes" twice; "no" twice
    m = pair_metrics(Z, ONE[:3], 0.5)                                           # keeps |z| = 6, 5, 4
    assert m["follow_share"] == pytest.approx(2 / 4) and m["follow_share_kept"] == pytest.approx(2 / 3) and m["follow_share_gain"] == pytest.approx(2 / 3 - 2 / 4)
