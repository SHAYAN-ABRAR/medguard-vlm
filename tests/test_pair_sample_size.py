"""Sample-size planning for the matched-pair endpoint. Simulated outcomes only; no data are read."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from evaluation.pairs import keep_weight
from src.utils.paths import RESULTS_DIR

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pair_sample_size  # noqa: E402


@pytest.mark.parametrize("shape, highest", [("rises steadily with confidence", 0.86), ("flat across the cut-off", 0.84)])
def test_the_planned_pairs_give_the_stated_power(shape, highest):
    p, gain, c, reps = 0.4, 0.05, 0.7, 4000
    n = pair_sample_size.pairs_needed(p, gain, c, power=0.8)
    rng = np.random.default_rng(0)
    s = rng.random((reps, n))                                           # confidence, as its rank from 0 to 1
    if shape.startswith("rises"):
        slope = 2 * gain / (1 - c)
        rate = p - slope / 2 + slope * s
    else:                                                               # pairs just under the cut-off are as good as the kept ones
        kept, rejected = p + gain, p - c * gain / (1 - c)
        rate = np.where(s >= 1 - c - 0.1, kept, (0.3 * rejected - 0.1 * kept) / 0.2)
    y = rng.random((reps, n)) < rate
    w = np.array([keep_weight(row, c) for row in s])
    estimate = (w * y).sum(1) / w.sum(1) - y.mean(1)
    assert estimate.mean() == pytest.approx(gain, abs=0.002)
    assert 0.78 <= (estimate > 1.96 * estimate.std()).mean() <= highest


def test_impossible_gains_are_refused_and_dependence_costs_pairs():
    need = lambda **kw: pair_sample_size.pairs_needed(**{"p": 0.4, "gain": 0.05, "coverage": 0.7, "power": 0.8, **kw})  # noqa: E731
    assert need(p=0.2, gain=0.10) is None                               # even perfect ranking gains only 0.2 / 0.7 - 0.2 = 0.086
    assert need(p=0.95, gain=0.10) is None
    assert need(gain=0.03) > need() > need(gain=0.10)
    assert need(design_effect=1.3) == pytest.approx(1.3 * need(), abs=2)
    assert need(power=0.9) > need()


def test_pair_rate_from_item_accuracy():
    assert pair_sample_size.both_right(0.7, 0.0) == pytest.approx(0.49)
    assert pair_sample_size.both_right(0.7, 1.0) == pytest.approx(0.70)
    assert pair_sample_size.both_right(0.7, -0.2) < 0.49 < pair_sample_size.both_right(0.7, 0.2)


def test_the_script_covers_every_requested_effect_size(tmp_path, capsys):
    assert pair_sample_size.main(["--out", str(tmp_path / "s.json")]) == 0
    r = json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))
    assert {row["gain"] for row in r["pairs_needed"]} == {row["gain"] for row in r["pairs_needed_follow_share"]} == {0.03, 0.05, 0.10}
    assert len({row["both_correct"] for row in r["pairs_needed"]}) >= 4 and {row["design_effect"] for row in r["pairs_needed"]} >= {1.0, 1.3}
    plan = {row["gain"]: row for row in r["plan"]}
    assert plan[0.05]["films_used"] == 2 * (plan[0.05]["evaluation_pairs"] + r["other_pairs"]) + r["unmatched_films"]
    assert plan[0.05]["films_fetched"] == 3 * (plan[0.05]["evaluation_pairs"] + r["other_pairs"]) + r["unmatched_films"]      # the reserve applies to pairs only, as in build_matched_pairs.py
    assert r["draft_limits"]["evaluation_pairs"] == r["evaluation_pair_limit"] and r["draft_limits"]["films_fetched"] == 3 * 960 + 300
    assert plan[0.03]["fits_the_limits"] is False and plan[0.10]["fits_the_limits"] is True
    assert "|" in capsys.readouterr().out


def test_the_follow_share_plan_matches_simulated_spread():
    from evaluation.pairs import pair_metrics
    from tests.test_pair_metrics import world

    n, one = 400, np.repeat("a", 400)
    spread = {k: np.std([pair_metrics(world(n, 0.0, seed, k), one, 0.7)["follow_share_gain"] for seed in range(600)]) for k in (0.0, 0.6)}
    detectable = 2.8016 * spread[0.0]                                   # 80% power, two-sided 5%
    assert pair_sample_size.pairs_needed_follow(0.4, 0.5, detectable, 0.7, power=0.8) == pytest.approx(n, rel=0.15)
    assert spread[0.6] < spread[0.0]                                    # planning with uninformative confidence is the careful side


def test_pairs_for_the_net_change_follow_from_the_noise_of_the_invented_readers():
    stored = json.loads((RESULTS_DIR / "sprint5" / "endpoint_check.json").read_text(encoding="utf-8"))["standard_error_at_400_pairs"]["net_follow_gain"]
    assert pair_sample_size.NET_NOISE == stored["95%"]
    assert pair_sample_size.pairs_needed_net((1.95996 + 0.84162) * stored["95%"], power=0.8) == pytest.approx(400, abs=1)
    assert pair_sample_size.pairs_needed_net(0.05, power=0.8, design_effect=1.3) == pytest.approx(1.3 * pair_sample_size.pairs_needed_net(0.05, power=0.8), abs=2)


def test_the_plan_is_enough_for_every_measure(tmp_path):
    pair_sample_size.main(["--out", str(tmp_path / "s.json")])
    s = json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))
    for row in s["plan"]:
        for table in ("pairs_needed", "pairs_needed_follow_share", "pairs_needed_net_follow_share"):
            same = [r["pairs"] for r in s[table] if r["gain"] == row["gain"] and r["power"] == 0.8 and r["design_effect"] == 1.15 and r.get("both_correct", 0.4) == 0.4]
            assert len(same) == 1 and row["evaluation_pairs"] >= same[0]
