"""How many matched pairs the study needs (Sprint 5, task 7).

Three measures at 70% coverage: the change in the net follow share (recommended endpoint; its noise comes from the
invented readers in endpoint_check.py), the gain (both-correct rate among the kept pairs minus the rate among all
pairs) and the change in the follow share (of the right answers, those that are right on both films).
Everything here is a planning assumption or arithmetic; no data are read.

  python scripts/pair_sample_size.py       # writes results/sprint5/sample_size.json and prints the tables
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
import math
from pathlib import Path

from scipy.stats import norm

from src.datasets.fresh_data import AVERAGE_IMAGE_BYTES
from src.utils.config import load_yaml
from src.utils.paths import CONFIGS_DIR, RESULTS_DIR

GAINS = (0.03, 0.05, 0.10)
RATES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)           # both-correct rate among all pairs
ITEM_ACCURACY = (0.60, 0.65, 0.70, 0.75, 0.80)
WITHIN_PAIR = (-0.2, 0.0, 0.2)                   # correlation between "right on one film" and "right on the other"
DESIGN_EFFECTS = (1.0, 1.15, 1.3)                # between pairs, e.g. one patient behind several films; VinDr-CXR cannot rule it out
BOTH_WRONG = 0.1                                 # share of pairs wrong on both films; the rest get one answer for both
PLAN = {"both_correct": 0.4, "design_effect": 1.15}
NET_NOISE = 0.0164                               # standard error of the change in the net follow share at 400 pairs; 95% of 200 random invented readers stay below it


def both_right(item_accuracy: float, correlation: float) -> float:
    return item_accuracy**2 + correlation * item_accuracy * (1 - item_accuracy)


def _z2(power: float, alpha: float) -> float:
    return (norm.ppf(1 - alpha / 2) + norm.ppf(power)) ** 2


def pairs_needed(p: float, gain: float, coverage: float, power: float, design_effect: float = 1.0, alpha: float = 0.05) -> int | None:
    """Pairs for a two-sided 95% interval around ``gain`` to exclude zero; None if no ranking could produce that gain.

    Conservative for coverage of at least one half: the last term is the most that estimating the cut-off
    from the same pairs can add when the both-correct rate never falls as confidence rises."""
    kept, rejected = p + gain, p - coverage * gain / (1 - coverage)
    if kept > 1 or rejected < 0:
        return None
    variance = (1 - coverage) ** 2 * (kept * (1 - kept) / coverage + rejected * (1 - rejected) / (1 - coverage)) + gain**2 * coverage / (1 - coverage)
    return math.ceil(design_effect * _z2(power, alpha) * variance / gain**2)


def pairs_needed_follow(p: float, same_answer: float, gain: float, coverage: float, power: float, design_effect: float = 1.0, alpha: float = 0.05) -> int:
    """Pairs for the change in the follow share. Careful side: right answers are kept no more often than wrong ones."""
    right = 2 * p + same_answer                                  # right answers per pair
    share = 2 * p / right
    return math.ceil(design_effect * _z2(power, alpha) * share * (1 - share) / right * (1 - coverage) / coverage / gain**2)


def pairs_needed_net(gain: float, power: float, design_effect: float = 1.0, alpha: float = 0.05) -> int:
    """Pairs for the change in the net follow share, whatever the both-correct rate."""
    return math.ceil(design_effect * _z2(power, alpha) * 400 * NET_NOISE**2 / gain**2)


def smallest_gain(pairs: int, p: float, coverage: float, power: float, design_effect: float) -> float | None:
    for g in (g / 1000 for g in range(1, 300)):
        n = pairs_needed(p, g, coverage, power, design_effect)
        if n is None:
            return None
        if n <= pairs:
            return g
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(RESULTS_DIR / "sprint5" / "sample_size.json"))
    args = ap.parse_args(argv)
    cfg = load_yaml(CONFIGS_DIR / "sprint5" / "matched_pairs.yaml")
    c, caps, findings = cfg["coverage"], cfg["pairs_per_finding"], len(cfg["datasets"]["vindr_cxr"]["findings"])
    limit, other, unmatched = caps["evaluation"] * findings, (caps["development"] + caps["calibration"]) * findings, sum(cfg["unmatched_films"].values())
    calibration = caps["calibration"] * findings

    needed = [{"both_correct": p, "gain": g, "power": power, "design_effect": de, "kept": round(p + g, 4), "rejected": round(p - c * g / (1 - c), 4),
               "pairs": pairs_needed(p, g, c, power, de)} for p in RATES for g in GAINS for power in (0.8, 0.9) for de in DESIGN_EFFECTS]
    follow = [{"both_correct": p, "same_answer": round(1 - BOTH_WRONG - p, 2), "gain": g, "power": power, "design_effect": de,
               "pairs": pairs_needed_follow(p, 1 - BOTH_WRONG - p, g, c, power, de)} for p in RATES for g in GAINS for power in (0.8, 0.9) for de in DESIGN_EFFECTS]
    net = [{"gain": g, "power": power, "design_effect": de, "pairs": pairs_needed_net(g, power, de)} for g in GAINS for power in (0.8, 0.9) for de in DESIGN_EFFECTS]

    def cost(n: int) -> dict:
        """Films and disk for ``n`` evaluation pairs plus the other pools; as in build_matched_pairs.py, the reserve applies to pairs only."""
        fetched = math.ceil(2 * (n + other) * cfg["reserve"]) + unmatched
        return {"evaluation_pairs": n, "films_used": 2 * (n + other) + unmatched, "films_fetched": fetched, "disk_gb": {d: round(fetched * b / 1e9, 1) for d, b in AVERAGE_IMAGE_BYTES.items()}}

    plan = []
    for g in GAINS:
        p, de = PLAN["both_correct"], PLAN["design_effect"]
        n = max(pairs_needed(p, g, c, 0.8, de), pairs_needed_follow(p, 1 - BOTH_WRONG - p, g, c, 0.8, de), pairs_needed_net(g, 0.8, de))       # enough for every measure
        plan.append({"gain": g, "fits_the_limits": n <= limit, **cost(n)})
    result = {
        "status": "planning assumptions, not results", "coverage": c, "plan_assumes": {**PLAN, "power": 0.8}, "evaluation_pair_limit": limit, "other_pairs": other,
        "calibration_pairs": calibration, "unmatched_films": unmatched, "largest_possible_gain": {str(p): round(min(p / c, 1) - p, 3) for p in RATES},
        "pairs_needed": needed, "pairs_needed_follow_share": follow, "pairs_needed_net_follow_share": net, "two_primary_models_5_points": pairs_needed_net(0.05, 0.8, PLAN["design_effect"], 0.025), "plan": plan, "draft_limits": cost(limit),
        "smallest_gain_at_the_limit": [{"both_correct": p, "design_effect": de, "gain": smallest_gain(limit, p, c, 0.8, de)} for p in RATES for de in DESIGN_EFFECTS],
        "both_correct_from_item_accuracy": [{"item_accuracy": a, "within_pair_correlation": r, "both_correct": round(both_right(a, r), 3)} for a in ITEM_ACCURACY for r in WITHIN_PAIR],
        # 95% half-width of the coverage a calibration threshold will really give: items independent, or a pair counted once
        "calibration_coverage_halfwidth": [round(norm.ppf(0.975) * math.sqrt(c * (1 - c) / n), 3) for n in (2 * calibration, calibration)],
        "calibration_pairs_for_5_points": math.ceil(c * (1 - c) * (norm.ppf(0.975) / 0.05) ** 2)}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"Evaluation pairs needed at {c:.0%} coverage (80% power / 90% power); the draft pool allows at most {limit}")
    print("\n| change in the net follow share | " + " | ".join(f"design effect {de}" for de in DESIGN_EFFECTS) + " |\n|---|" + "---|" * len(DESIGN_EFFECTS))
    for g in GAINS:
        print(f"| {100 * g:.0f} points | " + " | ".join(" / ".join(str(r["pairs"]) for r in net if (r["gain"], r["design_effect"]) == (g, de)) for de in DESIGN_EFFECTS) + " |")
    for title, table in (("both-correct gain", needed), ("change in the follow share", follow)):
        print(f"\n| both correct, all pairs | {title} | " + " | ".join(f"design effect {de}" for de in DESIGN_EFFECTS) + " |")
        print("|---|---|" + "---|" * len(DESIGN_EFFECTS))
        for p in RATES:
            for g in GAINS:
                cells = [" / ".join(str(r["pairs"] or "impossible") for r in table if (r["both_correct"], r["gain"], r["design_effect"]) == (p, g, de)) for de in DESIGN_EFFECTS]
                print(f"| {p:.0%} | {100 * g:.0f} points | " + " | ".join(cells) + " |")
    print(json.dumps({k: v for k, v in result.items() if not k.startswith("pairs_needed")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
