"""Which measure answers the research question? The candidates on invented readers whose habits are known (Sprint 5, task 5).

Each reader's log-odds of "yes" are drawn at random; no model and no data are involved. Because the readers are invented, the
truth is known: the share of right answers that came from reading the finding, among the kept 70% minus among all.

1. Ten named readers, and what each measure says about them.
2. 1,600 readers with random habits: how often a change of more than three points points the wrong way.
3. Planning: the noise of the changes, and the largest net change a model could ever show.
4. Why hiding the finding on the same film does not settle the matter either.

  python scripts/endpoint_check.py         # writes results/sprint5/endpoint_check.json and prints the tables; under a minute
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from evaluation.pairs import keep_weight, pair_metrics, recalibrate
from src.utils.paths import RESULTS_DIR

COVERAGE, FINDINGS, SIDES = 0.7, 6, np.array([1, -1])          # column 0 = the film with the finding, column 1 = without
CLEAR = 0.03                                                    # a change of more than three points counts as a conclusion
# the share of a finding's films that is read, and how sure (log-odds) the answers given without reading can be
RECIPES = {"some films of each finding, other answers may be very sure": ((0, 0.25, 0.5, 0.75, 1), 4.0),
           "some films of each finding, other answers less sure": ((0, 0.25, 0.5, 0.75, 1), 1.5),
           "each finding always or never read": ((0, 1), 4.0),
           "every finding read on half of its films": ((0.5,), 4.0)}
SHOWN = ("both_correct", "both_correct_kept", "gain", "follow_share", "follow_share_kept", "follow_share_gain", "same_label_flips", "same_label_flips_kept",
         "net_follow", "net_follow_kept", "net_follow_gain", "error", "error_kept", "truth")


def readers(n: int, seed: int = 0) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """name -> (Z, finding, films that were read) for ``n`` pairs over six findings. d = how far apart the film with and without the finding look."""
    rng, finding = np.random.default_rng(seed), np.arange(n) % FINDINGS
    every, three = np.ones((n, 2), bool), np.repeat((finding < 3)[:, None], 2, 1)

    def reader(d: list[float], lean: list[float]) -> np.ndarray:
        d, lean = (np.array(v)[finding][:, None] for v in (d, lean))
        return lean + SIDES * d / 2 + rng.normal(size=(n, 2))

    def reads_half(default: float) -> tuple[np.ndarray, np.ndarray]:
        read = rng.random((n, 2)) < 0.5
        return np.where(read, 2.5 * SIDES + rng.normal(0, 0.5, (n, 2)), rng.normal(default, 0.3, (n, 2))), read

    def never_reads() -> np.ndarray:
        fixed = np.where(finding % 2, 0.6, -0.6)[:, None]
        return np.where(three, rng.choice([-3.0, 3.0], (n, 2)), fixed) + rng.normal(0, 0.1, (n, 2))

    leaning, plain, sees_three = reader([1.6] * 6, [-0.8] * 6), reader([1.6] * 6, [0.0] * 6), [1.6] * 3 + [0.0] * 3
    unsure = reader([2.6] * 3 + [0.0] * 3, [0.0] * 6)
    fairly, very = (reader(sees_three, [0.0] * 3 + [size, -size, size]) for size in (1.0, 2.5))
    (half, read), random, (half_unsure, read_unsure) = reads_half(-4.0), never_reads(), reads_half(-0.6)
    return {name: (Z, finding, seen) for name, Z, seen in (
        ("reads every film equally well", plain, every),
        ("same, but leans towards no", leaning, every),
        ("same, leaning, then recalibrated", recalibrate(leaning, leaning), every),
        ("sees 3 findings, unsure about 3", unsure, three),
        ("sees 3 findings, fairly sure of 3 from the question", fairly, three),
        ("sees 3 findings, very sure of 3 from the question", very, three),
        ("reads half the films, unsure no on the rest", half_unsure, read_unsure),
        ("reads half the films, very sure of no on the rest", half, read),
        ("reads half the films, recalibrated", recalibrate(half, half), read),
        ("never reads: random but sure for 3, one fixed answer for 3", random, ~every))}


def score(Z: np.ndarray, finding: np.ndarray, read: np.ndarray, coverage: float = COVERAGE) -> dict[str, float]:
    """pair_metrics plus the truth, which only an invented reader can tell."""
    right = np.c_[Z[:, 0] > 0, Z[:, 1] <= 0]
    kept = right * keep_weight(np.abs(Z).ravel(), coverage).reshape(-1, 2)
    return {**pair_metrics(Z, finding, coverage), "truth": float((kept * read).sum() / kept.sum() - (right & read).sum() / right.sum())}


def habits(rng: np.random.Generator, recipe: str) -> tuple[np.ndarray, ...]:
    """Per finding: share of films read, how far apart they then look, the lean, how sure the other answers are, and where those come from."""
    shares, surest = RECIPES[recipe]
    return rng.choice(shares, FINDINGS), rng.uniform(0.5, 4, FINDINGS), rng.normal(0, 0.7, FINDINGS), rng.uniform(0.2, surest, FINDINGS), rng.integers(0, 4, FINDINGS)


def films(rng: np.random.Generator, own: tuple[np.ndarray, ...], n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    finding = np.arange(n) % FINDINGS
    share, d, lean, sure, source = (v[finding][:, None] for v in own)
    read, person = rng.random((n, 2)) < share, np.repeat(rng.choice([-1.0, 1.0], (n, 1)), 2, 1)
    unread = np.select([source == 0, source == 1, source == 2], [-1.0, 1.0, rng.choice([-1.0, 1.0], (n, 2))], person)     # always no, always yes, at random, from age or sex
    return np.where(read, lean + SIDES * d / 2 + rng.normal(size=(n, 2)), sure * unread + rng.normal(0, 0.3, (n, 2))), finding, read


def conclusions(m: dict[str, float]) -> dict[str, int]:
    """+1: confidence prefers answers that come from reading. -1: the opposite. 0: no conclusion."""
    call = lambda change: int(change > CLEAR) - int(change < -CLEAR)  # noqa: E731
    return {rule: call(m[key]) for rule, key in (("gain", "gain"), ("follow share", "follow_share_gain"), ("net follow share", "net_follow_gain"))}


def judge(job: tuple[str, int], pairs: int = 6000) -> dict[str, dict[str, tuple[bool, bool]]]:
    """One random reader: raw or calibrated confidence -> measure -> (draws a conclusion, points the wrong way)."""
    recipe, seed = job
    rng = np.random.default_rng([list(RECIPES).index(recipe), seed])
    Z, finding, read = films(rng, habits(rng, recipe), pairs)
    out = {}
    for confidence, z in (("raw", Z), ("calibrated", recalibrate(Z, Z))):
        m = score(z, finding, read)
        if m["both_correct"] - m["both_wrong"] > 0.05:          # the protocol's stop rule leaves out a model that reads nothing
            out[confidence] = {rule: (c != 0, c * m["truth"] < 0 and abs(m["truth"]) > 0.01) for rule, c in conclusions(m).items()}
    return out


def noise(job: tuple[str, int], pairs: int = 400, repeats: int = 100) -> list[float]:
    """Standard error of the change in the follow share and in the net follow share, for one random reader."""
    recipe, seed = job
    rng = np.random.default_rng([9, list(RECIPES).index(recipe), seed])
    own = habits(rng, recipe)
    draws = [pair_metrics(*films(rng, own, pairs)[:2], COVERAGE) for _ in range(repeats)]
    return [float(np.std([d[k] for d in draws])) for k in ("follow_share_gain", "net_follow_gain")]


def largest_net_change(youden: list[float], coverage: float = COVERAGE) -> float:
    """If selection kept whole findings, the best-read first. ``youden``: sensitivity + specificity - 1 per finding, both taken as equal."""
    j = np.sort(youden)[::-1]
    right, keep = (1 + j) / 2, np.clip(coverage * len(j) - np.arange(len(j)), 0, 1)
    return float((keep * right * j).sum() / (keep * right).sum() - (right * j).sum() / right.sum())


def hide_the_finding(n: int = 400000, seed: int = 0) -> dict[str, float]:
    """A plain reader that uses the finding on EVERY film with it, and what happens when the finding is hidden on the same film."""
    rng = np.random.default_rng(seed)
    drop, rest = rng.normal(2, 0.5, n), rng.normal(size=n)      # log-odds that come from the finding, and from everything else in the film
    yes = drop + rest > 0
    z, changes = (drop + rest)[yes], rest[yes] <= 0
    p = 1 / (1 + np.exp(-z))
    return {"confidence_if_the_answer_changes": float(p[changes].mean()), "confidence_if_not": float(p[~changes].mean()),
            "correlation_of_log_odds_with_the_drop": float(np.corrcoef(z, drop[yes])[0, 1])}


def main() -> int:
    named = {name: {k: round(v, 4) for k, v in score(*reader).items() if k in SHOWN} for name, reader in readers(300000).items()}
    jobs = [(recipe, seed) for recipe in RECIPES for seed in range(400)]
    with ProcessPoolExecutor(6) as pool:
        judged, spread = list(pool.map(judge, jobs, chunksize=20)), np.array(list(pool.map(noise, jobs[::8], chunksize=5)))
    wrong = {}
    for confidence in ("raw", "calibrated"):
        for rule in conclusions(dict.fromkeys(SHOWN, 0.0)):
            cells = {recipe: [r[confidence][rule] for (name, _), r in zip(jobs, judged) if name == recipe and confidence in r] for recipe in RECIPES}
            wrong.setdefault(confidence, {})[rule] = {recipe: {"conclusions": sum(s for s, _ in v), "wrong_way": sum(w for _, w in v)} for recipe, v in cells.items()}
    result = {
        "status": "invented readers, not a result about any model", "coverage": COVERAGE, "readers": named,
        "random_readers": {"counts_as_a_conclusion": f"a change of more than {CLEAR} with 6000 pairs", "wrong_way": wrong},
        "standard_error_at_400_pairs": {k: {f"{q}%": round(float(np.percentile(spread[:, i], q)), 4) for q in (50, 95, 100)} for i, k in enumerate(("follow_share_gain", "net_follow_gain"))},
        "largest_net_change": [{"sensitivity_plus_specificity_minus_1": j, "change": round(largest_net_change(j), 3)}
                               for j in ([0.8] * 3 + [0.0] * 3, [0.7, 0.6, 0.5, 0.4, 0.3, 0.2], [0.6] * 3 + [0.3] * 3, [0.5] * 6)],
        "hiding_the_finding_on_the_same_film": {k: round(v, 3) for k, v in hide_the_finding().items()}}
    out = RESULTS_DIR / "sprint5" / "endpoint_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print("| invented reader | truth | gain | follow share | net follow share: all, kept (change) |\n|---|---|---|---|---|")
    for name, m in named.items():
        print(f"| {name} | {100 * m['truth']:+.1f} | {100 * m['gain']:+.1f} | {100 * m['follow_share_gain']:+.1f} | {m['net_follow']:.1%}, {m['net_follow_kept']:.1%} ({100 * m['net_follow_gain']:+.1f}) |")
    for confidence, rules in wrong.items():
        print(f"\n| measure, {confidence} confidence | " + " | ".join(RECIPES) + " | all |\n|" + "---|" * (len(RECIPES) + 2))
        for rule, cells in rules.items():
            said, bad = (sum(c[k] for c in cells.values()) for k in ("conclusions", "wrong_way"))
            print(f"| {rule} | " + " | ".join(f"{c['wrong_way']}/{c['conclusions']}" for c in cells.values()) + f" | {bad}/{said} = {bad / said:.1%} |")
    print(json.dumps({k: v for k, v in result.items() if k not in ("readers", "random_readers")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
