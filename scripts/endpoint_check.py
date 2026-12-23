"""Which measure answers the research question? Both candidates on invented readers whose habits are known (Sprint 5, task 5).

Each reader's log-odds of "yes" are drawn from normal distributions; no model and no data are involved. The both-correct
gain is the endpoint proposed in the Sprint 5 brief; the change in the follow share is the recommended one.

  python scripts/endpoint_check.py         # writes results/sprint5/endpoint_check.json and prints a table
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

import json

import numpy as np

from evaluation.pairs import pair_metrics, recalibrate
from src.utils.paths import RESULTS_DIR

SHOWN = ("both_correct", "both_correct_kept", "gain", "follow_share", "follow_share_kept", "follow_share_gain", "error", "error_kept")


def readers(n: int, seed: int = 0) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """name -> (Z, finding) for ``n`` pairs over six findings. d = how far apart the film with and without the finding look."""
    rng, finding = np.random.default_rng(seed), np.arange(n) % 6

    def reader(d: list[float], lean: list[float]) -> np.ndarray:
        d, lean = (np.array(v)[finding][:, None] for v in (d, lean))
        return lean + np.array([1, -1]) * d / 2 + rng.normal(size=(n, 2))

    leaning = reader([1.6] * 6, [-0.8] * 6)
    sees_three = [1.6] * 3 + [0.0] * 3
    return {k: (Z, finding) for k, Z in {
        "reads every film equally well": reader([1.6] * 6, [0.0] * 6),
        "same, but leans towards no": leaning,
        "same, leaning, then recalibrated": recalibrate(leaning, leaning),
        "sees 3 findings, unsure about 3": reader([2.6] * 3 + [0.0] * 3, [0.0] * 6),
        "sees 3 findings, fairly sure of 3 from the question": reader(sees_three, [0.0] * 3 + [1.0, -1.0, 1.0]),
        "sees 3 findings, very sure of 3 from the question": reader(sees_three, [0.0] * 3 + [2.5, -2.5, 2.5]),
    }.items()}


def main() -> int:
    result = {name: {k: round(v, 4) for k, v in pair_metrics(Z, finding, 0.7).items() if k in SHOWN} for name, (Z, finding) in readers(300000).items()}
    out = RESULTS_DIR / "sprint5" / "endpoint_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"status": "invented readers, not a result about any model", "coverage": 0.7, "readers": result}, indent=2) + "\n", encoding="utf-8")
    print("| invented reader | both correct: all, kept (gain) | follow share: all, kept (change) | item error: all, kept |\n|---|---|---|---|")
    for name, m in result.items():
        print(f"| {name} | {m['both_correct']:.1%}, {m['both_correct_kept']:.1%} ({100 * m['gain']:+.1f}) | {m['follow_share']:.1%}, {m['follow_share_kept']:.1%} ({100 * m['follow_share_gain']:+.1f}) "
              f"| {m['error']:.1%}, {m['error_kept']:.1%} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
