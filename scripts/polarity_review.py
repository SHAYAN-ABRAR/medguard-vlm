"""Researcher review of the pilot's question-polarity rules (VQA-RAD train split; CC0 question text only).

export     writes a review sheet: a seeded, stratified sample of polarity decisions (all
           no_is_abnormal, a sample of yes_is_abnormal, excluded and unclassified questions)
           with empty reviewer columns. Open it in a spreadsheet and fill `reviewer_polarity`
           with yes_is_abnormal, no_is_abnormal or exclude.
summarize  reads the filled sheet and reports agreement with the rules, overall and per
           stratum, with Wilson 95% intervals.

The completed pilot is never changed: a disagreement can only feed a separately
labelled sensitivity analysis.

Usage: python scripts/polarity_review.py export | summarize [--sheet PATH]
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import csv
import json
import random
from pathlib import Path

from scipy.stats import binomtest

AUDIT = Path("docs/pilot/polarity_audit_vqa_rad_train.csv")
SHEET = Path("docs/pilot/polarity_review_sheet.csv")
SAMPLE = {"no_is_abnormal": None, "yes_is_abnormal": 60, "excluded": 25, "unclassified": 15}  # None = all
CHOICES = {"yes_is_abnormal", "no_is_abnormal", "exclude"}
SEED = 20261216


def export(audit: Path = AUDIT, sheet: Path = SHEET, seed: int = SEED) -> int:
    rows = list(csv.DictReader(audit.open(encoding="utf-8")))
    rng = random.Random(seed)
    picked = []
    for stratum, k in SAMPLE.items():
        pool = [r for r in rows if r["polarity"] == stratum]
        picked += pool if k is None or k >= len(pool) else rng.sample(pool, k)
    rng.shuffle(picked)  # the reviewer should not see the rule's answer grouped by stratum
    sheet.parent.mkdir(parents=True, exist_ok=True)
    with sheet.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["review_id", "question", "organs", "n_questions", "rule_polarity", "rule", "matched",
                    "reviewer_polarity", "reviewer_note"])
        for i, r in enumerate(picked, 1):
            w.writerow([f"R{i:03d}", r["question_normalized"], r["organs"], r["n_questions"], r["polarity"],
                        r["rule"], r["matched"], "", ""])
    return len(picked)


def _wilson(k: int, n: int) -> list[float] | None:
    if n == 0:
        return None
    ci = binomtest(k, n).proportion_ci(method="wilson")
    return [round(ci.low, 3), round(ci.high, 3)]


def summarize(sheet: Path = SHEET) -> dict:
    rows = list(csv.DictReader(sheet.open(encoding="utf-8")))
    done = [r for r in rows if r["reviewer_polarity"].strip()]
    bad = [r["review_id"] for r in done if r["reviewer_polarity"].strip() not in CHOICES]
    if bad:
        raise ValueError(f"reviewer_polarity must be one of {sorted(CHOICES)}; fix rows {bad[:10]}")
    out: dict = {"n_rows": len(rows), "n_reviewed": len(done), "strata": {}}
    for stratum in sorted({r["rule_polarity"] for r in rows}):
        sub = [r for r in done if r["rule_polarity"] == stratum]
        rule = {"excluded": "exclude", "unclassified": "exclude"}.get(stratum, stratum)
        disagree = sum(r["reviewer_polarity"].strip() != rule for r in sub)
        out["strata"][stratum] = {"n_reviewed": len(sub), "n_disagree": disagree,
                                  "disagreement_rate": round(disagree / len(sub), 3) if sub else None,
                                  "wilson95": _wilson(disagree, len(sub))}
    used = [r for r in done if r["rule_polarity"] in ("yes_is_abnormal", "no_is_abnormal")]
    out["used_in_pilot_disagreeing_ids"] = [r["review_id"] for r in used
                                            if r["reviewer_polarity"].strip() != r["rule_polarity"]]
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["export", "summarize"])
    ap.add_argument("--sheet", default=str(SHEET))
    args = ap.parse_args(argv)
    if args.command == "export":
        print(f"wrote {export(sheet=Path(args.sheet))} rows to {args.sheet}")
    else:
        print(json.dumps(summarize(Path(args.sheet)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
