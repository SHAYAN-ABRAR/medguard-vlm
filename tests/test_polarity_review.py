"""Polarity review sheet: deterministic export and correct agreement counting."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import polarity_review as pr  # noqa: E402


def _audit(path: Path) -> Path:
    rows = ([("no_is_abnormal", f"is organ {i} normal") for i in range(5)]
            + [("yes_is_abnormal", f"is there finding {i}") for i in range(80)]
            + [("excluded", f"is this a ct {i}") for i in range(30)] + [("unclassified", "is x present")])
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["polarity", "rule", "matched", "n_questions", "organs", "question_normalized"])
        w.writerows([(p, "r", "m", 1, "CHEST", q) for p, q in rows])
    return path


def test_export_is_deterministic_and_keeps_every_no_is_abnormal(tmp_path):
    audit = _audit(tmp_path / "audit.csv")
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    assert pr.export(audit, a) == pr.export(audit, b) == 5 + 60 + 25 + 1
    assert a.read_text(encoding="utf-8") == b.read_text(encoding="utf-8")
    rows = list(csv.DictReader(a.open(encoding="utf-8")))
    assert sum(r["rule_polarity"] == "no_is_abnormal" for r in rows) == 5
    assert all(r["reviewer_polarity"] == "" for r in rows)


def test_summarize_counts_disagreement_and_rejects_bad_values(tmp_path):
    sheet = tmp_path / "s.csv"
    pr.export(_audit(tmp_path / "audit.csv"), sheet)
    rows = list(csv.DictReader(sheet.open(encoding="utf-8")))
    yes = [r for r in rows if r["rule_polarity"] == "yes_is_abnormal"][:4]
    for r, verdict in zip(yes, ["yes_is_abnormal", "yes_is_abnormal", "no_is_abnormal", "exclude"]):
        r["reviewer_polarity"] = verdict
    exc = next(r for r in rows if r["rule_polarity"] == "excluded")
    exc["reviewer_polarity"] = "exclude"
    with sheet.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    s = pr.summarize(sheet)
    assert s["n_reviewed"] == 5
    assert s["strata"]["yes_is_abnormal"]["n_disagree"] == 2 and s["strata"]["excluded"]["n_disagree"] == 0
    assert len(s["used_in_pilot_disagreeing_ids"]) == 2
    rows[0]["reviewer_polarity"] = "maybe"
    with sheet.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    try:
        pr.summarize(sheet)
        raise AssertionError("invalid verdict accepted")
    except ValueError:
        pass
