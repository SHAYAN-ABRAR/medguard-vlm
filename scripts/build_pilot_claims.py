"""Build the pre-specified question pools for the false-positive-abnormality pilot.

* Research pilot: VQA-RAD official TRAIN split only, closed questions with a
  yes/no reference, abnormality polarity from rules on the question text only,
  case-grouped calibration / pilot_eval partitions (seeded hash).
* Pipeline test: a small SLAKE (English, X-ray, TRAIN split) pool - plumbing
  check only, never evidence (researcher decision 2026-12-16).

Outputs
  data/manifests/pilot_fp_question_pool_vqa_rad.jsonl          (git-ignored)
  data/manifests/pilot_fp_question_pool_slake_pipeline_test.jsonl
  docs/pilot/polarity_audit_vqa_rad_train.csv  question texts + rule decisions
      (VQA-RAD is CC0 public data; no images, no answers, no model outputs)
  docs/pilot/question_pool_summary.json        aggregate counts only

Usage
  python scripts/build_pilot_claims.py --experiment configs/experiments/pilot_fp_abnormality_claims.yaml
"""

from __future__ import annotations

import _bootstrap  # noqa: F401  (repo on sys.path, .env, telemetry off)

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

from src.claim_extraction.abnormality_polarity import RULES_VERSION, classify_question, normalize_question
from src.claim_extraction.claims import QuestionItem
from src.datasets.pipeline import processed_samples_path
from src.datasets.registry import get_dataset
from src.datasets.schema import MedicalSample, Split, read_jsonl
from src.datasets.splits import assert_no_official_test, group_by_image, grouped_partition
from src.preprocessing.text import canonical_yes_no
from src.utils.config import load_yaml
from src.utils.hashing import sha256_file
from src.utils.paths import DATA_DIR, REPO_ROOT

MANIFESTS = DATA_DIR / "manifests"
DOCS_PILOT = REPO_ROOT / "docs" / "pilot"


def closed_yes_no(s: MedicalSample) -> bool:
    return ((s.answer_type or "").strip().lower() == "closed"
            and canonical_yes_no(s.reference_answer or "") in ("yes", "no"))


def build_vqa_rad(cfg: dict) -> tuple[list[QuestionItem], dict, list[dict]]:
    data = cfg["data"]
    samples = [s for s in read_jsonl(processed_samples_path(get_dataset("vqa_rad")))
               if s.split == Split(data["official_split_used"])]
    assert_no_official_test(samples)
    pool = [s for s in samples if closed_yes_no(s)
            and (s.extra.get("image_organ_raw") or "").strip().upper() in set(data["organs"])]
    decisions = {s.sample_id: classify_question(s.question or "") for s in pool}
    usable = [s for s in pool if decisions[s.sample_id].polarity.usable]
    parts = grouped_partition(usable, data["partitions"]["fractions"], seed=int(data["partitions"]["seed"]),
                              group_fn=group_by_image)
    items = []
    for part, members in parts.items():
        for s in members:
            d = decisions[s.sample_id]
            items.append(QuestionItem(
                item_id=s.sample_id, dataset_name=s.dataset_name, official_split=s.split.value, partition=part,
                case_group=s.extra.get("case_group") or group_by_image(s), local_image_path=s.local_image_path,
                organ=(s.extra.get("image_organ_raw") or "").strip().upper() or None, question=s.question,
                polarity=d.polarity.value, polarity_rule=d.rule, polarity_matched=d.matched,
                reference_answer=canonical_yes_no(s.reference_answer), question_type=s.extra.get("question_type"),
                phrase_type=s.extra.get("phrase_type")))
    items.sort(key=lambda it: it.item_id)

    # leakage guard: no case group in both partitions
    g = {}
    for it in items:
        g.setdefault(it.case_group, set()).add(it.partition)
    straddling = [k for k, v in g.items() if len(v) > 1]
    if straddling:
        raise RuntimeError(f"{len(straddling)} case groups straddle partitions")

    # audit rows (unique normalised question text)
    audit: dict[str, dict] = {}
    for s in pool:
        q = normalize_question(s.question or "")
        d = decisions[s.sample_id]
        row = audit.setdefault(q, {"question_normalized": q, "polarity": d.polarity.value, "rule": d.rule,
                                   "matched": d.matched or "", "n_questions": 0, "organs": set()})
        row["n_questions"] += 1
        row["organs"].add((s.extra.get("image_organ_raw") or "").strip().upper())
    audit_rows = sorted(({**r, "organs": "|".join(sorted(r["organs"]))} for r in audit.values()),
                        key=lambda r: (r["polarity"], r["rule"], r["question_normalized"]))

    summary = {
        "dataset": "vqa_rad", "official_split_used": data["official_split_used"], "rules_version": RULES_VERSION,
        "n_train_questions": len(samples), "n_closed_yes_no": len(pool),
        "polarity_counts": dict(Counter(d.polarity.value for d in decisions.values())),
        "rule_counts": dict(Counter(f"{d.polarity.value}/{d.rule}" for d in decisions.values())),
        "n_usable": len(usable),
        "partitions": {p: {"n_questions": sum(1 for it in items if it.partition == p),
                           "n_case_groups": len({it.case_group for it in items if it.partition == p}),
                           "by_organ": dict(Counter(it.organ for it in items if it.partition == p)),
                           "by_polarity": dict(Counter(it.polarity for it in items if it.partition == p)),
                           "reference_abnormal": sum(it.reference_asserts_abnormality for it in items
                                                     if it.partition == p)}
                       for p in data["partitions"]["fractions"]},
        "case_groups_straddling_partitions": 0,
    }
    return items, summary, audit_rows


def build_slake_pipeline_test(cfg: dict) -> tuple[list[QuestionItem], dict]:
    pt = cfg["pipeline_test"]
    samples = [s for s in read_jsonl(processed_samples_path(get_dataset("slake")))
               if s.split == Split(pt["official_split_used"]) and s.task_type.value == "vqa"
               and s.extra.get("q_lang") == pt["filter"]["q_lang"] and s.modality == pt["filter"]["modality"]]
    assert_no_official_test(samples)
    cands = []
    for s in samples:
        if not closed_yes_no(s):
            continue
        d = classify_question(s.question or "")
        if d.polarity.usable:
            cands.append((s, d))
    rng = random.Random(int(pt["seed"]))
    rng.shuffle(cands)
    chosen = sorted(cands[: int(pt["n_questions"])], key=lambda t: t[0].sample_id)
    items = []
    for i, (s, d) in enumerate(chosen):
        items.append(QuestionItem(
            item_id=s.sample_id, dataset_name=s.dataset_name, official_split=s.split.value,
            partition="calibration" if i % 2 == 0 else "pilot_eval",
            case_group=f"slake_img:{s.extra.get('img_id')}", local_image_path=s.local_image_path,
            organ="CHEST", question=s.question, polarity=d.polarity.value, polarity_rule=d.rule,
            polarity_matched=d.matched, reference_answer=canonical_yes_no(s.reference_answer)))
    summary = {"dataset": "slake", "role": "pipeline_test_only", "n_candidates": len(cands), "n_items": len(items),
               "note": "partition assignment alternates by sorted id; image grouping NOT enforced (plumbing test)"}
    return items, summary


def write_items(items: list[QuestionItem], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it.to_dict(), ensure_ascii=False) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", default="configs/experiments/pilot_fp_abnormality_claims.yaml")
    args = ap.parse_args()
    cfg_path = REPO_ROOT / args.experiment
    cfg = load_yaml(cfg_path)
    if cfg["data"]["polarity_rules"]["rules_version"] != RULES_VERSION:
        raise SystemExit(f"rules version mismatch: config {cfg['data']['polarity_rules']['rules_version']} "
                         f"vs code {RULES_VERSION}")

    items, summary, audit_rows = build_vqa_rad(cfg)
    pool_path = MANIFESTS / "pilot_fp_question_pool_vqa_rad.jsonl"
    write_items(items, pool_path)
    DOCS_PILOT.mkdir(parents=True, exist_ok=True)
    with open(DOCS_PILOT / "polarity_audit_vqa_rad_train.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["polarity", "rule", "matched", "n_questions", "organs",
                                           "question_normalized"])
        w.writeheader()
        for r in audit_rows:
            w.writerow({k: r[k] for k in w.fieldnames})

    slake_items, slake_summary = build_slake_pipeline_test(cfg)
    slake_path = MANIFESTS / "pilot_fp_question_pool_slake_pipeline_test.jsonl"
    write_items(slake_items, slake_path)

    out = {"experiment_config": str(cfg_path.relative_to(REPO_ROOT)).replace("\\", "/"),
           "experiment_config_sha256": sha256_file(cfg_path),
           "vqa_rad": {**summary, "pool_sha256": sha256_file(pool_path)},
           "slake_pipeline_test": {**slake_summary, "pool_sha256": sha256_file(slake_path)}}
    with open(DOCS_PILOT / "question_pool_summary.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
