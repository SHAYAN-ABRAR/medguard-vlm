"""Build the Sprint 3 SLAKE development pool (exploratory development data only).

SLAKE English, official TRAIN and VALIDATION splits only (the official test split is
never read). Closed questions with a yes/no reference whose abnormality polarity the
frozen pilot rules can decide. SLAKE has no patient identifiers, and adjacent CT/MRI
slices of one patient can look alike, so images are grouped by union-find over
near-duplicate pairs (pHash <= 4 bits, the validator's threshold). Whole groups go to
two partitions: dev_a (exploration) and dev_b (held back for one internal replication).
Both are development data; neither may later be presented as confirmatory evaluation.

Outputs: data/manifests/sprint3_question_pool_slake_dev.jsonl  (git-ignored; never overwritten)
         docs/sprint3/slake_dev_pool_summary.json           (aggregate counts and the pool SHA-256)
Usage:   python scripts/build_slake_dev_pool.py
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

import json
from collections import Counter

from build_pilot_claims import closed_yes_no, write_items
from src.claim_extraction.abnormality_polarity import RULES_VERSION, classify_question
from src.claim_extraction.claims import QuestionItem
from src.datasets.pipeline import processed_samples_path
from src.datasets.registry import get_dataset
from src.datasets.schema import Split, read_jsonl
from src.datasets.splits import assert_no_official_test, grouped_partition
from src.datasets.validation import near_duplicate_pairs
from src.preprocessing.images import perceptual_hash
from src.preprocessing.text import canonical_yes_no
from src.utils.hashing import sha256_file
from src.utils.paths import DATA_DIR, REPO_ROOT

SEED, PHASH_BITS, FRACTIONS = 20261217, 4, {"dev_a": 0.5, "dev_b": 0.5}
OUT = DATA_DIR / "manifests" / "sprint3_question_pool_slake_dev.jsonl"
SUMMARY = REPO_ROOT / "docs" / "sprint3" / "slake_dev_pool_summary.json"


def image_groups(hashes: dict[str, str], bits: int = PHASH_BITS) -> dict[str, str]:
    """Union-find over near-duplicate images: image path -> group id (a member path)."""
    paths = sorted(hashes)
    parent = list(range(len(paths)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j, _ in near_duplicate_pairs([hashes[p] for p in paths], bits):
        parent[find(i)] = find(j)
    return {p: "slake_grp:" + paths[find(k)] for k, p in enumerate(paths)}


def main() -> int:
    if OUT.exists():
        print(f"refusing to overwrite the locked development pool {OUT}")
        return 2
    spec = get_dataset("slake")
    samples = [s for s in read_jsonl(processed_samples_path(spec))
               if s.split in (Split.TRAIN, Split.VALIDATION) and s.task_type.value == "vqa"
               and s.extra.get("q_lang") == "en"]
    assert_no_official_test(samples)
    hashes = {p: perceptual_hash(spec.raw_dir / p) for p in {s.local_image_path for s in samples}}
    if any(h is None for h in hashes.values()):
        raise RuntimeError("an image could not be hashed; refusing to group without it")
    groups = image_groups(hashes)
    pool = [s for s in samples if closed_yes_no(s)]
    decisions = {s.sample_id: classify_question(s.question or "") for s in pool}
    usable = [s for s in pool if decisions[s.sample_id].polarity.usable]
    parts = grouped_partition(usable, FRACTIONS, seed=SEED, group_fn=lambda s: groups[s.local_image_path])
    items = []
    for part, members in parts.items():
        for s in members:
            d = decisions[s.sample_id]
            items.append(QuestionItem(
                item_id=s.sample_id, dataset_name="slake", official_split=s.split.value, partition=part,
                case_group=groups[s.local_image_path], local_image_path=s.local_image_path,
                organ=s.anatomical_region, question=s.question, polarity=d.polarity.value, polarity_rule=d.rule,
                polarity_matched=d.matched, reference_answer=canonical_yes_no(s.reference_answer),
                question_type=s.extra.get("content_type"), modality=s.modality))
    items.sort(key=lambda it: it.item_id)
    straddling = {g for g in {it.case_group for it in items}
                  if len({it.partition for it in items if it.case_group == g}) > 1}
    if straddling:
        raise RuntimeError(f"{len(straddling)} image groups straddle partitions")
    write_items(items, OUT)

    sizes = Counter(groups.values())
    summary = {
        "dataset": "slake", "designation": "development (Sprint 3, exploratory); never confirmatory",
        "official_splits_used": ["train", "validation"], "official_test_split": "not read",
        "language": "en", "rules_version": RULES_VERSION, "seed": SEED, "phash_group_bits": PHASH_BITS,
        "n_questions_en": len(samples), "n_images": len(hashes), "n_image_groups": len(sizes),
        "largest_group_images": max(sizes.values()), "groups_with_2plus_images": sum(v > 1 for v in sizes.values()),
        "n_closed_yes_no": len(pool), "polarity_counts": dict(Counter(d.polarity.value for d in decisions.values())),
        "n_usable": len(usable),
        "partitions": {p: {"n_questions": sum(it.partition == p for it in items),
                           "n_groups": len({it.case_group for it in items if it.partition == p}),
                           "n_images": len({it.local_image_path for it in items if it.partition == p}),
                           "by_modality": dict(Counter(it.modality for it in items if it.partition == p)),
                           "by_polarity": dict(Counter(it.polarity for it in items if it.partition == p)),
                           "by_content_type": dict(Counter(it.question_type for it in items if it.partition == p)),
                           "reference_abnormal": sum(it.reference_asserts_abnormality for it in items
                                                     if it.partition == p)}
                       for p in FRACTIONS},
        "groups_straddling_partitions": 0, "pool_file": OUT.relative_to(REPO_ROOT).as_posix(),
        "pool_sha256": sha256_file(OUT),
    }
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
