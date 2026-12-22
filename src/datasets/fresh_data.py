"""Turn fresh chest X-ray datasets into the project's yes/no abnormality questions (Sprint 4, task 6).

Works on adapter samples, so it runs on artificial fixtures now and on real data only in the
researcher's own authorized terminal. Nothing here prints identifiers.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from typing import Iterable

import numpy as np

from ..claim_extraction.abnormality_polarity import classify_question
from ..claim_extraction.claims import QuestionItem
from ..preprocessing.text import canonical_yes_no
from .schema import MedicalSample
from .splits import assert_no_official_test, grouped_partition

ABNORMALITY_CONTENT = {"presence", "abnormality", "attribute"}
AVERAGE_IMAGE_BYTES = {                          # published totals / published image counts
    "mimic_cxr_jpg": 612352535731 / 377110,      # about 1.6 MB per JPG
    "vindr_cxr": 205970857003 / 18000,           # about 11.4 MB per DICOM
}


def _group(s: MedicalSample) -> str:
    """Pseudonymous patient key (image key where the provider removed patient IDs)."""
    unit, key = ("patient", s.patient_id) if s.patient_id else ("image", s.image_id)
    return f"{unit}_" + hashlib.sha256(f"{s.dataset_name}:{key}".encode()).hexdigest()[:16]


def _item(s: MedicalSample, sample_id: str, question: str, answer: str, polarity: str, rule: str, matched: str | None, kind: str) -> QuestionItem:
    return QuestionItem(sample_id, s.dataset_name, s.split.value, "unassigned", _group(s), s.local_image_path, "CHEST", question, polarity,
                        rule, matched, answer, kind, None, "X-Ray")


def vqa_items(samples: Iterable[MedicalSample]) -> tuple[list[QuestionItem], dict[str, int]]:
    """Yes/no questions about ONE abnormality, by the frozen polarity rules; and why the others were dropped."""
    items, dropped = [], Counter()
    for s in samples:
        attributes = ((s.extra.get("template_arguments") or {}).get("attribute") or {})
        decision = classify_question(s.question or "")
        reason = ("not a yes/no question" if s.answer_type != "closed" else
                  "not about presence, abnormality or an attribute" if s.extra.get("content_type") not in ABNORMALITY_CONTENT else
                  "asks about several findings at once" if len(attributes) > 1 else
                  "polarity rules cannot decide" if not decision.polarity.usable else None)
        if reason:
            dropped[reason] += 1
        else:
            items.append(_item(s, s.sample_id, s.question, canonical_yes_no(s.reference_answer), decision.polarity.value, decision.rule,
                               decision.matched, s.extra["content_type"]))
    return items, dict(dropped)


def balance_by_finding(items: list[QuestionItem], seed: int) -> list[QuestionItem]:
    """As many "yes" as "no" questions about each finding, so the wording alone cannot predict the answer.

    Sprint 4 found SLAKE largely answerable without looking at the image; this removes the text half of that problem."""
    rng, by = np.random.default_rng(seed), defaultdict(lambda: {"yes": [], "no": []})
    for it in sorted(items, key=lambda i: i.item_id):
        by[(it.polarity, it.polarity_matched)][it.reference_answer].append(it)
    kept = []
    for answers in by.values():
        k = min(map(len, answers.values()))
        kept += [v[i] for v in answers.values() for i in rng.permutation(len(v))[:k]]
    return kept


def blind_error_rate(items: list[QuestionItem]) -> float:
    """Error of always giving each finding's commoner answer: 0.5 means the wording gives nothing away."""
    by = defaultdict(Counter)
    for it in items:
        by[(it.polarity, it.polarity_matched)][it.reference_answer] += 1
    return sum(min(c["yes"], c["no"]) for c in by.values()) / max(len(items), 1)


def vindr_items(samples: Iterable[MedicalSample], seed: int) -> tuple[list[QuestionItem], dict[str, int]]:
    """One "Is there <finding>?" question per image. A finding is present if a majority of readers boxed it and
    absent if none did; anything between is dropped. Each positive is matched with an image without that finding,
    so the wording of the question carries no hint about the answer."""
    rng, dropped, votes = np.random.default_rng(seed), Counter(), {}
    samples = sorted(samples, key=lambda s: s.sample_id)
    for s in samples:
        readers = defaultdict(set)
        for b in s.bounding_boxes or []:
            readers[b.label.strip().lower()].add(b.annotator_id)
        votes[s.sample_id] = {k: len(v) for k, v in readers.items() if k not in ("other lesion", "no finding")}
    majority = {s.sample_id: s.extra["n_readers"] // 2 + 1 for s in samples}
    positives = [(s, sorted(f for f, v in votes[s.sample_id].items() if v >= majority[s.sample_id])) for s in samples]
    positives = [(s, f[rng.integers(len(f))]) for s, f in positives if f]
    free = [s for s in samples if s.sample_id not in {p.sample_id for p, _ in positives}]
    rng.shuffle(free)
    items = []
    for s, finding in positives:
        match = next((n for n in free if votes[n.sample_id].get(finding, 0) == 0), None)
        if match is None:
            dropped["positive image without a matching negative"] += 1
            continue
        free.remove(match)
        for image, answer in ((s, "yes"), (match, "no")):
            items.append(_item(image, f"{image.sample_id}:{finding}", f"Is there {finding} in this chest X-ray?", answer, "yes_is_abnormal", "vindr_template", finding, "presence"))
    dropped["images not used"] = len(free)
    return items, dict(dropped)


def select_and_partition(items: list[QuestionItem], samples: Iterable[MedicalSample], fractions: dict[str, float], n_questions: int, per_patient: int,
                         seed: int) -> list[QuestionItem]:
    """At most ``per_patient`` questions per patient, whole patients per partition, no official test sample."""
    assert_no_official_test(list(samples))
    rng = np.random.default_rng(seed)
    by_group = defaultdict(list)
    for it in sorted(items, key=lambda i: i.item_id):
        by_group[it.case_group].append(it)
    groups = sorted(by_group)
    rng.shuffle(groups)
    chosen: list[QuestionItem] = []
    for g in groups:
        if len(chosen) >= n_questions:
            break
        take = by_group[g]
        chosen += [take[i] for i in rng.permutation(len(take))[:per_patient]]
    for name, members in grouped_partition(chosen, fractions, seed=seed, group_fn=lambda i: i.case_group).items():
        for it in members:
            it.partition = name
    seen = defaultdict(set)
    for it in chosen:
        seen[it.case_group].add(it.partition)
    if any(len(v) > 1 for v in seen.values()):
        raise RuntimeError("a patient straddles two partitions")
    return sorted(chosen, key=lambda i: i.item_id)
