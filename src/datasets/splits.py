"""Deterministic grouped development splits and pilot-subset selection.

Official test splits are never used for development. Development partitions
are carved from the official TRAIN (or VALIDATION) split by hashing a group key
(e.g. image, case group or patient), so that no group straddles partitions.
"""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from typing import Callable

from .schema import MedicalSample, Split

GroupFn = Callable[[MedicalSample], str]


def group_by_image(s: MedicalSample) -> str:
    return s.extra.get("case_group") or s.local_image_path or s.image_id or s.sample_id


def group_by_patient_or_image(s: MedicalSample) -> str:
    return s.patient_id or group_by_image(s)


def _bucket(key: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest()
    return int(digest[:12], 16) / float(16 ** 12)


def grouped_partition(samples: list[MedicalSample], fractions: dict[str, float], seed: int,
                      group_fn: GroupFn = group_by_patient_or_image) -> dict[str, list[MedicalSample]]:
    """Assign whole groups to named partitions with the given fractions."""
    total = sum(fractions.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError("fractions must sum to 1")
    edges, acc = [], 0.0
    for name, frac in fractions.items():
        acc += frac
        edges.append((acc, name))
    out: dict[str, list[MedicalSample]] = defaultdict(list)
    for s in samples:
        u = _bucket(group_fn(s), seed)
        for edge, name in edges:
            if u < edge or edge == edges[-1][0]:
                out[name].append(s)
                break
    return {name: out.get(name, []) for name in fractions}


def assert_no_official_test(samples: list[MedicalSample]) -> None:
    """Guard: development/pilot code must never receive official test samples."""
    leaked = sum(1 for s in samples if s.split == Split.TEST)
    if leaked:
        raise RuntimeError(f"{leaked} official TEST samples passed to development code; "
                           "test-set use requires Phase C approval.")


def stratified_sample(samples: list[MedicalSample], n: int, seed: int,
                      key: Callable[[MedicalSample], str] = lambda s: s.reference_answer or "") -> list[MedicalSample]:
    """Seeded sample of size n, proportional across strata (e.g. yes/no answers)."""
    if n >= len(samples):
        return list(samples)
    strata: dict[str, list[MedicalSample]] = defaultdict(list)
    for s in sorted(samples, key=lambda x: x.sample_id):
        strata[key(s)].append(s)
    rng = random.Random(seed)
    chosen: list[MedicalSample] = []
    remaining = n
    keys = sorted(strata)
    for i, k in enumerate(keys):
        share = remaining if i == len(keys) - 1 else round(n * len(strata[k]) / len(samples))
        share = min(share, len(strata[k]), remaining)
        chosen.extend(rng.sample(strata[k], share))
        remaining -= share
    return sorted(chosen, key=lambda x: x.sample_id)
