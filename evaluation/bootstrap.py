"""Cluster bootstrap helpers.

Groups (e.g. case groups / images / patients) are resampled with replacement
and every member of a drawn group is included, so within-group dependence
(several questions about one image) is respected.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np


def group_index(groups: np.ndarray) -> list[np.ndarray]:
    members: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(groups.tolist()):
        members[g].append(i)
    return [np.asarray(members[g], dtype=int) for g in sorted(members)]


def resample_groups(index: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    if not index:
        return np.zeros(0, dtype=int)
    draw = rng.integers(0, len(index), size=len(index))
    return np.concatenate([index[d] for d in draw])


def percentile_ci(values: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan")
    lo = (1 - level) / 2
    return float(np.quantile(v, lo)), float(np.quantile(v, 1 - lo))
