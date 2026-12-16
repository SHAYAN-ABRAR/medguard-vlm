"""Statistical-protocol helpers for protocol v2 (Sprint 2, task 9). Nothing here runs a confirmatory test.

* Locked partitions: assignments are written once with a SHA-256 of their canonical
  JSON; loading checks the hash, so a partition cannot change silently.
* Paired cluster bootstrap of a difference between two methods scored on the same claims.
* Budget matching: two methods are compared at a fixed budget only when their mean cost
  per claim, in the stated unit, agrees within a tolerance. Equal call counts are not
  equal compute (pilot: equal calls, 32% more prompt tokens).
* Non-inferiority: the margin is read from a locked protocol, never passed ad hoc, so it
  cannot be chosen after the results are seen.
* Sample size: normal approximation from the standard error observed on development data.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy.stats import norm

from .bootstrap import group_index, percentile_ci, resample_groups


def _digest(obj: dict) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def lock(content: dict, path: Path) -> str:
    """Write ``content`` with its hash; refuses to overwrite an existing lock."""
    if path.exists():
        raise FileExistsError(f"{path} is locked already; create a new versioned file instead")
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = _digest(content)
    path.write_text(json.dumps({"sha256": digest, "content": content}, indent=2, sort_keys=True), encoding="utf-8")
    return digest


def load_locked(path: Path, expected_sha256: str | None = None) -> dict:
    """Load a lock file; raise if its content no longer matches its hash (or the expected hash)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    digest = _digest(data["content"])
    if digest != data["sha256"] or (expected_sha256 and digest != expected_sha256):
        raise ValueError(f"{path} changed after locking (hash mismatch); refusing to use it")
    return data["content"]


def paired_cluster_bootstrap(metric: Callable[[np.ndarray], float], groups: np.ndarray, n_rep: int = 2000,
                             seed: int = 0) -> dict[str, float]:
    """``metric(idx)`` returns the paired difference (method A minus B) on the claims ``idx``."""
    index = group_index(np.asarray(groups))
    rng = np.random.default_rng(seed)
    point = float(metric(np.arange(len(groups))))
    reps = np.array([metric(resample_groups(index, rng)) for _ in range(n_rep)])
    lo, hi = percentile_ci(reps)
    return {"estimate": point, "ci95_low": lo, "ci95_high": hi, "se": float(np.std(reps, ddof=1)), "n_rep": n_rep}


def budget_matched(cost_a: float, cost_b: float, tolerance: float = 0.05) -> bool:
    """True when two mean costs per claim (same unit) differ by at most ``tolerance`` (relative)."""
    return abs(cost_a - cost_b) <= tolerance * max(abs(cost_a), abs(cost_b), 1e-12)


def non_inferiority(ci95_high: float, protocol: dict) -> str:
    """Verdict for risk(new) - risk(reference), with the margin from a LOCKED protocol dict."""
    margin = protocol.get("non_inferiority_margin")
    if margin is None or not protocol.get("locked_before_data", False):
        raise ValueError("non-inferiority needs a margin fixed in a protocol locked before any confirmatory data")
    return "non-inferior" if ci95_high < float(margin) else "not shown"


def required_n(se_dev: float, n_dev: int, target_halfwidth: float | None = None, margin: float | None = None,
               power: float = 0.8, alpha: float = 0.05) -> int:
    """Claims needed, assuming SE scales as 1/sqrt(n).

    target_halfwidth: a 95% CI of +/- this width. margin: power to show non-inferiority
    when the true difference is 0 (one-sided test at alpha/2 with the CI's upper bound).
    """
    if (target_halfwidth is None) == (margin is None):
        raise ValueError("give exactly one of target_halfwidth or margin")
    z = norm.ppf(1 - alpha / 2)
    se_needed = target_halfwidth / z if target_halfwidth is not None else margin / (z + norm.ppf(power))
    return int(np.ceil(n_dev * (se_dev / se_needed) ** 2))
