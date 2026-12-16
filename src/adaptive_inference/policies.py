"""Claim-scoring methods compared in the false-positive-abnormality pilot.

All methods output an estimated probability that each claim is supported and
the number of inference calls they consume. They differ only in which looks
they request:

* B0_unfiltered            - constant score = calibration base rate (no selection), 1 call/claim
* A_calibrated_confidence  - P1(z1), 1 call/claim
* B_fixed_second_look      - P2(mean(z1, z2)) for every claim, 2 calls/claim
* C_adaptive_recheck       - L1 for all; the floor(n/2) claims with the highest
                             binary entropy of P1(z1) get L2+L3 and are scored
                             P3(mean(z1, z2, z3)); n + 2*floor(n/2) calls
* R_random_recheck         - as C but the rechecked half is drawn at random (control)
* F_full_recheck           - P3(mean(z1, z2, z3)) for every claim, 3 calls/claim

Calibrators are fitted on calibration-partition claims only (``fit_maps``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..calibration.platt import PlattScaler

METHODS = ["B0_unfiltered", "A_calibrated_confidence", "B_fixed_second_look", "C_adaptive_recheck",
           "R_random_recheck", "F_full_recheck"]
SENSITIVITY_METHODS = ["C_adaptive_recheck_policy_aware"]


@dataclass
class ClaimArrays:
    """Column view of a set of claims (one row per claim)."""
    item_ids: np.ndarray
    groups: np.ndarray
    z1: np.ndarray
    z2: np.ndarray
    z3: np.ndarray
    errors: np.ndarray                     # 1 = unsupported
    tie: np.ndarray                        # deterministic tie-break keys in [0, 1)
    cost: dict[str, np.ndarray] = field(default_factory=dict)   # "<look>:<metric>" -> per-claim values

    def __len__(self) -> int:
        return int(self.z1.size)

    def take(self, idx: np.ndarray) -> "ClaimArrays":
        return ClaimArrays(self.item_ids[idx], self.groups[idx], self.z1[idx], self.z2[idx], self.z3[idx],
                           self.errors[idx], self.tie[idx], {k: v[idx] for k, v in self.cost.items()})

    @property
    def supported(self) -> np.ndarray:
        return 1 - self.errors

    @property
    def m12(self) -> np.ndarray:
        return (self.z1 + self.z2) / 2.0

    @property
    def m123(self) -> np.ndarray:
        return (self.z1 + self.z2 + self.z3) / 3.0


def binary_entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def recheck_selection(s1: np.ndarray, tie: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k claims with the highest entropy of s1 (ties: tie key)."""
    h = binary_entropy(s1)
    order = np.lexsort((tie, -h))          # primary: -h ascending (= h descending); secondary: tie
    return order[:k]


def fit_maps(cal: ClaimArrays) -> dict[str, PlattScaler]:
    y = cal.supported
    prior = float(np.clip((y.sum() + 1.0) / (y.size + 2.0), 1e-6, 1 - 1e-6))   # smoothed base rate
    maps = {
        "P0": PlattScaler(a=0.0, b=float(np.log(prior / (1 - prior))), n_fit=int(y.size), converged=True),
        "P1": PlattScaler().fit(cal.z1, y),
        "P2": PlattScaler().fit(cal.m12, y),
        "P3": PlattScaler().fit(cal.m123, y),
    }
    # policy-aware sensitivity maps: refit on the calibration claims the policy keeps vs rechecks
    k = len(cal) // 2
    if k >= 2 and len(cal) - k >= 2:
        sel = recheck_selection(maps["P1"].predict(cal.z1), cal.tie, k)
        mask = np.zeros(len(cal), dtype=bool)
        mask[sel] = True
        maps["P1_kept"] = PlattScaler().fit(cal.z1[~mask], y[~mask])
        maps["P3_rechecked"] = PlattScaler().fit(cal.m123[mask], y[mask])
    return maps


@dataclass
class MethodOutput:
    scores: np.ndarray | list[np.ndarray]      # list for R (one array per random allocation)
    calls: float                               # total inference calls
    looks_used: np.ndarray                     # (n, 3) boolean: which looks each claim used (mean for R)


def score_methods(ev: ClaimArrays, maps: dict[str, PlattScaler], rng: np.random.Generator | None = None,
                  n_random: int = 0, include_sensitivity: bool = True) -> dict[str, MethodOutput]:
    n = len(ev)
    k = n // 2
    s1 = maps["P1"].predict(ev.z1)
    s2 = maps["P2"].predict(ev.m12)
    s3 = maps["P3"].predict(ev.m123)
    one = np.zeros((n, 3), dtype=bool)
    one[:, 0] = True
    two = one.copy()
    two[:, 1] = True
    three = np.ones((n, 3), dtype=bool)

    out: dict[str, MethodOutput] = {
        # constant score = calibration base rate: no selection signal (all ties)
        "B0_unfiltered": MethodOutput(maps["P0"].predict(np.zeros(n)), float(n), one),
        "A_calibrated_confidence": MethodOutput(s1, float(n), one),
        "B_fixed_second_look": MethodOutput(s2, float(2 * n), two),
        "F_full_recheck": MethodOutput(s3, float(3 * n), three),
    }
    sel = recheck_selection(s1, ev.tie, k)
    c = s1.copy()
    c[sel] = s3[sel]
    used = one.copy()
    used[sel, 1:] = True
    out["C_adaptive_recheck"] = MethodOutput(c, float(n + 2 * k), used)

    if include_sensitivity and "P1_kept" in maps:
        cpa = maps["P1_kept"].predict(ev.z1)
        cpa[sel] = maps["P3_rechecked"].predict(ev.m123[sel])
        out["C_adaptive_recheck_policy_aware"] = MethodOutput(cpa, float(n + 2 * k), used.copy())

    if n_random > 0:
        if rng is None:
            raise ValueError("rng required for random allocations")
        allocs, used_r = [], np.zeros((n, 3), dtype=float)
        for _ in range(n_random):
            pick = rng.choice(n, size=k, replace=False) if k > 0 else np.zeros(0, dtype=int)
            r = s1.copy()
            r[pick] = s3[pick]
            allocs.append(r)
            u = one.astype(float)
            u[pick, 1:] = 1.0
            used_r += u
        out["R_random_recheck"] = MethodOutput(allocs, float(n + 2 * k), used_r / n_random)
    return out
