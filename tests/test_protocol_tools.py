"""Protocol-v2 helpers: locks detect edits, bootstrap is paired, margins must be pre-locked, sample sizes scale."""

from __future__ import annotations

import json

import numpy as np
import pytest

from evaluation.protocol_tools import (
    budget_matched, load_locked, lock, non_inferiority, paired_cluster_bootstrap, required_n,
)


def test_lock_round_trip_and_tamper_detection(tmp_path):
    p = tmp_path / "partitions_v2.json"
    digest = lock({"g1": "calibration", "g2": "evaluation"}, p)
    assert load_locked(p, digest) == {"g1": "calibration", "g2": "evaluation"}
    with pytest.raises(FileExistsError):
        lock({"g1": "evaluation"}, p)
    data = json.loads(p.read_text(encoding="utf-8"))
    data["content"]["g1"] = "evaluation"
    p.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        load_locked(p)


def test_paired_bootstrap_of_identical_methods_is_exactly_zero():
    groups = np.repeat(np.arange(20), 3)
    out = paired_cluster_bootstrap(lambda idx: 0.0 * len(idx), groups, n_rep=200)
    assert out["estimate"] == out["ci95_low"] == out["ci95_high"] == 0.0
    diff = np.where(np.arange(60) % 2 == 0, 1.0, 0.0)
    out = paired_cluster_bootstrap(lambda idx: float(diff[idx].mean()), groups, n_rep=500, seed=1)
    assert out["ci95_low"] <= out["estimate"] <= out["ci95_high"]


def test_budget_matching_and_locked_margins():
    assert budget_matched(1.00, 1.04) and not budget_matched(0.53, 0.66)   # pilot C vs B latency: not matched
    with pytest.raises(ValueError):
        non_inferiority(0.01, {"non_inferiority_margin": 0.03})               # not locked before data
    locked = {"non_inferiority_margin": 0.03, "locked_before_data": True}
    assert non_inferiority(0.02, locked) == "non-inferior" and non_inferiority(0.04, locked) == "not shown"


def test_required_n_scales_with_inverse_square_of_precision():
    # pilot-like: SE 0.021 at n=182 gives a 95% half-width of ~0.041; halving it needs ~4x the claims
    n_half = required_n(0.021, 182, target_halfwidth=0.0206)
    assert 700 <= n_half <= 760
    assert required_n(0.021, 182, margin=0.03) > required_n(0.021, 182, margin=0.05)
    with pytest.raises(ValueError):
        required_n(0.02, 100)
