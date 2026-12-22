"""Does Sprint 3's gate result survive a control for question type and image size? (Post hoc.)

Sprint 3 asked whether the 4B's confidence improves the prediction of unsupported 2B claims
beyond the 2B's own confidence. This repeats that test with the same code, then again with
the question features (wording, body region, image size) in the base model.

Output: results/sprint4/sprint3_gate_recheck.json. Usage: python scripts/recheck_sprint3_gate.py
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from analyze_sprint4 import RUN_L2, questions
from evaluation.evidence_diversity import incremental_utility
from src.utils.config import load_yaml
from src.utils.paths import REPO_ROOT


def main() -> int:
    T, _ = questions(load_yaml(REPO_ROOT / "configs/sprint4/analysis_plan.yaml"), "int8", RUN_L2)      # int8 was Sprint 3's primary precision
    features = [f"f{i}" for i in range(T["F"].shape[1])]
    pools = {"exploration (VQA-RAD dev + SLAKE dev_a)": ("vqa_rad_dev", "slake_dev_a"), "replication (SLAKE dev_b)": ("slake_dev_b",),
             "VQA-RAD dev": ("vqa_rad_dev",), "SLAKE dev_a": ("slake_dev_a",)}

    def run(job: tuple) -> dict:
        name, base = job
        m = T["abn2"].astype(bool) & np.isin(T["pool"], pools[name])          # the 2B's abnormality claims
        X = {"z2": T["z2"][m], "z4": T["z4"][m], **{f: T["F"][m, i] for i, f in enumerate(features)}}
        r = incremental_utility(X, (~T["y"][m].astype(bool)).astype(float), T["group"][m], base, "z4", n_rep=1000, scale=True)
        return {"claims": r["n"], "unsupported": int((~T["y"][m].astype(bool)).sum()), "log_loss_reduction": [round(r["logloss_reduction"], 4), *(round(v, 4) for v in r["logloss_reduction_ci95"])],
                "auroc_without_4b": round(r["auroc_base"], 3), "auroc_with_4b": round(r["auroc_with_new"], 3)}

    jobs = [(p, b) for p in pools for b in (["z2"], ["z2", *features])]
    with ThreadPoolExecutor(8) as pool:
        out = pool.map(run, jobs)
    res = {}
    for (p, b), r in zip(jobs, out):
        res.setdefault(p, {})["beyond the 2B's confidence (as in Sprint 3)" if len(b) == 1 else "beyond the 2B's confidence and the question features"] = r
    (REPO_ROOT / "results/sprint4/sprint3_gate_recheck.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
