"""End-to-end check of the Sprint 3 analysis on synthetic evidence (no models, no real data)."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_sprint3 as A  # noqa: E402


def _ev(op, score, **detail):
    return {"operation": op, "status": "ok", "score": score, "latency_s": 0.1, "wall_s": 0.12, "input_tokens": 400,
            "visual_tokens": 196, "output_tokens": 2, "peak_gpu_mb": 1000.0, "detail": detail}


def _write(runs: Path, rng: np.random.Generator) -> None:
    recs = {"r2": [], "r4": [], "rc": []}
    for i in range(150):
        abn = bool(rng.random() < 0.5)
        base = {"pool": "p", "repeat": 0, "item_id": f"x{i}", "case_group": f"g{i // 3}", "organ": "Lung", "modality": "X-Ray",
                "polarity": "yes_is_abnormal", "matched": "mass", "supported": abn}
        z2, z4 = (1.0 if abn else -1.0) + rng.normal(0, 1.5), (1.0 if abn else -1.0) + rng.normal(0, 1.5)
        l1 = lambda z: _ev("L1", z, answer="yes" if z > -0.3 else "no", lp_yes=-0.1, lp_no=-2.4)  # noqa: E731
        e2 = [l1(z2)]
        if z2 > -0.3:
            agree = 1.0 if rng.random() < 0.6 else 0.8
            e2 += [_ev("L2", z2 + rng.normal(0, .5)), _ev("L3", z2 + rng.normal(0, .5)),
                   _ev("semantic_entropy@T1", -0.3 * (1 - agree), claim_agreement=agree, clusters=["yes"] * 15)]
        m = (0.05 if abn else -0.05) + rng.normal(0, 0.05)
        pairs = {f"family:{f}": {"pos": 0.3, "neg": 0.3 - m, "margin": m} for f in ("negation", "normal_reference", "bare")}
        pairs["synonym:tumor"] = {"pos": 0.3, "neg": 0.3 - m, "margin": m + rng.normal(0, .02)}
        recs["r2"].append({**base, "claim": z2 > -0.3, "evidence": e2})
        recs["r4"].append({**base, "claim": z4 > -0.3, "evidence": [l1(z4)]})
        recs["rc"].append({**base, "evidence": [_ev("biomedclip", m, pairs=pairs)]})
    for run, rows in recs.items():
        (runs / run).mkdir(parents=True)
        (runs / run / "evidence_p.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        (runs / run / "metrics.json").write_text(json.dumps({"model_load_s": 1.0}), encoding="utf-8")


def test_analysis_runs_end_to_end_on_synthetic_evidence(tmp_path, monkeypatch):
    _write(tmp_path / "experiments" / "runs", np.random.default_rng(0))
    monkeypatch.setattr(A, "RUNS", tmp_path / "experiments" / "runs")
    monkeypatch.setattr(A, "REPO_ROOT", tmp_path)
    assert A.main(["--qwen2b", "r2", "--qwen4b", "r4", "--biomedclip", "rc", "--pools", "p", "--n-rep", "20", "--out", "t"]) == 0
    res = json.loads((tmp_path / "results/sprint3/t/analysis.json").read_text(encoding="utf-8"))
    r = res["pools"]["p"]
    assert set(r) == {"models", "configs", "complement", "confident", "biomedclip"}
    assert r["configs"]["metrics"]["E5.auroc"][0] > 0.6                 # informative synthetic sources are detected
    assert res["costs"]["calls_per_claim"]["E5"] == 3
    assert "| E7 fixed2 |" in (tmp_path / "results/sprint3/t/tables.md").read_text(encoding="utf-8")
