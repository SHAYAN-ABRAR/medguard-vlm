"""Run the pre-specified looks of the false-positive-abnormality pilot (local inference only).

For every question in the pool: look L1; if L1 asserts the abnormality (a
claim), also looks L2 and L3. Each look is one greedy call; answers, first-step
yes/no log-probabilities and measured cost are appended to
experiments/runs/<experiment_id>/looks.jsonl (git-ignored). Runs are resumable
(--resume <experiment_id>) and recorded in experiments/registry.csv.

Examples
  # pipeline test (SLAKE, never evidence)
  python scripts/run_baseline.py --pool slake_pipeline_test
  # research pilot (VQA-RAD train split: calibration + pilot_eval partitions)
  python scripts/run_baseline.py --pool vqa_rad
  # plumbing check without a GPU or weights
  python scripts/run_baseline.py --pool slake_pipeline_test --mock
"""

from __future__ import annotations

import _bootstrap  # noqa: F401  (repo on sys.path, .env, telemetry off)

import argparse
import json
import os
import sys
import time
from pathlib import Path

POOLS = {
    "vqa_rad": "data/manifests/pilot_fp_question_pool_vqa_rad.jsonl",
    "slake_pipeline_test": "data/manifests/pilot_fp_question_pool_slake_pipeline_test.jsonl",
}
IMAGE_ROOTS = {"vqa_rad": "data/raw/public/vqa_rad", "slake": "data/raw/public/slake"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", default="configs/experiments/pilot_fp_abnormality_claims.yaml")
    ap.add_argument("--pool", choices=sorted(POOLS), required=True)
    ap.add_argument("--partitions", nargs="+", default=["calibration", "pilot_eval"])
    ap.add_argument("--mock", action="store_true", help="MockVLM (no weights); phase=debug, never evidence")
    ap.add_argument("--resume", default=None, help="experiment_id to resume")
    ap.add_argument("--limit", type=int, default=None, help="debug: first N items only (run marked partial)")
    ap.add_argument("--allow-network", action="store_true",
                    help="do not force HF_HUB_OFFLINE=1 (weights must already be cached otherwise)")
    args = ap.parse_args()

    if not args.allow_network:
        os.environ["HF_HUB_OFFLINE"] = "1"   # local weights only; no hub calls during inference

    from src.adaptive_inference.looks import looks_from_config, run_look
    from src.claim_extraction.abnormality_polarity import RULES_VERSION
    from src.claim_extraction.claims import QuestionItem
    from src.preprocessing.images import load_image_rgb
    from src.utils.config import load_yaml
    from src.utils.hashing import sha256_file
    from src.utils.log import get_logger
    from src.utils.paths import REPO_ROOT
    from src.utils.seeding import seed_everything
    from src.utils.tracking import ExperimentTracker

    log = get_logger("run_baseline")
    cfg_path = REPO_ROOT / args.experiment
    cfg = load_yaml(cfg_path)
    if cfg["data"]["polarity_rules"]["rules_version"] != RULES_VERSION:
        log.error("rules version mismatch between config and code; refusing to run")
        return 2
    looks = looks_from_config(cfg)
    look_by_id = {l.look_id: l for l in looks}
    mcfg = cfg["model"]
    cands_cfg = mcfg.get("candidate_answers", ["yes", "no"])
    if not all(isinstance(c, str) for c in cands_cfg):
        log.error("model.candidate_answers must be strings (YAML 1.1 parses unquoted yes/no as booleans): %r",
                  cands_cfg)
        return 2
    pool_path = REPO_ROOT / POOLS[args.pool]
    if not pool_path.exists():
        log.error("question pool missing: run scripts/build_pilot_claims.py first")
        return 2
    with open(pool_path, encoding="utf-8") as fh:
        items = [QuestionItem.from_dict(json.loads(l)) for l in fh if l.strip()]
    items = [it for it in items if it.partition in set(args.partitions)]
    if any(it.official_split == "test" for it in items):
        log.error("official TEST split items in the pool; refusing (Phase C approval required)")
        return 2
    if args.limit:
        items = items[: args.limit]

    phase = "debug" if (args.mock or args.pool == "slake_pipeline_test") else cfg.get("phase", "pilot")
    name = f"{cfg['name']}__{args.pool}" + ("__mock" if args.mock else "")
    tracker = ExperimentTracker(
        name=name, phase=phase, resume_id=args.resume,
        config={"experiment": cfg, "experiment_config_path": args.experiment,
                "experiment_config_sha256": sha256_file(cfg_path),
                "protocol_sha256": sha256_file(REPO_ROOT / "docs" / "PILOT_PROTOCOL.md")
                if (REPO_ROOT / "docs" / "PILOT_PROTOCOL.md").exists() else None,
                "pool": args.pool, "pool_path": POOLS[args.pool], "pool_sha256": sha256_file(pool_path),
                "partitions": args.partitions, "rules_version": RULES_VERSION, "mock": args.mock,
                "limit": args.limit, "role": "pipeline_test_only" if args.pool == "slake_pipeline_test" else
                "research_pilot"},
        dataset=items[0].dataset_name if items else args.pool, split_used="train (official)",
        model="mock-vlm" if args.mock else mcfg["name"], model_revision=None if args.mock else mcfg["revision"],
        seed=0)

    with tracker:
        seed_everything(0)
        out_path = tracker.path("looks.jsonl")
        done = set()
        if out_path.exists():
            with open(out_path, encoding="utf-8") as fh:
                done = {json.loads(l)["item_id"] for l in fh if l.strip()}
            log.info("resuming: %d items already done", len(done))
        if args.mock:
            from src.models.mock import MockVLM
            model = MockVLM()
        else:
            from src.models.hf_vlm import HFVisionLanguageModel
            t0 = time.perf_counter()
            model = HFVisionLanguageModel(mcfg["hf_repo"], revision=mcfg["revision"], name=mcfg["name"],
                                          precision=mcfg.get("precision", "bf16"), local_files_only=True,
                                          attn_implementation=mcfg.get("attn_implementation", "sdpa"))
            tracker.log_metrics({"model_load_s": round(time.perf_counter() - t0, 2)})
        max_new = int(mcfg.get("max_new_tokens", 8))
        cands = mcfg.get("candidate_answers", ["yes", "no"])
        n_calls = n_claims = n_fail = 0
        t_start = time.perf_counter()
        with open(out_path, "a", encoding="utf-8") as fh:
            for i, it in enumerate(items):
                if it.item_id in done:
                    continue
                root = IMAGE_ROOTS["slake" if it.dataset_name.startswith("slake") else "vqa_rad"]
                try:
                    image = load_image_rgb(REPO_ROOT / root / it.local_image_path)
                    rec = {"item_id": it.item_id, "partition": it.partition, "polarity": it.polarity, "looks": {}}
                    l1 = run_look(model, image, it.question, look_by_id["L1"], max_new, cands)
                    rec["looks"]["L1"] = l1
                    n_calls += 1
                    if l1["answer"] == it.abnormal_answer:      # a claim: recheck looks
                        n_claims += 1
                        for lid in ("L2", "L3"):
                            rec["looks"][lid] = run_look(model, image, it.question, look_by_id[lid], max_new, cands)
                            n_calls += 1
                except Exception as exc:  # noqa: BLE001 - record and continue; failures are reported
                    n_fail += 1
                    tracker.log_failure(f"{it.item_id}: {type(exc).__name__}: {exc}")
                    log.warning("item %s failed: %s", it.item_id, type(exc).__name__)
                    continue
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                if (i + 1) % 25 == 0:
                    log.info("%d/%d items, %d claims, %d calls, %.1fs", i + 1, len(items), n_claims, n_calls,
                             time.perf_counter() - t_start)
        tracker.log_metrics({"n_items_requested": len(items), "n_items_new": len(items) - len(done) - n_fail,
                             "n_failed_items": n_fail, "n_new_calls": n_calls, "n_new_claims": n_claims,
                             "wall_time_s": round(time.perf_counter() - t_start, 2)})
        if args.limit:
            tracker.mark_partial(f"--limit {args.limit}")
        if n_fail:
            tracker.mark_partial(f"{n_fail} items failed")
        if not args.mock:
            model.unload()
    print(json.dumps({"experiment_id": tracker.experiment_id, "run_dir": str(tracker.run_dir),
                      "status": tracker.status, **{k: v for k, v in tracker.metrics.items()}}, indent=2))
    return 0 if tracker.status in {"completed", "partial"} else 1


if __name__ == "__main__":
    sys.exit(main())
