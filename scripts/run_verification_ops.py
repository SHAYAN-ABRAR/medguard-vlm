"""Sprint 2 development run: every verification operation on every claim of a DEVELOPMENT partition.

For each pool question of the partition, look L1 decides whether a claim exists (pilot
definition). For each claim the script runs: resolution rechecks L2 and L3; a VLM
region proposal, then the L1 question on a crop and on a masked copy of that region;
and sampled answers for semantic entropy at each temperature. One JSON line per
question goes to experiments/runs/<id>/evidence.jsonl (git-ignored, sample-level).

The pilot's evaluation partition is spent and is refused here. Default data: the
pilot's calibration partition of the VQA-RAD train split (development data).

Usage: python scripts/run_verification_ops.py [--limit N] [--n-samples 15] [--temperatures 1.0 0.7] [--mock]
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
import os
import time

POOL = "data/manifests/pilot_fp_question_pool_vqa_rad.jsonl"
IMAGE_ROOT = "data/raw/public/vqa_rad"
MODEL = {"name": "qwen3_vl_2b_instruct", "hf_repo": "Qwen/Qwen3-VL-2B-Instruct",
         "revision": "89644892e4d85e24eaac8bacfd4f463576704203"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--partition", default="calibration")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n-samples", type=int, default=15)
    ap.add_argument("--temperatures", type=float, nargs="+", default=[1.0, 0.7])
    ap.add_argument("--mock", action="store_true", help="mock model (plumbing only, never evidence)")
    args = ap.parse_args(argv)
    if args.partition != "calibration":
        print("refusing: only the calibration partition is development data (pilot_eval is spent)")
        return 2
    os.environ["HF_HUB_OFFLINE"] = "1"

    from src.adaptive_inference.looks import looks_from_config
    from src.claim_extraction.claims import QuestionItem
    from src.preprocessing.images import load_image_rgb
    from src.utils.config import load_yaml
    from src.utils.hashing import sha256_file
    from src.utils.paths import REPO_ROOT
    from src.utils.seeding import seed_everything
    from src.utils.tracking import ExperimentTracker
    from src.visual_verification import operations as ops

    looks = {l.look_id: l for l in looks_from_config(load_yaml(REPO_ROOT / "configs/experiments/pilot_fp_abnormality_claims.yaml"))}
    with open(REPO_ROOT / POOL, encoding="utf-8") as fh:
        items = [QuestionItem.from_dict(json.loads(l)) for l in fh if l.strip()]
    items = [it for it in items if it.partition == args.partition and it.official_split == "train"]
    items = items[: args.limit] if args.limit else items

    tracker = ExperimentTracker(
        name="sprint2_verification_ops__vqa_rad_dev" + ("__mock" if args.mock else ""),
        phase="debug" if args.mock else "development",
        config={"pool": POOL, "pool_sha256": sha256_file(REPO_ROOT / POOL), "partition": args.partition,
                "n_samples": args.n_samples, "temperatures": args.temperatures, "model": MODEL,
                "region_prompt": ops.REGION_PROMPT, "crop_margin": 0.15, "mask_fill": [0, 0, 0],
                "role": "development feasibility; not evidence for any confirmatory claim"},
        dataset="vqa_rad", split_used="train (official), calibration partition", model="mock-vlm" if args.mock
        else MODEL["name"], model_revision=None if args.mock else MODEL["revision"], seed=0)
    with tracker:
        seed_everything(0)
        t0 = time.perf_counter()
        if args.mock:
            from src.models.mock import MockVLM
            model = MockVLM()
        else:
            from src.models.hf_vlm import HFVisionLanguageModel
            model = HFVisionLanguageModel(MODEL["hf_repo"], revision=MODEL["revision"], name=MODEL["name"],
                                          local_files_only=True)
        tracker.log_metrics({"model_load_s": round(time.perf_counter() - t0, 2)})
        n_claims = 0
        with open(tracker.path("evidence.jsonl"), "w", encoding="utf-8") as fh:
            for i, it in enumerate(items):
                image = load_image_rgb(REPO_ROOT / IMAGE_ROOT / it.local_image_path)
                l1 = ops.vlm_look(model, image, it.question, it.polarity, looks["L1"])
                ev = [l1]
                claim = l1.status == "ok" and l1.detail["answer"] == it.abnormal_answer
                if claim:
                    n_claims += 1
                    ev += [ops.vlm_look(model, image, it.question, it.polarity, looks[k]) for k in ("L2", "L3")]
                    box, region = ops.propose_region(model, image, it.question)
                    ev += [region,
                           ops.vlm_look(model, image, it.question, it.polarity, looks["L1"], "crop", ops.crop(box)),
                           ops.vlm_look(model, image, it.question, it.polarity, looks["L1"], "mask", ops.mask(box))]
                    ev += [ops.semantic_entropy(model, image, it.question, it.polarity, looks["L1"], n=args.n_samples,
                                                temperature=t, seed=1000 + i) for t in args.temperatures]
                fh.write(json.dumps({"item_id": it.item_id, "case_group": it.case_group, "organ": it.organ,
                                     "polarity": it.polarity, "claim": claim, "supported": it.reference_asserts_abnormality,
                                     "call_index_start": i, "evidence": [e.to_dict() for e in ev]},
                                    ensure_ascii=False) + "\n")
                if (i + 1) % 25 == 0:
                    print(f"{i + 1}/{len(items)} questions, {n_claims} claims, {time.perf_counter() - t0:.0f}s", flush=True)
        tracker.log_metrics({"n_questions": len(items), "n_claims": n_claims,
                             "wall_time_s": round(time.perf_counter() - t0, 1)})
    print(f"done: {tracker.experiment_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
