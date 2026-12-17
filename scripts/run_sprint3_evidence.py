"""Sprint 3 development runs: one evidence source over one or more development pools.

Sources
  qwen2b      Qwen3-VL-2B bf16 (primary). L1 on every question; on its claims also L2, L3 and
              15-sample semantic entropy at T=1.0 (seed 1000 + question index, as in Sprint 2).
  qwen4b      Qwen3-VL-4B, --precision int8 or nf4 (bf16 weights exceed 8 GB VRAM). L1 on every question.
  biomedclip  BiomedCLIP margin on every question (configs/sprint3/biomedclip_prompts.yaml).
Pools: vqa_rad_dev (the pilot's calibration partition), slake_dev_a, slake_dev_b. The spent
pilot_eval partition and every official test split are refused.
Output: experiments/runs/<id>/evidence_<pool>.jsonl (git-ignored, sample-level) plus aggregate
run metrics (cold load time, RAM, VRAM, failures) in the tracker.

Usage: python scripts/run_sprint3_evidence.py --source qwen4b --precision nf4 --pools vqa_rad_dev [--limit 40 --repeat 2]
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
import os
import time
from collections import Counter

POOLS = {"vqa_rad_dev": ("data/manifests/pilot_fp_question_pool_vqa_rad.jsonl", "calibration", "vqa_rad"),
         "slake_dev_a": ("data/manifests/sprint3_question_pool_slake_dev.jsonl", "dev_a", "slake"),
         "slake_dev_b": ("data/manifests/sprint3_question_pool_slake_dev.jsonl", "dev_b", "slake")}
VLMS = {"qwen2b": ("qwen3_vl_2b_instruct", "Qwen/Qwen3-VL-2B-Instruct", "89644892e4d85e24eaac8bacfd4f463576704203"),
        "qwen4b": ("qwen3_vl_4b_instruct", "Qwen/Qwen3-VL-4B-Instruct", "ebb281ec70b05090aa6165b016eac8ec08e71b17")}
PROMPTS = "configs/sprint3/biomedclip_prompts.yaml"
SE_T, SE_N = 1.0, 15


def ram_mb() -> dict[str, int]:
    import psutil

    m = psutil.Process().memory_info()
    return {"rss_mb": round(m.rss / 2**20), "peak_rss_mb": round(getattr(m, "peak_wset", m.rss) / 2**20)}


def load_items(pool: str):
    from src.claim_extraction.claims import QuestionItem
    from src.datasets.registry import get_dataset
    from src.utils.paths import REPO_ROOT

    path, part, ds = POOLS[pool]
    with open(REPO_ROOT / path, encoding="utf-8") as fh:
        items = [it for it in (QuestionItem.from_dict(json.loads(line)) for line in fh if line.strip())
                 if it.partition == part]
    if any(it.official_split == "test" or it.partition == "pilot_eval" for it in items):
        raise RuntimeError(f"{pool}: official test or spent pilot_eval items reached development code")
    return items, get_dataset(ds).raw_dir


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", choices=["qwen2b", "qwen4b", "biomedclip"], required=True)
    ap.add_argument("--precision", choices=["bf16", "int8", "nf4"])
    ap.add_argument("--pools", nargs="+", choices=list(POOLS), required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--repeat", type=int, default=1, help="process the same items this many times")
    ap.add_argument("--tag", default="")
    args = ap.parse_args(argv)
    precision = args.precision or ("bf16" if args.source == "qwen2b" else None)
    if args.source == "qwen4b" and precision not in ("int8", "nf4"):
        ap.error("qwen4b needs --precision int8 or nf4 (bf16 weights are 8.9 GB, above the 8 GB of VRAM)")
    os.environ["HF_HUB_OFFLINE"] = "1"

    import torch

    from src.adaptive_inference.looks import looks_from_config
    from src.preprocessing.images import load_image_rgb
    from src.utils.config import load_yaml
    from src.utils.paths import REPO_ROOT
    from src.utils.seeding import seed_everything
    from src.utils.tracking import ExperimentTracker
    from src.visual_verification import operations as ops

    looks = {l.look_id: l for l in looks_from_config(load_yaml(REPO_ROOT / "configs/experiments/pilot_fp_abnormality_claims.yaml"))}
    cfg = load_yaml(REPO_ROOT / PROMPTS)
    vlm = VLMS.get(args.source)
    model_name = vlm[0] if vlm else "biomedclip"
    revision = vlm[2] if vlm else cfg["model"]["revision"]
    name = (f"sprint3_{args.source}" + (f"_{precision}" if vlm else "") + "__" + "+".join(args.pools)
            + (f"__{args.tag}" if args.tag else ""))
    tracker = ExperimentTracker(
        name=name, phase="debug" if args.tag == "smoke" else "development",
        config={"source": args.source, "precision": precision, "pools": {p: POOLS[p] for p in args.pools},
                "limit": args.limit, "repeat": args.repeat, "semantic_entropy": {"temperature": SE_T, "n": SE_N},
                "prompts": PROMPTS if args.source == "biomedclip" else None,
                "role": "Sprint 3 exploratory development; not evidence for any confirmatory claim"},
        dataset="+".join(sorted({POOLS[p][2] for p in args.pools})), split_used="development pools: " + ", ".join(args.pools),
        model=model_name, model_revision=revision, seed=0)
    with tracker:
        seed_everything(0)
        metrics: dict = {"rss_before_load_mb": ram_mb()["rss_mb"]}
        t0 = time.perf_counter()
        if vlm:
            from src.models.hf_vlm import HFVisionLanguageModel
            model = HFVisionLanguageModel(vlm[1], revision=vlm[2], name=vlm[0], precision=precision, local_files_only=True)
        else:
            from src.visual_verification.encoders import BiomedCLIP, encoder_check, prompt_pairs
            enc = BiomedCLIP(cfg["model"]["repo"], cfg["model"]["revision"])
        metrics.update(model_load_s=round(time.perf_counter() - t0, 2),
                       gpu_allocated_after_load_mb=round(torch.cuda.memory_allocated() / 2**20),
                       **{f"after_load_{k}": v for k, v in ram_mb().items()})
        counts, peak_gpu, t_run = Counter(), 0.0, time.perf_counter()
        for pool in args.pools:
            items, raw_dir = load_items(pool)
            items = items[: args.limit] if args.limit else items
            with open(tracker.path(f"evidence_{pool}.jsonl"), "w", encoding="utf-8") as fh:
                for r in range(args.repeat):
                    for i, it in enumerate(items):
                        image = load_image_rgb(raw_dir / it.local_image_path)
                        rec = {"pool": pool, "repeat": r, "item_id": it.item_id, "case_group": it.case_group,
                               "organ": it.organ, "modality": it.modality, "polarity": it.polarity,
                               "matched": it.polarity_matched, "supported": it.reference_asserts_abnormality}
                        if vlm:
                            ev = [ops.vlm_look(model, image, it.question, it.polarity, looks["L1"])]
                            rec["claim"] = ev[0].status == "ok" and ev[0].detail["answer"] == it.abnormal_answer
                            if rec["claim"] and args.source == "qwen2b":
                                ev += [ops.vlm_look(model, image, it.question, it.polarity, looks[k]) for k in ("L2", "L3")]
                                ev.append(ops.semantic_entropy(model, image, it.question, it.polarity, looks["L1"],
                                                               n=SE_N, temperature=SE_T, seed=1000 + i))
                        else:
                            ev = [encoder_check(enc, image, *prompt_pairs(it, cfg))]
                        counts.update(records=1, claims=int(bool(rec.get("claim"))),
                                      failed_operations=sum(e.status == "failed" for e in ev))
                        peak_gpu = max([peak_gpu] + [e.peak_gpu_mb or 0.0 for e in ev])
                        rec["evidence"] = [e.to_dict() for e in ev]
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        if counts["records"] % 100 == 0:
                            print(f"{pool} r{r}: {counts['records']} records, {counts['claims']} claims, "
                                  f"{time.perf_counter() - t_run:.0f}s", flush=True)
        metrics.update(counts, peak_gpu_mb=round(peak_gpu), wall_time_s=round(time.perf_counter() - t_run, 1),
                       **{f"end_{k}": v for k, v in ram_mb().items()})
        tracker.log_metrics(metrics)
    print(f"done: {tracker.experiment_id} {json.dumps(metrics)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
