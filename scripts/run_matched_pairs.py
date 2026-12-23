"""Ask a local model the question of every locked pair, with the real film, a blank film and no film (Sprint 5, task 4).

  film     the real image at the pilot's fixed prompt and size (look L1)
  blank    uniform grey of the same size, so only the film's shape is left
  no film  the question alone: a true text-only control, asked once per question
Swapped films need no extra calls: a film's partner is already asked the same question.

The evaluation partition needs Phase C approval: --approval names a YAML file, written by the researcher, with
``approved_by`` and the ``evaluation_pool_sha256`` that build_matched_pairs.py printed. Prints aggregate numbers only.

Usage: python scripts/run_matched_pairs.py --dataset vindr_cxr --model qwen2b --partition calibration
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
import os
import time
from collections import defaultdict

from PIL import Image

from build_matched_pairs import CONFIG
from evaluation.protocol_tools import load_locked
from src.adaptive_inference.looks import abnormality_logodds, looks_from_config, run_look
from src.datasets.adapters._tabular import find_ci
from src.preprocessing.images import load_image_rgb
from src.utils.config import load_yaml
from src.utils.paths import EXPERIMENT_CONFIGS_DIR
from src.utils.privacy import RestrictedDataError
from src.utils.tracking import ExperimentTracker

import build_matched_pairs
from run_sprint3_evidence import VLMS

PRECISION = {"qwen2b": "bf16", "qwen4b": "nf4"}
TRACKER: dict = {}                                                  # tests point the run folder and the registry elsewhere


def load_model(key: str):
    os.environ["HF_HUB_OFFLINE"] = "1"
    from src.models.hf_vlm import HFVisionLanguageModel

    name, repo, revision = VLMS[key]
    return HFVisionLanguageModel(repo, revision=revision, name=name, precision=PRECISION[key], local_files_only=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", choices=list(VLMS), required=True)
    ap.add_argument("--partition", choices=["development", "calibration", "evaluation"], required=True)
    ap.add_argument("--approval", help="needed for the evaluation partition")
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args(argv)
    try:
        raw, home = build_matched_pairs.folders(args.dataset, args.synthetic, build_matched_pairs.INTERIM_DIR)
    except RestrictedDataError as exc:
        print(f"BLOCKED: {exc}")
        return 3
    path = home / "pools" / f"{args.partition}.json"
    pool, digest = load_locked(path), json.loads(path.read_text(encoding="utf-8"))["sha256"]
    if args.partition == "evaluation":
        given = load_yaml(args.approval) if args.approval else {}
        if not given.get("approved_by") or given.get("evaluation_pool_sha256") != digest:
            print("BLOCKED: the evaluation partition needs Phase C approval of this exact pool (--approval)")
            return 3
    out = home / "answers" / f"{args.partition}_{args.model}.jsonl"
    if out.exists() and not args.synthetic:
        print("refusing to overwrite recorded answers")
        return 2

    look = next(l for l in looks_from_config(load_yaml(EXPERIMENT_CONFIGS_DIR / "pilot_fp_abnormality_claims.yaml")) if l.look_id == load_yaml(CONFIG)["look"])
    films = [(p["question"], p[side]["path"]) for p in pool["pairs"] for side in ("yes", "no")] + [(u["question"], u["film"]["path"]) for u in pool["unmatched"]]
    phase = "debug" if args.synthetic else "confirmatory" if args.partition == "evaluation" else "development"
    tracker = ExperimentTracker(name=f"sprint5_pairs_{args.partition}_{args.model}", phase=phase, dataset=("synthetic_" if args.synthetic else "") + args.dataset,
                                split_used=f"{'artificial films' if args.synthetic else 'official train'}, {args.partition} partition", model=VLMS[args.model][0], model_revision=VLMS[args.model][2], seed=0,
                                config={"pool_sha256": digest, "look": look.look_id, "precision": PRECISION[args.model]}, **TRACKER)
    seconds, n = defaultdict(list), 0
    with tracker:
        model = load_model(args.model)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as fh:
            def ask(condition: str, image, question: str, film: str | None) -> None:
                r = run_look(model, image, question, look)
                seconds[condition].append(r["total_latency_s"])
                fh.write(json.dumps({"condition": condition, "question": question, "film": film, "z": abnormality_logodds(r, "yes_is_abnormal"), "said": r["answer"]}) + "\n")

            for question in sorted({q for q, _ in films}):
                ask("no film", None, question, None)
            for question, film in films:
                t = time.perf_counter()
                image = load_image_rgb(find_ci(raw, film))
                seconds["reading a film from disk"].append(time.perf_counter() - t)
                ask("film", image, question, film)
                ask("blank film", Image.new("RGB", image.size, (128, 128, 128)), question, film)
                n += 1
                if n % 100 == 0:
                    print(f"{n} of {len(films)} films", flush=True)
        # The first call of a run includes GPU warm-up, so medians are reported.
        summary = {"films": len(films), "calls": sum(len(v) for k, v in seconds.items() if k != "reading a film from disk"),
                   "median_seconds": {k: round(sorted(v)[len(v) // 2], 3) for k, v in seconds.items()}}
        tracker.log_metrics(summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
