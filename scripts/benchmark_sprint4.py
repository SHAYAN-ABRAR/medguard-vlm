"""Sprint 4 hardware benchmark: Qwen3-VL-2B (bf16) and Qwen3-VL-4B (NF4) on the 8 GB laptop GPU.

Run each mode in its own process, one at a time:
  load      fresh process: load, first call (cold), then warm calls with only this model on the GPU
  resident  both models on the GPU: memory, then streaming over the timing subset (2B L1, 4B L1,
            2B L2; order rotated so no look always runs first), plus the L2 looks that Sprint 3
            did not run because the 2B had answered "normal".
  switch    unload one model, load the other: three round trips in one process
  batch     throughput, memory and agreement with single calls at several batch sizes

Outputs: metrics.json in experiments/runs/<id>/ (aggregate) and, for `resident`, the
sample-level evidence_<pool>.jsonl (git-ignored). Development data only.
Usage: python scripts/benchmark_sprint4.py --mode load --model 4b
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
import os
import subprocess
import time

import numpy as np
import psutil

from run_sprint3_evidence import POOLS, VLMS, load_items, ram_mb

MODELS = {"2b": ("qwen2b", "bf16"), "4b": ("qwen4b", "nf4")}
STRIDE = 4                    # timing subset: every 4th of the 812 questions (203), the same in every mode
BATCH_N, BATCH_SIZES = 64, (1, 4, 8, 16)
SPRINT3_2B = "20261217T170631Z_sprint3_qwen2b_bf16__vqa_rad_dev+slake_dev_a+slake_dev_b_ee641f"


def gpu_state() -> dict:
    """Driver view; unlike torch it shows the CUDA context and anything other programs hold."""
    q = "memory.used,memory.total,temperature.gpu,clocks.sm,power.draw,enforced.power.limit"
    out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    battery = psutil.sensors_battery()
    return {**dict(zip(("used_mb", "total_mb", "temp_c", "sm_mhz", "power_w", "power_limit_w"), (float(v) for v in out.stdout.strip().split(",")))),
            "on_mains": None if battery is None else battery.power_plugged}


def memory(torch) -> dict:
    return {"allocated_mb": round(torch.cuda.memory_allocated() / 2**20), "reserved_mb": round(torch.cuda.memory_reserved() / 2**20),
            "driver": gpu_state(), "ram_available_mb": round(psutil.virtual_memory().available / 2**20), **ram_mb()}


def summary(x: list[float]) -> dict:
    a = np.array(x)
    return {"n": len(a), "mean_s": round(float(a.mean()), 4), "median_s": round(float(np.median(a)), 4),
            "p95_s": round(float(np.percentile(a, 95)), 4), "max_s": round(float(a.max()), 4)}


def batch_logodds(m, images, questions, spec) -> tuple[np.ndarray, float]:
    """lp(yes) - lp(no) at the first generated token for a left-padded batch, and GPU seconds."""
    import torch

    from src.models.base import measure_cost, prepare_image

    cfg = spec.generation_config()
    msgs = [m._messages(prepare_image(im, cfg.max_image_side, cfg.image_resize), q, cfg) for im, q in zip(images, questions)]
    m.tokenizer.padding_side = "left"
    inputs = m.processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                             return_tensors="pt", processor_kwargs={"padding": True}).to(m.model.device)
    with torch.inference_mode(), measure_cost() as cost:
        out = m.model.generate(**inputs, max_new_tokens=cfg.max_new_tokens, do_sample=False, temperature=None, top_p=None,
                               top_k=None, output_logits=True, return_dict_in_generate=True)
    lp = torch.log_softmax(out.logits[0].float(), dim=-1)
    yes, no = (torch.logsumexp(lp[:, m._candidate_token_ids(w)], dim=1) for w in ("yes", "no"))
    return (yes - no).cpu().numpy(), cost["latency_s"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=["load", "resident", "switch", "batch"], required=True)
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--timing-only", action="store_true", help="resident: skip the extra L2 looks (their predictions exist already)")
    ap.add_argument("--limit", type=int, help="first N questions only (smoke test; recorded as debug)")
    args = ap.parse_args(argv)
    if args.mode in ("load", "batch") and not args.model:
        ap.error(f"--mode {args.mode} needs --model")
    os.environ["HF_HUB_OFFLINE"] = "1"

    t0 = time.perf_counter()
    import torch

    from src.adaptive_inference.looks import looks_from_config
    from src.models.hf_vlm import HFVisionLanguageModel
    from src.preprocessing.images import load_image_rgb
    from src.utils.config import load_yaml
    from src.utils.paths import REPO_ROOT
    from src.utils.tracking import ExperimentTracker
    from src.visual_verification import operations as ops
    import_s = round(time.perf_counter() - t0, 2)

    looks = {l.look_id: l for l in looks_from_config(load_yaml(REPO_ROOT / "configs/experiments/pilot_fp_abnormality_claims.yaml"))}
    questions = [(pool, it, raw / it.local_image_path) for pool in POOLS for items, raw in [load_items(pool)] for it in items]
    questions = questions[: args.limit] if args.limit else questions

    def load(key: str):
        src, precision = MODELS[key]
        name, repo, rev = VLMS[src]
        t = time.perf_counter()
        m = HFVisionLanguageModel(repo, revision=rev, name=name, precision=precision, local_files_only=True)
        torch.cuda.synchronize()
        return m, round(time.perf_counter() - t, 2)

    def look(m, q, spec="L1", op=None):
        e = ops.vlm_look(m, load_image_rgb(q[2]), q[1].question, q[1].polarity, looks[spec], op)
        if e.status != "ok":
            raise RuntimeError(f"{e.operation} failed: {e.detail}")
        return e

    tracker = ExperimentTracker(
        name=f"sprint4_bench_{args.mode}" + (f"_{args.model}" if args.model else ""), phase="debug" if args.limit else "development",
        config={"mode": args.mode, "model": args.model, "models": {k: (*VLMS[s], p) for k, (s, p) in MODELS.items()},
                "stride": STRIDE, "batch_sizes": BATCH_SIZES, "role": "hardware feasibility on development data"},
        dataset="vqa_rad+slake", split_used="development pools: " + ", ".join(POOLS), model=args.model or "2b+4b",
        model_revision=None, seed=0)
    with tracker:
        res: dict = {"import_s": import_s, "before_load": memory(torch)}
        if args.mode == "load":
            m, res["load_s"] = load(args.model)
            res["after_load"] = memory(torch)
            subset = questions[::STRIDE]
            ev = [look(m, q) for q in subset]
            res.update(cold_first_call_s=round(ev[0].wall_s, 3), warm_gpu=summary([e.latency_s for e in ev[1:]]),
                       warm_wall=summary([e.wall_s for e in ev[1:]]), peak_gpu_mb=max(e.peak_gpu_mb for e in ev), after_calls=memory(torch))
            t = time.perf_counter()
            m.unload()
            res["unload_s"] = round(time.perf_counter() - t, 2)
        elif args.mode == "switch":
            res["trips"] = []
            m, res["initial_2b_load_s"] = load("2b")
            for _ in range(3):
                for nxt in ("4b", "2b"):
                    t = time.perf_counter()
                    m.unload()
                    del m
                    unload_s = round(time.perf_counter() - t, 2)
                    left = round(torch.cuda.memory_allocated() / 2**20)
                    m, load_s = load(nxt)
                    res["trips"].append({"to": nxt, "unload_s": unload_s, "load_s": load_s, "first_call_s": round(look(m, questions[0]).wall_s, 3),
                                         "allocated_after_unload_mb": left})
        elif args.mode == "resident":
            m2, res["load_2b_s"] = load("2b")
            res["after_2b"] = memory(torch)
            try:
                m4, res["load_4b_s"] = load("4b")
            except torch.OutOfMemoryError as exc:
                res["fits_together"], res["error"] = False, str(exc)[:200]
                tracker.log_metrics(res)
                print(json.dumps(res))
                return 0
            res["fits_together"], res["after_both"] = True, memory(torch)
            jobs = [lambda q: look(m2, q, "L1", "2b_L1"), lambda q: look(m4, q, "L1", "4b_L1"), lambda q: look(m2, q, "L2", "2b_L2")]
            for job in jobs:                              # warm-up on the first question, not recorded
                job(questions[0])
            res["after_warmup"] = memory(torch)
            files = {p: open(tracker.path(f"evidence_{p}.jsonl"), "w", encoding="utf-8") for p in {q[0] for q in questions}}
            has_l2 = {r["item_id"] for p in POOLS for r in map(json.loads, open(
                REPO_ROOT / "experiments/runs" / SPRINT3_2B / f"evidence_{p}.jsonl", encoding="utf-8")) if r["claim"]}
            t, res["gpu_during_stream"] = time.perf_counter(), []
            timing = np.random.default_rng(0).permutation(np.arange(0, len(questions), STRIDE)).tolist()   # shuffled: a drift must not look like a dataset effect
            rest = [] if args.timing_only else [i for i in range(len(questions)) if i % STRIDE and questions[i][1].item_id not in has_l2]
            for n, i in enumerate(timing + rest):
                q, timed = questions[i], i % STRIDE == 0
                if n % 40 == 0:
                    res["gpu_during_stream"].append(gpu_state())
                ev = [jobs[(n + j) % 3](q) for j in range(3)] if timed else [jobs[2](q)]
                files[q[0]].write(json.dumps({"item_id": q[1].item_id, "timed": timed, "evidence": [e.to_dict() for e in ev]}) + "\n")
            for fh in files.values():
                fh.close()
            res["after_stream"] = memory(torch)
        else:  # batch
            m, res["load_s"] = load(args.model)
            sample = questions[:: max(1, len(questions) // BATCH_N)][:BATCH_N]
            images, texts = [load_image_rgb(q[2]) for q in sample], [q[1].question for q in sample]
            batch_logodds(m, images[:1], texts[:1], looks["L1"])      # warm-up
            single, res["batch"] = None, {}
            for bs in BATCH_SIZES:
                try:
                    z, gpu, peak, t = [], 0.0, 0.0, time.perf_counter()
                    for i in range(0, len(sample), bs):
                        zi, s = batch_logodds(m, images[i:i + bs], texts[i:i + bs], looks["L1"])
                        z.append(zi)
                        gpu, peak = gpu + s, max(peak, torch.cuda.max_memory_allocated() / 2**20)
                    wall, z = time.perf_counter() - t, np.concatenate(z)
                except torch.OutOfMemoryError:
                    res["batch"][bs] = {"status": "out of memory"}
                    break
                single = z if single is None else single
                res["batch"][bs] = {"n": len(sample), "gpu_s_per_question": round(gpu / len(sample), 4), "wall_s_per_question": round(wall / len(sample), 4),
                                    "peak_allocated_mb": round(peak), "driver_used_mb": gpu_state()["used_mb"],
                                    "same_answer_as_single": round(float(np.mean((z > 0) == (single > 0))), 4), "max_abs_delta_logodds": round(float(np.abs(z - single).max()), 3)}
        tracker.log_metrics(res)
    print(f"done: {tracker.experiment_id} {json.dumps(res)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
