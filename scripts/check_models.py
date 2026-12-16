"""Check model compatibility and availability; write docs/handoff/MODEL_COMPATIBILITY_REPORT.md.

For each configured model: license, gating, local cache state of the pinned
revision, transformers version requirement, VRAM estimate vs. this GPU, and -
with --smoke - one local inference call on a SYNTHETIC image (no dataset
content). Measured pilot costs are read from experiments/registry.csv when a
completed run exists.

Usage
  python scripts/check_models.py           # static checks
  python scripts/check_models.py --smoke   # + one local call per available model (GPU)
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from src.models.registry import load_candidate_lists, load_model_configs
from src.utils.env_info import gpu_info, package_versions
from src.utils.paths import HANDOFF_DIR, REPO_ROOT


def _version_tuple(v: str | None) -> tuple:
    out = []
    for part in (v or "0").split("+")[0].split("."):
        num = "".join(ch for ch in part if ch.isdigit())
        out.append(int(num) if num else 0)
    return tuple(out)


def cached_revision(repo: str, revision: str | None) -> bool:
    try:
        from huggingface_hub import scan_cache_dir
        info = scan_cache_dir()
    except Exception:  # noqa: BLE001 - empty / missing cache
        return False
    for r in info.repos:
        if r.repo_id == repo:
            return any(rev.commit_hash == revision for rev in r.revisions) if revision else bool(r.revisions)
    return False


def smoke(cfg: dict) -> dict:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from PIL import Image, ImageDraw
    from src.models.base import GenerationConfig
    from src.models.hf_vlm import HFVisionLanguageModel
    img = Image.new("RGB", (512, 512), (20, 20, 20))
    ImageDraw.Draw(img).ellipse((150, 150, 360, 360), outline=(230, 230, 230), width=6)   # synthetic, no data
    m = HFVisionLanguageModel(cfg["hf_repo"], revision=cfg["revision"], name=cfg["name"], local_files_only=True)
    try:
        r = m.generate(img, "Is there a circle in this image?", GenerationConfig(
            max_new_tokens=8, prompt_template="{question}\nAnswer with one word: yes or no.",
            candidate_answers=["yes", "no"], max_image_side=512))
        r2 = m.generate(img, "Is there a circle in this image?", GenerationConfig(
            max_new_tokens=8, prompt_template="{question}\nAnswer with one word: yes or no.",
            candidate_answers=["yes", "no"], max_image_side=512))
        o = r.outputs[0]
        return {"ok": True, "answer": o.text, "candidate_logprobs": o.candidate_logprobs,
                "prompt_tokens": r.prompt_tokens, "latency_s": r.latency_s, "peak_gpu_memory_mb": r.peak_gpu_memory_mb,
                "deterministic_repeat": r2.outputs[0].text == o.text and
                abs((r2.outputs[0].sequence_logprob or 0) - (o.sequence_logprob or 0)) < 1e-4}
    finally:
        m.unload()


def pilot_costs() -> list[dict]:
    reg = REPO_ROOT / "experiments" / "registry.csv"
    if not reg.exists():
        return []
    out = []
    with open(reg, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("status") == "completed" and row.get("model") and row.get("model") != "mock-vlm":
                run = REPO_ROOT / row["run_dir"] if not Path(row["run_dir"]).is_absolute() else Path(row["run_dir"])
                looks = run / "looks.jsonl"
                if not looks.exists():
                    continue
                lat, tot, mem, n = 0.0, 0.0, 0.0, 0
                with open(looks, encoding="utf-8") as lf:
                    for line in lf:
                        for lk in json.loads(line)["looks"].values():
                            lat += lk["latency_s"] or 0
                            tot += lk["total_latency_s"] or 0
                            mem = max(mem, lk["peak_gpu_memory_mb"] or 0)
                            n += 1
                out.append({"experiment_id": row["experiment_id"], "model": row["model"], "calls": n,
                            "mean_generate_latency_s": round(lat / n, 3) if n else None,
                            "mean_end_to_end_latency_s": round(tot / n, 3) if n else None,
                            "max_peak_gpu_memory_mb": mem})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    from huggingface_hub import get_token
    token = get_token() is not None
    gpu = gpu_info()
    tf_version = package_versions(["transformers"])["transformers"]
    vram_gb = gpu.get("total_memory_gb") or 0
    rows = []
    for name, cfg in sorted(load_model_configs().items()):
        min_tf = cfg.get("min_transformers")
        est = (cfg.get("vram_gb_estimate") or {}).get(cfg.get("default_precision", "bf16"))
        cached = cached_revision(cfg.get("hf_repo", ""), cfg.get("revision"))
        row = {"name": name, "repo": cfg.get("hf_repo"), "revision": cfg.get("revision"), "role": cfg.get("role"),
               "license": (cfg.get("license") or {}).get("name"), "gated": cfg.get("gated"),
               "access_status": cfg.get("access_status"), "cached_pinned_revision": cached,
               "transformers_ok": _version_tuple(tf_version) >= _version_tuple(min_tf) if min_tf else None,
               "vram_estimate_gb": est, "fits_vram": (est is not None and est + 1.5 <= vram_gb) if est else None,
               "hf_token_configured": token, "smoke": None}
        if args.smoke and cached and not cfg.get("gated"):
            try:
                row["smoke"] = smoke(cfg)
            except Exception as exc:  # noqa: BLE001 - report failures, never hide them
                row["smoke"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        rows.append(row)
    cands = load_candidate_lists()
    costs = pilot_costs()

    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    md = ["# Model compatibility report", "",
          f"Generated {stamp} by `scripts/check_models.py`{' --smoke' if args.smoke else ''}. "
          f"GPU: {gpu.get('device_name')} ({vram_gb} GB, compute capability {gpu.get('compute_capability')}); "
          f"transformers {tf_version}; Hugging Face token configured: {token}.", "",
          "## Configured models", "",
          "| Model | Role | License | Gated | Status | Pinned revision cached | transformers OK | VRAM est. (GB) "
          "| Fits 8 GB | Smoke test |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        sm = r["smoke"]
        sm_txt = ("not run" if sm is None else
                  f"ok: '{sm['answer']}', {sm['latency_s']:.2f}s, {sm['peak_gpu_memory_mb']} MB, deterministic="
                  f"{sm['deterministic_repeat']}" if sm.get("ok") else f"FAILED: {sm.get('error')}")
        md.append(f"| `{r['repo']}` | {r['role']} | {r['license']} | {r['gated']} | **{r['access_status']}** | "
                  f"{r['cached_pinned_revision']} | {r['transformers_ok']} | {r['vram_estimate_gb']} | "
                  f"{r['fits_vram']} | {sm_txt} |")
    if costs:
        md += ["", "## Measured inference cost (completed local runs)", "",
               "| Run | Model | Calls | Mean generate latency (s) | Mean end-to-end latency (s) | Max peak GPU MB |",
               "|---|---|---|---|---|---|"]
        md += [f"| `{c['experiment_id']}` | {c['model']} | {c['calls']} | {c['mean_generate_latency_s']} | "
               f"{c['mean_end_to_end_latency_s']} | {c['max_peak_gpu_memory_mb']} |" for c in costs]
    md += ["", "## Other candidates considered (not loaded)", ""]
    for group, items in cands.items():
        md.append(f"**{group}**")
        md.append("")
        for it in items:
            repo = it.get("hf_repo") or it.get("name")
            facts = "; ".join(str(x) for x in (it.get("access_status"), it.get("license")) if x)
            md.append(f"- `{repo}` ({facts}): {str(it.get('reason') or it.get('notes') or '').strip()[:220]}")
        md.append("")
    md += ["## Notes", "",
           "- transformers 5.x: `dtype=` replaces `torch_dtype=`; quantisation via `BitsAndBytesConfig` only; "
           "`use_kernels=False` is set so no precompiled hub kernels are downloaded or executed at load time.",
           "- All inference is local (`HF_HUB_OFFLINE=1` during runs). Gated models stay "
           "BLOCKED_PENDING_AUTHORIZATION until the researcher accepts their terms and logs in locally.", ""]
    HANDOFF_DIR.mkdir(parents=True, exist_ok=True)
    (HANDOFF_DIR / "MODEL_COMPATIBILITY_REPORT.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(rows, indent=2, default=str))
    print(f"wrote {(HANDOFF_DIR / 'MODEL_COMPATIBILITY_REPORT.md').relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
