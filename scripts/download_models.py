#!/usr/bin/env python
"""Download ungated model checkpoints at pinned revisions into the local HF cache.

Examples
--------
  python scripts/download_models.py --model qwen3_vl_2b_instruct --dry-run
  python scripts/download_models.py --model qwen3_vl_2b_instruct

Rules: gated models (e.g. MedGemma) are never fetched unless the researcher has
accepted the terms and logged in locally (`hf auth login`); this script never
asks for or prints tokens. Downloads above --max-unapproved-gb need
--approve-large-download. Set HF_HOME to move the cache to a larger drive.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

from src.models.registry import get_model_config


def hf_token_present() -> bool:
    try:
        from huggingface_hub import get_token
        return get_token() is not None
    except Exception:  # noqa: BLE001
        return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-unapproved-gb", type=float, default=5.0)
    ap.add_argument("--approve-large-download", action="store_true")
    args = ap.parse_args(argv)

    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.constants import HF_HUB_CACHE

    api = HfApi()
    code = 0
    for name in args.model:
        cfg = get_model_config(name)
        repo, rev = cfg["hf_repo"], cfg.get("revision")
        info = api.model_info(repo, revision=rev, files_metadata=True)
        total = sum(s.size or 0 for s in info.siblings)
        gated = getattr(info, "gated", False)
        cache = Path(HF_HUB_CACHE)
        probe = cache if cache.exists() else cache.anchor
        free = shutil.disk_usage(probe).free
        print(f"== {name}: {repo}@{(rev or 'main')[:12]} | license={cfg.get('license', {}).get('name')} "
              f"| gated={gated} | size={total/1e9:.2f} GB | cache={cache} | free={free/1e9:.1f} GB")
        if gated and not hf_token_present():
            print("   BLOCKED_PENDING_AUTHORIZATION: gated model; the researcher must accept the terms on "
                  "huggingface.co and run `hf auth login` locally.")
            code = max(code, 3)
            continue
        if total > args.max_unapproved_gb * 1e9 and not args.approve_large_download:
            print(f"   requires --approve-large-download (> {args.max_unapproved_gb} GB)")
            code = max(code, 2)
            continue
        if free < total * 1.2 + 5e9:
            print("   insufficient disk space for download + 5 GB margin")
            code = max(code, 2)
            continue
        if args.dry_run:
            continue
        path = snapshot_download(repo_id=repo, revision=rev, ignore_patterns=["*.gguf", "*.onnx", "*.msgpack", "*.h5"])
        print(f"   downloaded to {path}")
    return code


if __name__ == "__main__":
    sys.exit(main())
