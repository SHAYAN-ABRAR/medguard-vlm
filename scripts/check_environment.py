"""Inspect hardware and software; write docs/handoff/ENVIRONMENT_REPORT.md (+ environment.json).

Never prints secrets: only the presence of credential sources is reported.

Usage
  python scripts/check_environment.py            # inspect + report
  python scripts/check_environment.py --gpu-test # also run a bf16 matmul and bitsandbytes 4/8-bit smoke test
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timezone

from src.datasets.access import physionet_cli_credentials_present, physionet_credentials_source
from src.utils.env_info import collect_environment
from src.utils.paths import HANDOFF_DIR, REPO_ROOT


def gpu_smoke() -> dict:
    out: dict = {}
    try:
        import torch
        if not torch.cuda.is_available():
            return {"cuda": False}
        a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
        c = a @ a
        torch.cuda.synchronize()
        out["bf16_matmul_4096_finite"] = bool(torch.isfinite(c).all().item())
        try:
            import bitsandbytes as bnb
            x = torch.randn(8, 256, device="cuda", dtype=torch.bfloat16)
            ref = torch.nn.Linear(256, 256, bias=False).to("cuda", torch.bfloat16)
            for name, layer in (("nf4", bnb.nn.Linear4bit(256, 256, bias=False, compute_dtype=torch.bfloat16,
                                                          quant_type="nf4")),
                                ("int8", bnb.nn.Linear8bitLt(256, 256, bias=False, has_fp16_weights=False))):
                layer.weight = (bnb.nn.Params4bit(ref.weight.data.clone(), requires_grad=False, quant_type="nf4")
                                if name == "nf4" else bnb.nn.Int8Params(ref.weight.data.clone(), requires_grad=False))
                layer = layer.to("cuda")
                y, y_ref = layer(x).float(), ref(x).float()
                out[f"bitsandbytes_{name}_rel_error"] = round(float((y - y_ref).norm() / y_ref.norm()), 4)
        except Exception as exc:  # noqa: BLE001 - report, do not fail the inspection
            out["bitsandbytes_error"] = f"{type(exc).__name__}: {exc}"
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def credential_presence() -> dict:
    from huggingface_hub import get_token
    return {
        "huggingface_token_configured": get_token() is not None,      # value never read into output
        "physionet_http_credentials": physionet_credentials_source() or "none",
        "physionet_cli_credentials": physionet_cli_credentials_present() or "none",
        "medguard_authorized_restricted_env": os.environ.get("MEDGUARD_AUTHORIZED_RESTRICTED_ENV") == "1",
        "ollama_on_path": shutil.which("ollama") is not None,
    }


def render(env: dict, creds: dict, smoke: dict | None) -> str:
    s, g, pk = env["system"], env["gpu"], env["packages"]
    smi = (g.get("nvidia_smi") or [{}])[0]
    lines = [
        "# Environment report", "",
        f"Generated {env['captured_at_utc']} by `scripts/check_environment.py`. Values are measured on this machine.", "",
        "## Hardware", "",
        "| Item | Value |", "|---|---|",
        f"| OS | {s['platform']} |",
        f"| CPU | {s['cpu']} ({s['cpu_physical_cores']} cores / {s['cpu_logical_cores']} threads) |",
        f"| RAM | {s['ram_total_gb']} GB total, {s['ram_available_gb']} GB available at check |",
        f"| GPU | {smi.get('name', g.get('device_name'))}, {smi.get('memory_total_mib', '?')} MiB, "
        f"compute capability {g.get('compute_capability')} |",
        f"| Driver / CUDA (UMD) | {g.get('nvidia_smi_header', '?')} |",
        f"| Free VRAM at check | {g.get('free_memory_gb_at_check')} GB |",
        f"| WSL | {'installed' if s.get('wsl_installed') else 'not installed'} |",
        "", "### Disks", "", "| Mount | Total GB | Free GB |", "|---|---|---|",
    ]
    for d in s.get("disks", []):
        lines.append(f"| {d['mount']} | {d['total_gb']} | {d['free_gb']} |")
    lines += ["", f"Repository drive free: {s.get('repo_drive_free_gb')} GB.", "",
              "## Software", "", f"- Python {s['python_version']} (`{s['python_executable']}`)",
              f"- torch {g.get('torch_version')} (CUDA build {g.get('torch_cuda_build')}); CUDA available: "
              f"{g.get('cuda_available')}; arch list {', '.join(g.get('arch_list') or [])}; bf16 supported: "
              f"{g.get('bf16_supported')}",
              f"- git: {env['git'].get('version')}; repository commit: {env['git'].get('commit') or 'none yet'}", "",
              "| Package | Version |", "|---|---|"]
    lines += [f"| {k} | {v or 'not installed'} |" for k, v in pk.items()]
    lines += ["", "## Credentials (presence only, values never read into reports)", "",
              "| Source | Status |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in creds.items()]
    if smoke is not None:
        lines += ["", "## GPU smoke test", "", "| Check | Result |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in smoke.items()]
    lines += ["", "## Constraints that shaped the implementation", "",
              "- 8 GB VRAM: models up to ~4 B parameters in bf16, larger ones only quantised (NF4/int8 verified "
              "on this GPU when the smoke test is run).",
              "- Low free RAM at inspection: models are loaded one at a time and unloaded explicitly.",
              "- Disk: large downloads (PMC-VQA images ~21 GB, MIMIC-CXR-JPG ~612 GB) need researcher approval "
              "and a disk plan; the downloader refuses when free space is insufficient.",
              "- Blackwell (sm_120) requires CUDA 12.8+ wheels; torch cu130 wheels are installed.", ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu-test", action="store_true")
    args = ap.parse_args()
    env = collect_environment()
    creds = credential_presence()
    smoke = gpu_smoke() if args.gpu_test else None
    HANDOFF_DIR.mkdir(parents=True, exist_ok=True)
    (HANDOFF_DIR / "ENVIRONMENT_REPORT.md").write_text(render(env, creds, smoke), encoding="utf-8")
    with open(HANDOFF_DIR / "environment.json", "w", encoding="utf-8") as fh:
        json.dump({**env, "credentials_presence": creds, "gpu_smoke": smoke,
                   "written_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}, fh, indent=2)
    print(f"wrote {(HANDOFF_DIR / 'ENVIRONMENT_REPORT.md').relative_to(REPO_ROOT)}")
    print(json.dumps({"gpu": env["gpu"].get("device_name"), "cuda": env["gpu"].get("cuda_available"),
                      "credentials": creds, "gpu_smoke": smoke}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
