"""Environment capture used by reports and by every experiment run."""

from __future__ import annotations

import importlib.metadata as md
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .paths import REPO_ROOT

KEY_PACKAGES = [
    "torch", "torchvision", "transformers", "accelerate", "huggingface_hub", "bitsandbytes",
    "safetensors", "tokenizers", "numpy", "pandas", "scipy", "scikit-learn", "pillow",
    "imagehash", "pydicom", "pyyaml", "requests", "matplotlib", "pytest", "psutil",
]


def _run(cmd: list[str], timeout: int = 30) -> subprocess.CompletedProcess[bytes] | None:
    try:
        return subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError):
        return None


def _decode(raw: bytes) -> str:
    if raw.count(b"\x00") > len(raw) // 4:  # UTF-16 output (e.g., wsl.exe)
        return raw.decode("utf-16-le", errors="ignore")
    return raw.decode("utf-8", errors="ignore")


def package_versions(packages: list[str] | None = None) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in packages or KEY_PACKAGES:
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = None
    return out


def git_info(repo: Path = REPO_ROOT) -> dict[str, Any]:
    info: dict[str, Any] = {"available": shutil.which("git") is not None}
    if not info["available"]:
        return info
    ver = _run(["git", "--version"])
    info["version"] = _decode(ver.stdout).strip() if ver and ver.returncode == 0 else None
    head = _run(["git", "-C", str(repo), "rev-parse", "HEAD"])
    info["commit"] = _decode(head.stdout).strip() if head and head.returncode == 0 else None
    status = _run(["git", "-C", str(repo), "status", "--porcelain"])
    info["dirty"] = bool(_decode(status.stdout).strip()) if status and status.returncode == 0 else None
    branch = _run(["git", "-C", str(repo), "rev-parse", "--abbrev-ref", "HEAD"])
    info["branch"] = _decode(branch.stdout).strip() if branch and branch.returncode == 0 else None
    return info


def _cpu_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def system_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "os": platform.system(),
        "os_release": platform.release(),
        "os_version": platform.version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": _cpu_name(),
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
    }
    try:
        import psutil

        vm = psutil.virtual_memory()
        info["cpu_physical_cores"] = psutil.cpu_count(logical=False)
        info["cpu_logical_cores"] = psutil.cpu_count(logical=True)
        info["ram_total_gb"] = round(vm.total / 1e9, 2)
        info["ram_available_gb"] = round(vm.available / 1e9, 2)
        disks = []
        for part in psutil.disk_partitions(all=False):
            try:
                usage = psutil.disk_usage(part.mountpoint)
            except (PermissionError, OSError):
                continue
            disks.append({
                "mount": part.mountpoint,
                "fstype": part.fstype,
                "total_gb": round(usage.total / 1e9, 1),
                "free_gb": round(usage.free / 1e9, 1),
            })
        info["disks"] = disks
    except ImportError:
        info["cpu_logical_cores"] = os.cpu_count()
    repo_usage = shutil.disk_usage(REPO_ROOT)
    info["repo_drive_free_gb"] = round(repo_usage.free / 1e9, 1)
    if sys.platform == "win32":
        wsl = _run(["wsl.exe", "--status"])
        info["wsl_installed"] = bool(wsl and wsl.returncode == 0)
    return info


def gpu_info() -> dict[str, Any]:
    info: dict[str, Any] = {}
    smi = shutil.which("nvidia-smi")
    if smi:
        res = _run([smi, "--query-gpu=name,driver_version,memory.total,compute_cap", "--format=csv,noheader,nounits"])
        if res and res.returncode == 0:
            rows = [r.strip() for r in _decode(res.stdout).splitlines() if r.strip()]
            gpus = []
            for row in rows:
                parts = [p.strip() for p in row.split(",")]
                if len(parts) >= 4:
                    gpus.append({"name": parts[0], "driver_version": parts[1],
                                 "memory_total_mib": parts[2], "compute_capability": parts[3]})
            info["nvidia_smi"] = gpus
        full = _run([smi])
        if full and full.returncode == 0:
            for line in _decode(full.stdout).splitlines():
                if "CUDA" in line and "Version" in line:
                    info["nvidia_smi_header"] = " ".join(line.replace("|", " ").split())
                    break
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["torch_cuda_build"] = torch.version.cuda
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["device_name"] = props.name
            info["compute_capability"] = f"{props.major}.{props.minor}"
            info["total_memory_gb"] = round(props.total_memory / 1e9, 2)
            free, total = torch.cuda.mem_get_info()
            info["free_memory_gb_at_check"] = round(free / 1e9, 2)
            info["arch_list"] = torch.cuda.get_arch_list()
            info["sm_supported_by_build"] = f"sm_{props.major}{props.minor}" in torch.cuda.get_arch_list()
            info["bf16_supported"] = torch.cuda.is_bf16_supported()
            info["cudnn_version"] = torch.backends.cudnn.version()
    except ImportError:
        info["torch_version"] = None
    return info


def collect_environment(include_packages: bool = True) -> dict[str, Any]:
    env: dict[str, Any] = {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "system": system_info(),
        "gpu": gpu_info(),
        "git": git_info(),
    }
    if include_packages:
        env["packages"] = package_versions()
    return env
