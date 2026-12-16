# Environment report

Generated 2026-12-16T04:05:10+00:00 by `scripts/check_environment.py`. Values are measured on this machine.

## Hardware

| Item | Value |
|---|---|
| OS | Windows-11-10.0.26300-SP0 |
| CPU | 13th Gen Intel(R) Core(TM) i7-13620H (10 cores / 16 threads) |
| RAM | 16.79 GB total, 3.39 GB available at check |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU, 8151 MiB, compute capability 12.0 |
| Driver / CUDA (UMD) | NVIDIA-SMI 610.91 KMD Version: 610.91 CUDA UMD Version: 13.3 |
| Free VRAM at check | 7.39 GB |
| WSL | not installed |

### Disks

| Mount | Total GB | Free GB |
|---|---|---|
| C:\ | 328.0 | 37.0 |
| D:\ | 157.3 | 22.7 |
| G:\ | 536.9 | 111.1 |

Repository drive free: 22.7 GB.

## Software

- Python 3.12.13 (`D:\MedGuard VLM\.venv\Scripts\python.exe`)
- torch 2.14.1+cu130 (CUDA build 13.0); CUDA available: True; arch list sm_75, sm_80, sm_86, sm_90, sm_100, sm_120; bf16 supported: True
- git: git version 2.53.0.windows.2; repository commit: none yet

| Package | Version |
|---|---|
| torch | 2.14.1+cu130 |
| torchvision | 0.29.1+cu130 |
| transformers | 5.27.1 |
| accelerate | 1.16.0 |
| huggingface_hub | 2.7.0 |
| bitsandbytes | 0.51.0 |
| safetensors | 0.8.0 |
| tokenizers | 0.23.3 |
| numpy | 2.5.4 |
| pandas | 3.1.2 |
| scipy | 1.18.1 |
| scikit-learn | 1.10.0 |
| pillow | 13.0.0 |
| imagehash | 5.0.3 |
| pydicom | 3.0.2 |
| pyyaml | 6.0.4 |
| requests | 2.34.2 |
| matplotlib | 3.11.2 |
| pytest | 9.2.0 |
| psutil | 7.2.2 |

## Credentials (presence only, values never read into reports)

| Source | Status |
|---|---|
| huggingface_token_configured | False |
| physionet_http_credentials | none |
| physionet_cli_credentials | none |
| medguard_authorized_restricted_env | False |
| ollama_on_path | True |

## GPU smoke test

| Check | Result |
|---|---|
| bf16_matmul_4096_finite | True |
| bitsandbytes_nf4_rel_error | 0.0948 |
| bitsandbytes_int8_rel_error | 0.0087 |

## Constraints that shaped the implementation

- 8 GB VRAM: models up to ~4 B parameters in bf16, larger ones only quantised (NF4/int8 verified on this GPU when the smoke test is run).
- Low free RAM at inspection: models are loaded one at a time and unloaded explicitly.
- Disk: large downloads (PMC-VQA images ~21 GB, MIMIC-CXR-JPG ~612 GB) need researcher approval and a disk plan; the downloader refuses when free space is insufficient.
- Blackwell (sm_120) requires CUDA 12.8+ wheels; torch cu130 wheels are installed.
