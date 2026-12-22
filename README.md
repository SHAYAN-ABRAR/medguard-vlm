# MedGuard-VLM

Research prototype for detecting unsupported claims made by medical vision-language models (VLMs) and deciding which claims to keep. Working title: *Budget-Adaptive, Evidence-Grounded Hallucination Detection with Calibrated Selective Prediction in Medical Vision-Language Models*.

> **Not a clinical tool.** Nothing here is validated for patient care. The methodology is provisional, and no novelty is claimed. The one comparison run so far was inconclusive (see below).

## Status (2026-12-16)

| Phase | State |
|---|---|
| A: infrastructure | Done. 8-dataset registry with license and access checks, schema, adapters, validation, synthetic fixtures, tests |
| B: feasible pilot | Done for one error type on public data. **All pre-specified comparisons inconclusive.** See [docs/pilot/PILOT_RESULTS.md](docs/pilot/PILOT_RESULTS.md) |
| C: large-scale training or final test-set evaluation | Not started; needs the principal researcher's approval |

Start with [docs/handoff/RESEARCH_HANDOFF.md](docs/handoff/RESEARCH_HANDOFF.md): what ran, what failed, what is blocked, and the decisions that need approval.

**Sprint 2 (2026-12-16):** pilot frozen as git tag `pilot-v1.0.1`; evidence-diversity, model and PMC-VQA feasibility work on development data only. Start with [docs/sprint2/RESEARCH_HANDOFF_V2.md](docs/sprint2/RESEARCH_HANDOFF_V2.md).

**Sprint 3 (2026-12-17):** independent evidence (Qwen3-VL-4B, BiomedCLIP) for the primary model's claims, on VQA-RAD development data and a new SLAKE development pool; exploratory only. Start with [docs/sprint3/RESEARCH_HANDOFF_V3.md](docs/sprint3/RESEARCH_HANDOFF_V3.md).

**Sprint 4 (2026-12-22): STOP/PIVOT.** Escalating uncertain questions from the 2B to the 4B did not beat using the 4B directly. SLAKE's answers turned out to be largely predictable without the image, which also corrects a Sprint 3 result. Start with [docs/sprint4/RESEARCH_HANDOFF_V4.md](docs/sprint4/RESEARCH_HANDOFF_V4.md).

**Pilot in one line.** On VQA-RAD's official training split, with Qwen3-VL-2B-Instruct running locally, we compared three ways of choosing which abnormality claims to keep:
- calibrated confidence;
- a fixed second look;
- adaptive rechecking.

Each was scored by the error rate among kept claims at the same fraction of claims kept and the same number of model calls. None differed from the others with 95% confidence (primary comparison, adaptive minus fixed second look: +0.008, 95% CI −0.037 to +0.048).

## Setup

Tested on Windows 11, Python 3.12, one RTX 5060 Laptop GPU (8 GB). Exact versions are in [requirements-lock.txt](requirements-lock.txt).

```bash
uv venv --python 3.12 .venv
# PyTorch first, from the index that matches the GPU (RTX 50-series needs a CUDA >= 12.8 build):
uv pip install --python .venv/Scripts/python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

Copy `.env.example` to `.env` only if you need gated models or PhysioNet data, and fill it in locally. Never commit it, and never paste its values into a chat assistant.

## Commands

Run every script with the project interpreter (`.venv/Scripts/python.exe scripts/<name>.py`). Reports land in `docs/handoff/`.

| Script | What it does |
|---|---|
| `check_environment.py [--gpu-test]` | Hardware, drivers, packages, disk; GPU dtype test |
| `list_datasets.py [--json]` | Dataset registry with access category and local status |
| `check_dataset_access.py` | Probes every dataset's access (licence, gating, credentials); `--offline` skips network and overwrites the live report |
| `download_datasets.py --dry-run` | Download plan with sizes; real downloads above 2 GB need `--approve-large-download` |
| `download_models.py --model <key> [--dry-run]` | Ungated model weights at pinned revisions |
| `make_synthetic_fixtures.py` | Regenerates the artificial fixtures in `data/synthetic_fixtures/` |
| `prepare_datasets.py [--synthetic]` | Converts downloaded data to the unified schema and writes manifests |
| `validate_datasets.py [--synthetic]` | Integrity and leakage checks (duplicates, overlaps, corrupt images) |
| `check_models.py --smoke` | Model licences, gating, VRAM fit, one local smoke inference |
| `build_pilot_claims.py` | Pilot question pools, partitions and polarity audit |
| `run_baseline.py --pool vqa_rad` | Pilot inference (local only, ~6 min on the 8 GB GPU) |
| `evaluate.py --run <experiment_id>` | Pre-specified pilot analysis with cluster bootstrap |
| `generate_figures.py --run <experiment_id>` | Aggregate figures for a run |
| `run_verification_ops.py` | Sprint 2: every verification operation on the development partition (refuses the spent pilot evaluation half) |
| `analyze_evidence.py --run <experiment_id>` | Sprint 2: costs, semantic entropy, evidence diversity, acquisition policies |
| `build_slake_dev_pool.py` | Sprint 3: locked SLAKE development pool (train + validation, near-duplicate image groups, `dev_a`/`dev_b`) |
| `run_sprint3_evidence.py --source qwen2b\|qwen4b\|biomedclip --pools ...` | Sprint 3: one evidence source over development pools (refuses spent and test data) |
| `analyze_sprint3.py --qwen2b RUN --qwen4b RUN --biomedclip RUN --pools ...` | Sprint 3: E0–E7, complementarity, confidently unsupported claims, BiomedCLIP sensitivity, costs |
| `benchmark_sprint4.py --mode load\|resident\|switch\|batch` | Sprint 4: loading, latency, memory and throughput of both models, with the power state |
| `analyze_sprint4.py`, `recheck_sprint3_gate.py`, `generate_sprint4_figures.py` | Sprint 4: direct models vs the cascade on the same questions, no-image control, gate, figures |
| `plan_fresh_data.py --dataset ... [--synthetic]` | Balanced, patient-separated question pools and image lists from fresh datasets (real data only in the researcher's own terminal) |
| `polarity_review.py export\|summarize` | Researcher review sheet for the polarity rules, and its summary |
| `pmc_vqa_inventory.py`, `inspect_remote_zip.py` | PMC-VQA structure, leakage and heuristic modality counts; remote archive sizes without downloading |

Tests: `.venv/Scripts/python.exe -m pytest` (GPU and network tests are skipped by default).

## Data governance

- **Public data:**
  - VQA-RAD (CC0) is used for the pilot.
  - SLAKE (CC BY 4.0) is pinned to `a9083ce6c34ac3ffb17671a605962924d8a8f9e9` of https://huggingface.co/datasets/BoKelvin/SLAKE and serves only as a local pipeline test.
  - PMC-VQA: only the question tables are downloaded.
- **Credentialed PhysioNet datasets** are `BLOCKED_PENDING_AUTHORIZATION` until the researcher has credentialing, training and a signed DUA: MIMIC-CXR-JPG, Chest ImaGenome, ReXVal, VinDr-CXR and MedVH. Their adapters are tested only on synthetic fixtures, and they refuse real data unless `MEDGUARD_AUTHORIZED_RESTRICTED_ENV=1` is set in an authorized local environment.
- **Local inference only.** No hosted model APIs, and telemetry is disabled.
- **Committed outputs are aggregate numbers only.** Per-sample outputs, raw data, credentials, checkpoints and logs are git-ignored.
- **Claude Code guards.** [.claude/settings.json](.claude/settings.json) blocks Claude Code from reading restricted data folders and credential files. Inside Claude Code sessions it also forces `MEDGUARD_AUTHORIZED_RESTRICTED_ENV=0`. Rules for AI assistants working in this repository are in [CLAUDE.md](CLAUDE.md).

## Layout

```
configs/      datasets/ (registry, one YAML per dataset), models/, baselines/, experiments/
src/          datasets (schema, adapters, download, validation), models, claim_extraction,
              adaptive_inference, calibration, uncertainty, visual_verification, correction, utils
evaluation/   selective-prediction metrics, cluster bootstrap, pilot analysis
scripts/      the CLIs above
tests/        unit tests (synthetic data only)
data/         raw/ interim/ processed/ manifests/ (git-ignored), synthetic_fixtures/ (committed)
docs/         handoff/ (reports), pilot/ (protocol results), PILOT_PROTOCOL.md
results/ figures/ experiments/   run outputs (aggregate files only are committed)
```

## Licence

No software licence has been chosen yet; that decision is the principal researcher's. Each dataset and model keeps its own licence (see `configs/datasets/` and `configs/models/`).
