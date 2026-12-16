# Implementation status

As of 2026-12-16. Status legend:

- **Run**: executed on real public data.
- **Tested**: unit-tested on synthetic or hand-made data, not run on study data.
- **Scaffold**: interface or package only.
- **Blocked**: waiting for authorization or approval.
- **Not started**

## Phase A: infrastructure

| Area | Code | Status | Notes |
|---|---|---|---|
| Environment inspection | `scripts/check_environment.py`, `src/utils/env_info.py` | Run | ENVIRONMENT_REPORT.md; GPU dtype test passes on sm_120 |
| Dataset registry (8 datasets) | `configs/datasets/*.yaml`, `src/datasets/registry.py` | Run | Licence, version, citation and access requirements per dataset; SLAKE pinned to `a9083ce6…`, pipeline test only |
| Access checks | `scripts/check_dataset_access.py`, `src/datasets/access.py` | Run | Credential presence only. 5 PhysioNet datasets are BLOCKED_PENDING_AUTHORIZATION; partial downloads are now reported as partial |
| Safe downloads | `scripts/download_datasets.py`, `src/datasets/download.py` | Run | Checksums, resume, disk check, size threshold, safe archive extraction. A path-containment bug was fixed this session |
| Unified schema | `src/datasets/schema.py` | Tested | Samples, bounding boxes, split normalization, content-free summaries |
| Adapters (8) | `src/datasets/adapters/` | Run for VQA-RAD, SLAKE and PMC-VQA tables; Tested for the 5 restricted datasets | Restricted adapters refuse real data unless the authorization switch is `1` |
| Validation | `scripts/validate_datasets.py`, `src/datasets/validation.py` | Run | Duplicates, missing or corrupt images, split overlap, near-duplicates, annotation validity; NOT_APPLICABLE when nothing was inspected |
| Synthetic fixtures | `src/datasets/synthetic_fixtures.py`, `data/synthetic_fixtures/` | Tested | Artificial layouts of all 8 datasets with injected faults; the validator catches each fault (0 of 56 mismatches) |
| Privacy guards | `src/utils/privacy.py`, `.claude/settings.json`, `.gitignore` | Tested | Redaction, aggregate-only output, telemetry off, Claude Code read-deny rules |
| Run tracking | `src/utils/tracking.py`, `experiments/registry.csv` | Run | Failed and partial runs are kept; phase recorded as pilot, confirmatory, test or debug |

## Phase B: models and pilot

| Area | Code | Status | Notes |
|---|---|---|---|
| Model interface, HF wrapper, mock | `src/models/` | Run | Qwen3-VL-2B-Instruct (bf16, local, offline). The mock model drives the plumbing tests |
| Model compatibility | `scripts/check_models.py`, `configs/models/` | Run | MedGemma 1.5 4B Blocked (gated, terms not accepted); other candidates assessed for licence and VRAM |
| Image preprocessing | `src/preprocessing/images.py` | Run | Pixel caps and exact resize per look |
| Question polarity rules | `src/claim_extraction/abnormality_polarity.py` | Run | Rules version 2026-12-16.2; audit CSV awaits researcher review |
| Claim representation (§11) | `src/claim_extraction/claims.py` | Scaffold | `ClinicalClaim` holds finding, location, laterality, severity, negation, uncertainty, temporal comparison and evidence. **No free-text extractor yet.** RadGraph was surveyed (MIT checkpoints) but not integrated; extraction quality must be evaluated separately from detection |
| Synthetic claim errors (§12) | `src/claim_extraction/synthetic_errors.py` | Tested (new) | 6 error types, deterministic, provenance-labelled, kept apart from natural errors |
| Looks and policies | `src/adaptive_inference/` | Run | Pilot methods A, B, C, R, F, C' with matched call budgets |
| Calibration | `src/calibration/platt.py` | Run | Platt scaling, refitted in every bootstrap replicate |
| Selective metrics and bootstrap | `evaluation/` | Run | Selective risk (fractional ties), AURC, AUROC, ECE, Brier; case-group cluster bootstrap |
| Pilot pipeline | `scripts/build_pilot_claims.py`, `run_baseline.py`, `evaluate.py`, `generate_figures.py` | Run | 563 items, 1,255 calls, 0 failures. Results inconclusive (docs/pilot/PILOT_RESULTS.md) |

## Baselines (configs/baselines/)

| Baseline | Status |
|---|---|
| B0 unverified VLM | Run (pilot) |
| B1 confidence filtering | Token probability and calibrated correctness probability: Run. Verbalized confidence: Not started |
| B2 discrete semantic entropy | Tested (`src/uncertainty/semantic_entropy.py`); budgets 2/3/5/10/15, clustering documented; no sampling run yet |
| B3 independent visual verification | Not started (`src/visual_verification/` is a scaffold); candidates pin old frameworks or are chest-only |
| B4 fixed evidence fusion | Not started; needs B2 and B3 signals |
| B5 published methods | Not reproducible yet. ReXTrust: no code, needs MIMIC-CXR. CoEV: code not released. Wienholt DSE: hosted GPT models, no code licence |

## Not started

- **Answer and report correction:** `src/correction/` is a scaffold.
- **Free-text claim extraction** and its own evaluation.
- **Restricted-data experiments:** blocked pending PhysioNet credentialing.
- **Phase C** (large-scale training, final test-set evaluation): requires approval.
- **Manuscript:** deliberately not started.
