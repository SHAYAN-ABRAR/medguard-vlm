# Research handoff: MedGuard-VLM, Phase A and feasible Phase B

**Date:** 2026-12-16
**From:** Claude Code (implementation)
**To:** Shayan Abrar (principal researcher)

All numbers here are aggregate. Nothing in this document is patient-level, and no restricted data was touched.

## Summary

- **Infrastructure (Phase A) is in place.**
  - 8-dataset registry with licence and access checks
  - unified schema, 8 adapters, validator
  - artificial fixtures for every dataset
  - privacy guards
  - 199 passing unit tests
- **The research pilot was run once, as pre-specified.**
  - **Question:** does adaptive rechecking keep fewer *unsupported abnormality claims* than calibrated confidence or a fixed second look?
  - **Design:** held-out VQA-RAD train-split claims; same fraction kept and same number of model calls for every method.
  - **Result:** **no detectable difference.** Primary difference +0.008, 95% CI −0.037 to +0.048, and every other comparison is also inconclusive. **No novelty claim is made, and the result does not support one.**
- **Blockers:**
  - PhysioNet credentialing for the five credentialed datasets;
  - MedGemma's gated terms;
  - your approval for the 21 GB PMC-VQA image download.
- **None of the published comparison methods (B5) can be reproduced as published today:**
  - ReXTrust has no released code and needs MIMIC-CXR;
  - CoEV's code is unreleased (its repository is an empty placeholder);
  - Wienholt et al.'s pipeline uses hosted GPT models and has no code licence.
- **Recommended next milestone:** a pre-registered pilot v2 on *fresh* held-out data, with a stronger model and looks that change the visual evidence. Run discrete semantic entropy (B2) as a matched-budget arm, and report token and latency budgets alongside calls. Several choices below need your decision first.

## What was implemented

Module-by-module status is in [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md). In short:

| Area | State |
|---|---|
| Environment, registry, access checks, safe downloads, schema, adapters, validation | Built, run on public data, unit-tested |
| Restricted-data adapters (MIMIC-CXR-JPG, Chest ImaGenome, ReXVal, VinDr-CXR, MedVH) | Built and tested on artificial fixtures only; refuse real data without explicit local authorization |
| Local VLM inference (Qwen3-VL-2B-Instruct), looks, calibration, selection policies, selective-prediction metrics, cluster bootstrap | Built and run in the pilot |
| B2 discrete semantic entropy (clustering documented, budgets 2/3/5/10/15) | Built and unit-tested this session, not yet run |
| §12 synthetic claim errors (six error types, labelled synthetic, kept apart from natural errors) | Built and unit-tested this session |
| §11 claim representation | Data structure only; no free-text claim extractor yet |
| B3 visual verification, B4 evidence fusion, correction | Not started |

## What was executed

| Run | Phase | Status | Purpose |
|---|---|---|---|
| `20261216T035233Z_…slake_pipeline_test__mock_2427bc` | debug | completed | Plumbing with the mock model |
| `20261216T035247Z_…slake_pipeline_test_6ae35a` | debug | **partial (failed)** | First SLAKE pipeline test. All 24 items failed: an unquoted YAML `yes` was read as boolean `true`. Kept on record; led to protocol amendment 1.0.1 |
| `20261216T035336Z_…slake_pipeline_test_14a356` | debug | completed | SLAKE pipeline test after the fix (**not evidence**) |
| `20261216T035443Z_…vqa_rad_41d492` | **pilot** | completed | The research pilot: 563 questions, 1,255 model calls, 0 failures, 5.8 min |

The frozen config, the protocol and the question pool still match the SHA-256 hashes recorded at run time ([EXPERIMENT_CONFIGS.json](EXPERIMENT_CONFIGS.json)). Other checks run: environment GPU test, model smoke test, live dataset access, synthetic and real validation, full test suite ([TEST_REPORT.md](TEST_REPORT.md)).

## Aggregate results of the pilot

Full write-up: [docs/pilot/PILOT_RESULTS.md](../pilot/PILOT_RESULTS.md). Protocol: [docs/PILOT_PROTOCOL.md](../PILOT_PROTOCOL.md) v1.0.1, frozen before any pilot inference.

**Setup.**
- **Error type:** the model asserts an abnormality that VQA-RAD's reference answer does not support.
- **Model:** Qwen3-VL-2B-Instruct, local, greedy.
- **Data:** official VQA-RAD **train** split only, split by case group into a calibration half and an evaluation half.
- **Held-out claims:** 182 (92 case groups), of which 49.5% are unsupported.

| Method (calls per claim) | Unsupported among kept claims at 70% kept | AUROC |
|---|---|---|
| Keep everything (1) | 0.495 | 0.500 |
| Calibrated confidence (1) | 0.474 [0.363, 0.598] | 0.604 [0.493, 0.695] |
| Fixed second look (2) | 0.455 [0.346, 0.589] | 0.633 [0.444, 0.730] |
| Adaptive rechecking (2) | 0.463 [0.345, 0.589] | 0.622 [0.509, 0.721] |
| Random rechecking, control (2) | 0.458 [0.353, 0.581] | 0.622 [0.503, 0.713] |
| Recheck everything (3) | 0.447 [0.330, 0.572] | 0.641 [0.511, 0.739] |

**Primary comparison.** Adaptive minus fixed second look: **+0.008 [−0.037, +0.048], inconclusive.**

**Secondary comparisons.** All inconclusive, including adaptive minus random allocation: +0.005 [−0.032, +0.031].

**Findings.**
- The first-look confidence signal is weak (AUROC 0.60).
- Extra looks at other resolutions mostly repeat the first: look-to-look correlation is 0.78–0.84.
- At equal calls the fixed second look used 32% more prompt tokens and 24% more latency than adaptive rechecking. The budget unit was calls, so token and latency costs were not matched.

## Successes

- An end-to-end, pre-registered comparison at matched coverage and matched calls, with honest uncertainty. Changing the model, the looks or the data is now a configuration change.
- Local inference on the 8 GB laptop GPU: about 0.26 s per call and 4.3 GB peak memory.
- **Integrity checks found real problems before they could bias results:**
  - VQA-RAD's official train and test splits share **202 of 314 images**;
  - SLAKE's splits share 298 of 642;
  - a YAML boolean trap;
  - a path-containment bug.

## Failures and fixes (all kept on record)

| What failed | Effect | Fix |
|---|---|---|
| Unquoted `yes` in the YAML config read as boolean | First SLAKE pipeline test failed (run kept as `partial`) | Values quoted; the runner type-checks them; protocol amendment 1.0.1 (no pilot run affected) |
| Download path check compared strings | A symlink or junction to a sibling folder could escape the data root | Check is now component-wise (`is_relative_to`), with a regression test |
| Validator reported PASS when it had inspected nothing | Overstated image checks for DICOM-only or image-less datasets | Now NOT_APPLICABLE; real-data report re-generated |
| Access report said PMC-VQA "Downloaded" | Only the ~49 MB question tables are on disk, not the images | Report now says PARTIAL and lists the missing archives; test added |
| MedGemma config list split one entry on a comma | Training-data field held a stray number | Entry quoted |
| Figure labels overlapped data | Hard-to-read figures | Legend and count labels moved; figures re-rendered and checked |
| Published-method check: CoEV repository | Empty placeholder (one commit, no licence, no code) | Recorded as not reproducible; nothing substituted |

## Blockers

| Blocker | Blocks | Who can resolve |
|---|---|---|
| PhysioNet credentialing, CITI training and per-dataset DUAs (all probes return HTTP 403 without credentials) | MIMIC-CXR-JPG, Chest ImaGenome, ReXVal, VinDr-CXR, MedVH; hence report-level hallucination work and ReXTrust-style comparisons | You |
| MedGemma (HAI-DEF terms, gated on Hugging Face) | A medical-domain model arm | You: accept the terms, then run `hf auth login` in your own terminal |
| PMC-VQA images, about 21.2 GB | A larger public held-out set | Your approval (free disk: D: about 22 GB, G: about 103 GB) |
| Published methods (B5) not reproducible as published | Head-to-head comparison with ReXTrust, CoEV and Wienholt DSE | Code releases by their authors, or your approval of clearly labelled reimplementations |
| Free-text claim extraction not built | Report-level claims (§11) | Implementation; RadGraph surveyed |

## Exact commands

Run from the repository root with `.venv/Scripts/python.exe`:

```bash
# environment and access
.venv/Scripts/python.exe scripts/check_environment.py --gpu-test
.venv/Scripts/python.exe scripts/check_dataset_access.py            # live probes
.venv/Scripts/python.exe scripts/check_models.py --smoke
.venv/Scripts/python.exe scripts/download_datasets.py --dry-run
# synthetic end-to-end
.venv/Scripts/python.exe scripts/make_synthetic_fixtures.py
.venv/Scripts/python.exe scripts/prepare_datasets.py --synthetic
.venv/Scripts/python.exe scripts/validate_datasets.py --synthetic
# public data
.venv/Scripts/python.exe scripts/prepare_datasets.py
.venv/Scripts/python.exe scripts/validate_datasets.py
# pilot (protocol v1.0.1)
.venv/Scripts/python.exe scripts/build_pilot_claims.py
.venv/Scripts/python.exe scripts/run_baseline.py --pool slake_pipeline_test   # plumbing only
.venv/Scripts/python.exe scripts/run_baseline.py --pool vqa_rad
.venv/Scripts/python.exe scripts/evaluate.py --run 20261216T035443Z_pilot_fp_abnormality_claims__vqa_rad_41d492
.venv/Scripts/python.exe scripts/generate_figures.py --run 20261216T035443Z_pilot_fp_abnormality_claims__vqa_rad_41d492
# tests
.venv/Scripts/python.exe -m pytest
```

## Dataset access

| Dataset | Status | Licence | Role |
|---|---|---|---|
| VQA-RAD | Local (complete) | CC0 1.0 | Pilot data (train split only); test split untouched |
| SLAKE, pinned to `a9083ce6c34ac3ffb17671a605962924d8a8f9e9` at https://huggingface.co/datasets/BoKelvin/SLAKE | Local (complete) | CC BY 4.0 | Local pipeline test only, as you instructed |
| PMC-VQA | **Partial** (question tables, about 49 MB; images not downloaded) | CC BY-SA (version not stated) | Candidate held-out source; image download needs approval |
| MIMIC-CXR-JPG 2.1.0 (about 612 GB) | BLOCKED_PENDING_AUTHORIZATION | PhysioNet Credentialed 1.5.0 + DUA | Report-level work; needs a subset plan |
| Chest ImaGenome 1.0.0 | BLOCKED_PENDING_AUTHORIZATION | as above | Localization |
| ReXVal 1.0.0 | BLOCKED_PENDING_AUTHORIZATION | as above | Radiologist error annotations |
| VinDr-CXR 1.0.0 (about 206 GB) | BLOCKED_PENDING_AUTHORIZATION | as above | Boxes, findings |
| MedVH 1.0.1 | BLOCKED_PENDING_AUTHORIZATION | as above | Hallucination benchmark |

Details: [DATASET_ACCESS_REPORT.md](DATASET_ACCESS_REPORT.md), [DATASET_INVENTORY.csv](DATASET_INVENTORY.csv), [DATASET_VALIDATION_REPORT.md](DATASET_VALIDATION_REPORT.md).

## Model compatibility

| Model | Status | Notes |
|---|---|---|
| Qwen/Qwen3-VL-2B-Instruct @ `89644892…` | Available, cached, smoke test passed | Apache-2.0; training data undisclosed, so contamination with VQA-RAD cannot be ruled out |
| google/medgemma-1.5-4b-it | BLOCKED_PENDING_AUTHORIZATION | Gated; trained on VQA-RAD, SLAKE and MIMIC-CXR, so contaminated for those |
| Qwen/Qwen3-VL-4B-Instruct | Available (ungated), not downloaded | Step-up candidate; quantization would be needed on 8 GB and changes log-probabilities |
| StanfordAIMI/CheXOne | Available, needs your decision | CC BY-NC 4.0; trained on VQA-RAD, SLAKE and PMC-VQA |
| CheXagent-2, LLaVA-Med 1.5, Qwen2.5-VL-3B, MedGemma-2-E4B, RadVLM | Not selected or blocked | Old pinned frameworks, research-only licences, VRAM, or PhysioNet weights |

Details: [MODEL_COMPATIBILITY_REPORT.md](MODEL_COMPATIBILITY_REPORT.md) and [docs/PRETRAINING_CONTAMINATION_REGISTER.md](../PRETRAINING_CONTAMINATION_REGISTER.md).

## Scientific limitations

- **One exploratory run.** Small sample (182 claims), one general-domain 2B model, three hand-chosen looks that change only resolution.
- **A proxy for hallucination.** Closed yes/no answers checked against VQA-RAD's clinician-written answers. Nobody adjudicated the model's claims against the images.
- **Unreviewed polarity rules.** Question polarity is rule-based and audited by the agent only; [the audit CSV](../pilot/polarity_audit_vqa_rad_train.csv) needs your review.
- **No patient identifiers in VQA-RAD.** Case groups are the finest unit, so patient-level separation cannot be claimed.
- **Possible pretraining contamination.** The model's training data is undisclosed.
- **Official-split image overlap.** VQA-RAD's official test split shares most images with train, so any future test-split result must handle that overlap.
- **The pilot's evaluation half is used up.** Any method changed after seeing these results needs data not yet seen.
- **ECE intervals are not reliable.** Treat them as descriptive only.

## Data governance status

- **No restricted data was downloaded, read or processed.**
- **Inference was local**, with telemetry disabled and no hosted model APIs.
- **Only aggregate files are committed:**
  - per-sample outputs (`experiments/runs/`, `results/**/per_sample*`), manifests, raw data, logs and checkpoints are git-ignored;
  - git is initialized with **no commits yet**, and nothing has been pushed or published.
- **New this session:**
  - `.claude/settings.json` stops Claude Code's file tools from reading the restricted data folders, `docs/local_only`, `.env` and credential files;
  - it also forces `MEDGUARD_AUTHORIZED_RESTRICTED_ENV=0` inside Claude Code sessions, so the restricted adapters refuse real data there;
  - it takes effect from the next Claude Code session.
- **Remaining gap:** these deny rules do not cover shell commands. For a hard boundary, keep restricted data outside the repository (point `MEDGUARD_RESTRICTED_DATA_ROOT` at, for example, a folder on G:). Add a matching absolute deny rule in `.claude/settings.local.json`, or turn on Claude Code's sandbox for shell commands.

<a id="decisions-needing-approval"></a>
## Decisions needing approval

1. **What to do after the inconclusive pilot.** Options, which can be combined:
   - **(a) A stronger model.**
     - Qwen3-VL-4B: ungated; needs 8-bit or 4-bit quantization on 8 GB.
     - MedGemma 1.5 4B, after you accept its terms. It is contaminated for VQA-RAD and SLAKE.
   - **(b) Looks that change the evidence rather than the resolution:** crops, or masking the region a claim refers to. The closest published work is CoEV, which must be compared before any novelty statement.
   - **(c) B2 semantic entropy as an extra arm.** Budgets 2 and 3 match the pilot's call budgets. It must be pre-registered: adding it to the spent evaluation half would be post hoc.
   - **(d) Token- and latency-matched budgets** reported next to calls.

   **Recommendation:** pre-register pilot v2 with (a) + (b) + (c) + (d) on fresh data (decision 2).
2. **Fresh held-out data, needed in every case.** The pilot used 182 claims. Halving the confidence interval (from about ±0.04 to ±0.02) needs roughly four times as many claims, about 700; VQA-RAD's train split alone cannot supply them. Options:
   - **PMC-VQA:** approve the 21.2 GB image download. Its multiple-choice format needs new polarity rules.
   - **SLAKE as research data:** currently pipeline-test-only by your instruction, and its splits overlap.
   - **MIMIC-based VQA** after credentialing.
   - **The VQA-RAD official test split:** this is Phase C and image-overlapping, so not recommended for development.
3. **MedGemma.** Accept the HAI-DEF terms and log in locally (never paste the token into a chat).
4. **PhysioNet.** Credentialing, training and DUAs. For MIMIC-CXR-JPG (612 GB), choose a subset strategy, such as reports plus a few thousand images, on G:.
5. **CheXOne.** Use it or not? It is non-commercial and contaminated on all three public datasets. Recommendation: not for evaluation on them.
6. **Polarity audit.** Review `docs/pilot/polarity_audit_vqa_rad_train.csv`, and confirm the pre-specified all-organ primary population.
7. **Published baselines (B5).** Approve "related work, not reproduced" for now, and allow clearly labelled "<method>-inspired" reimplementations only where the paper specifies enough. CoEV and ReXTrust currently do not.
8. **Software licence and a first git commit.** No licence is chosen, and nothing is committed yet.
9. **Restricted-data location and Claude Code sandbox.** Approve moving the restricted root outside the repository, and consider enabling the shell sandbox.

## Recommended next implementation milestone

These steps need no approval and consume no held-out evidence; tests and the SLAKE pipeline test exercise them:
1. **Region-based looks:** a cropping look and an evidence-masking look.
2. **B2 sampling runner:** temperature sampling, polarity clustering, nested budgets.
3. **Budget accounting:** tokens and latency reported alongside calls.
4. **A protocol v2 draft** for you to freeze.

Running v2 waits on decisions 1 and 2.
