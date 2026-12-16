# Pilot audit: protocol v1.0.1 (completed, frozen)

Audit date: 2026-12-16 (Sprint 2). This audit changes no pilot file and no pilot number. Results: [docs/pilot/PILOT_RESULTS.md](../pilot/PILOT_RESULTS.md). Protocol: [docs/PILOT_PROTOCOL.md](../PILOT_PROTOCOL.md).

## Immutable reference

| Item | Value |
|---|---|
| Git tag | `pilot-v1.0.1`: annotated tag object `7b58bc0…`, pointing at commit `e50a05ca2d05d7e90929766baf78552b2e9b93ff`; pushed to the private remote |
| Run | `20261216T035443Z_pilot_fp_abnormality_claims__vqa_rad_41d492` (phase `pilot`, status completed, 0 failures, 0 warnings) |
| Caveat | The run predates the first git commit (`run.json`: `git_commit` null, `git_dirty` true), so git cannot prove the code state at run time. The SHA-256 hashes of config, protocol and question pool, recorded by the run itself, still match the tagged files (below) |

## Data

| Item | Value |
|---|---|
| Dataset | VQA-RAD (OSF project 89kps; files dated 2018-06-13). Licence CC0 1.0 |
| Raw files | 317 files, 18,731,608 bytes. `VQA_RAD Dataset Public.json` sha256 `948b7156059b864c…`; 315 images, each hashed in `_download_manifest.json` (sha256 `686f89d7bd85049e…`) |
| Split used | Official **train** split only; the official test split was never read by pilot code |
| Question pool | `data/manifests/pilot_fp_question_pool_vqa_rad.jsonl`, sha256 `95ec56c5ad42ccbeaf4cca402b8a4d7a2d46f6dd9fde8120fc71e22f04b1a80a` (563 questions) |
| Partition assignment | `data/manifests/vqa_rad_pilot_partitions.json`, sha256 `74bf5932f1fb07bc52db5e1d5276c70050f449927377f6e322acd092f6ec289f`. Seed 20261214, 50/50 by MedPix case group (union-find over case links, so no image straddles partitions) |
| Calibration / evaluation | 262 / 301 questions; 164 / 182 claims; 84 / 92 case groups with claims |

The two manifest files are git-ignored because they list sample-level identifiers. Their hashes above are the lock. Regenerating them with `scripts/build_pilot_claims.py` must reproduce the same hashes.

## Model and inference

| Item | Value |
|---|---|
| Model | Qwen/Qwen3-VL-2B-Instruct @ `89644892e4d85e24eaac8bacfd4f463576704203`, bf16, SDPA attention, `use_kernels=False`, offline (`HF_HUB_OFFLINE=1`) |
| Decoding | Greedy, `max_new_tokens` 8, candidate answers `"yes"`/`"no"` (first-step log-probabilities, log-sum-exp over surface forms) |
| L1 | `{question}\nAnswer with one word: yes or no.`; longest side capped at 768 px |
| L2 | `Look carefully at the image before answering.\nQuestion: {question}\nReply with only 'yes' or 'no'.`; resized to exactly 1,024 px |
| L3 | `You are reviewing a radiology image.\n{question}\nRespond with yes or no only.`; resized to exactly 512 px |
| Claim | L1's parsed answer equals the abnormal answer. Score z = lp(abnormal) − lp(normal) |
| **Determinism, re-checked in Sprint 2** | Re-running L1 on all 262 calibration questions reproduced **262/262 answers and every log-odds exactly** (maximum difference 0.0) |

## Polarity rules, calibration, bootstrap

- **Polarity rules.** `src/claim_extraction/abnormality_polarity.py`, rules version `2026-12-16.2`, sha256 `00bb145a…`; they read the question text only. Audit: [POLARITY_AUDIT_REPORT.md](POLARITY_AUDIT_REPORT.md).
- **Calibration.** Platt scaling with target smoothing, fitted by Newton–Raphson (`src/calibration/platt.py`, sha256 `d182be56…`). Maps:
  - P1 on z1, P2 on mean(z1, z2), P3 on mean(z1, z2, z3), fitted on calibration claims only.
  - Fitted P1 slope: 0.268.
  - The policy-aware variant C' was a pre-specified sensitivity analysis.
- **Bootstrap.**
  - Calibration and evaluation case groups were resampled independently, 2,000 replicates.
  - Calibrators were refitted in every replicate; random allocation used 100 draws per replicate; 95% percentile intervals; seed 20261216.
  - 0 replicates were skipped.
  - Code: `evaluation/bootstrap.py` (`6ee5fba2…`), `evaluation/pilot_analysis.py` (`48c9f3c1…`).
- **Decision rule (pre-specified).** A difference counts "in favour" only if its 95% interval excludes 0; otherwise it is "inconclusive".

## Hardware and software

Hardware: NVIDIA GeForce RTX 5060 Laptop GPU (8 GB, compute capability 12.0, driver 610.91); Intel i7-13620H (10 cores); 16.8 GB RAM; Windows 11.

Software: Python 3.12.13, torch 2.14.1+cu130, transformers 5.27.1, accelerate 1.16.0, numpy 2.5.4, scikit-learn 1.10.0, scipy 1.18.1, bitsandbytes 0.51.0, Pillow 13.0.0. Timing: model load 11.5 s; 1,255 calls in 333.7 s of wall time.

## Raw aggregate results (unchanged)

| File | sha256 |
|---|---|
| `results/pilot/<run>/summary.json` | `b8657951040ce0308667325a3a20345e856041833dd41d7374f4958e92bb1724` |
| `results/pilot/<run>/metrics.csv` | `5993ff55176482198c3137879eeff7b8ced5c11ab8f0d93419fc0f2e9e6dcf4b` |
| `results/pilot/<run>/differences.csv` | `a25c85cf1cae7236637cedc7a8b87209ea9ab5c39036adade5948a1765f0f7f1` |
| `experiments/runs/<run>/looks.jsonl` (git-ignored, sample-level) | `15a3a18b90c63ca4a007dd9ee1d3032264049fcbb744db1fafdf13595b7d313d` |

**Primary comparison.** Adaptive minus fixed second look, at 70% of claims kept: **+0.008 [−0.037, +0.048], inconclusive.** All other pre-specified comparisons are inconclusive too.

## Known limitations

These are the limitations in PILOT_RESULTS.md §5, plus what this audit found:
- One run, n = 182 held-out claims, one 2B general model, three looks that change only resolution.
- A yes/no proxy for hallucination, checked against clinician-written reference answers. These are not adjudications of the model's own claims.
- **Polarity rules.**
  - The agent found no clear misclassification in 181 of the 475 question patterns used; 294 were not examined individually.
  - The researcher's review is pending.
- **No patient identifiers.** VQA-RAD has none; the case group is the finest unit.
- **Possible pretraining contamination.** Qwen3-VL's training data is undisclosed.
- **ECE.** Its percentile intervals are unreliable.
- **Budget unit.** Budgets were matched in calls only; the fixed second look used 32% more prompt tokens than adaptive rechecking.
- **Split overlap.** VQA-RAD's official train and test splits share 202 of 314 images.
- **Spent evaluation half.** The pilot evaluation partition is spent. Sprint 2 used only the calibration partition.

No corrected re-analysis has been made. If the polarity review finds misclassified questions, a re-analysis excluding them will be reported separately, labelled a sensitivity analysis, and the original numbers will stand.
