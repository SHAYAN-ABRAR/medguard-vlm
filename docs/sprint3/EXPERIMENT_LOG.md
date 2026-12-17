# Sprint 3 experiment log

All runs are **exploratory development** runs (tracker phase `development`; smoke tests `debug`). Run directories are under `experiments/runs/` (git-ignored, sample-level); the tracker appends every run to `experiments/registry.csv`.

## 1. Analysis plan, fixed 2026-12-17 before any Sprint 3 result was computed

| Item | Fixed choice |
|---|---|
| Claims | The primary model (Qwen3-VL-2B, bf16) answers L1 with the polarity's abnormal answer (pilot definition). Error = the reference answer does not assert the abnormality ("unsupported") |
| Data | VQA-RAD: the pilot's calibration partition only (262 questions). SLAKE: `slake_dev_a` for exploration; `slake_dev_b` for **one** replication, analysed once with the committed analysis code |
| E0–E7 | E0 2B log-odds; E1 4B log-odds; E2 BiomedCLIP margin; E3 E0+E2; E4 E0+E1; E5 E0+E1+E2; E6 semantic entropy (T = 1.0, 15 samples); E7 mean of L1 and L2 log-odds (pilot's fixed second look) |
| Fitting | Logistic regression (default L2), features standardized inside training folds; grouped 5-fold cross-fitting, 10 fold assignments averaged; groups = VQA-RAD case groups, SLAKE near-duplicate image groups |
| Metrics | AUROC and AUPRC for detecting unsupported claims, cross-fitted log-loss, Brier score, error rate among the 70% of claims kept; 95% cluster-bootstrap intervals (1,000 replicates) |
| BiomedCLIP score | Mean margin over the three prompt families in `configs/sprint3/biomedclip_prompts.yaml`; families and synonyms are sensitivity analyses only |
| 4B precision | int8 if it loads, its warm L1 latency is at most 2× NF4's and its peak GPU memory is at most 7,000 MB; otherwise NF4. Decided on cost and feasibility only, never on accuracy |
| Confidently unsupported | Unsupported 2B claims in the top third of L1 log-odds among the pool's claims, whose 15 semantic-entropy samples all repeat the abnormal answer |
| **Decision gate** | A source shows *credible exploratory incremental value* only if (1) on the pooled exploration set (VQA-RAD dev + SLAKE dev_a), adding it to E0 lowers cross-fitted log-loss with a 95% interval above 0, **and** (2) on `slake_dev_b` the point estimate of that reduction is also above 0. AUROC and selective-risk differences are secondary |

## 2. Runs

| When (UTC) | Run | Phase | What | Outcome |
|---|---|---|---|---|
| 2026-12-17 17:06 | `…sprint3_biomedclip__slake_dev_a+vqa_rad_dev__smoke_469d16` | debug | BiomedCLIP plumbing, 5 questions per pool | Worked; not evidence |
| 2026-12-17 17:06 | `20261217T170631Z_sprint3_qwen2b_bf16__vqa_rad_dev+slake_dev_a+slake_dev_b_ee641f` | development | 2B: L1 on 812 questions; L2, L3, semantic entropy on its 555 claims | 0 failed operations; 22 min |
| 2026-12-17 17:29 | `20261217T172924Z_sprint3_biomedclip__vqa_rad_dev+slake_dev_a+slake_dev_b_b500b7` | development | BiomedCLIP on 812 questions | 0 failed; 25 s after a 10 s load |
| 2026-12-17 17:46 | `20261217T174658Z_sprint3_qwen4b_nf4__vqa_rad_dev__quant_feasibility_cc6b26` | development | 4B NF4: 40 VQA-RAD dev questions, processed twice | 0 failed |
| 2026-12-17 17:47 | `20261217T174758Z_sprint3_qwen4b_int8__vqa_rad_dev__quant_feasibility_7a1245` | development | 4B int8: the same 40 questions, processed twice | 0 failed |

| 2026-12-17 17:50 | `20261217T175006Z_sprint3_qwen4b_int8__vqa_rad_dev+slake_dev_a+slake_dev_b_584321` | development | 4B int8 (primary): L1 on 812 questions | 403 claims; 0 failed; 8.1 min |
| 2026-12-17 17:58 | `20261217T175841Z_sprint3_qwen4b_nf4__vqa_rad_dev+slake_dev_a+slake_dev_b_08b2b5` | development | 4B NF4 (sensitivity): L1 on 812 questions | 375 claims; 0 failed; 5.1 min |

**Deviation (4B precision).**
- **Problem.** The fixed rule said "warm L1 latency at most 2× NF4's" without naming the statistic. int8 passes on means (0.768 s vs 0.401 s, 1.92×) and fails on medians (0.831 s vs 0.409 s, 2.03×). Peak GPU memory was 4,879 MB, so that criterion passes.
- **Resolution.** Rather than choose the statistic after seeing the numbers, **both precisions were run on every pool**. int8 is reported as primary, because the cost framework budgets with means and int8 is closer to the unquantized model. NF4 is a quantization-sensitivity analysis.
