# Independent evidence results: E0–E7 (Sprint 3, task 6)

> **Correction, 2026-12-22 (Sprint 4); wording revised 2026-12-23 (Sprint 5).** The 4B's added value as a verifier, reported below, becomes **inconclusive** once the no-image features (question type, body region, image size) are in the baseline. Its log-loss reduction falls from 0.090 to 0.020 [−0.006, 0.046] on exploration, and from 0.094 to 0.025 [−0.002, 0.048] on SLAKE dev_b. Both intervals include 0, so a small benefit is neither shown nor ruled out. The 550 SLAKE questions used in this project (closed yes/no abnormality questions, 9% of the 5,972 English training and validation questions) can largely be answered from those features alone, so they were not a sound replication set for visual reliability. That is a statement about this subset, not about SLAKE as a whole. See `docs/sprint4/SCIENTIFIC_DECISION_GATE.md` §3. The original text is kept unchanged.

**Exploratory development results, not confirmatory evidence.**
- **Unit:** an abnormality claim by the primary model (Qwen3-VL-2B: L1 answered with the abnormal option).
- **Error:** the reference answer does not assert that abnormality ("unsupported"). That is a disagreement with the reference answer, not an established hallucination.
- **Plan:** fixed before any result (EXPERIMENT_LOG.md §1).
- **Code lock:** the analysis code was committed (`884cb4e`) before the one replication on `slake_dev_b` was run.
- **Machine-readable output:** `results/sprint3/{exploration, replication_slake_dev_b, exploration_nf4, replication_slake_dev_b_nf4}/analysis.json`, with ready tables in `tables.md`.

| Pool | Claims | Unsupported | Groups |
|---|---|---|---|
| VQA-RAD dev (pilot calibration partition) | 164 | 81 | 84 case groups |
| SLAKE dev_a | 200 | 35 | 124 image groups |
| **Pooled exploration** | **364** | **116** | 208 |
| **SLAKE dev_b (replication)** | **191** | **34** | 107 |

## 1. Configurations, pooled exploration (n = 364)

All configurations use grouped 5-fold cross-fitted logistic models with features standardized inside each fold; P(error) is averaged over 10 fold assignments. AUROC is for detecting unsupported claims. Intervals are 95% cluster bootstraps over groups (1,000 replicates).

| Config | AUROC [95% CI] | AUPRC | Log-loss | Brier | Error rate at 70% kept [95% CI] | Δ AUROC vs E0 | Δ log-loss vs E0 |
|---|---|---|---|---|---|---|---|
| E0: 2B confidence | 0.680 [0.624, 0.737] | 0.414 | 0.572 | 0.199 | 0.267 [0.212, 0.331] | | |
| E1: 4B confidence | 0.795 [0.737, 0.849] | 0.585 | 0.502 | 0.171 | 0.212 [0.137, 0.288] | +0.115 [0.051, 0.181] | −0.071 [−0.121, −0.020] |
| E2: BiomedCLIP | 0.562 [0.476, 0.642] | 0.427 | 0.623 | 0.215 | 0.290 [0.219, 0.360] | −0.118 [−0.226, −0.015] | +0.050 [0.009, 0.091] |
| E3: E0 + BiomedCLIP | 0.702 [0.645, 0.757] | 0.465 | 0.566 | 0.196 | 0.258 [0.197, 0.329] | +0.021 [−0.015, 0.057] | −0.006 [−0.027, 0.017] |
| **E4: E0 + 4B** | **0.810 [0.751, 0.862]** | 0.630 | **0.483** | 0.162 | **0.195 [0.135, 0.262]** | **+0.130 [0.081, 0.181]** | **−0.089 [−0.131, −0.046]** |
| E5: E0 + 4B + BiomedCLIP | 0.806 [0.746, 0.860] | 0.630 | 0.487 | 0.164 | 0.199 [0.133, 0.265] | +0.126 [0.076, 0.177] | −0.085 [−0.127, −0.040] |
| E6: semantic entropy | 0.580 [0.512, 0.650] | 0.372 | 0.607 | 0.209 | 0.263 [0.205, 0.335] | −0.100 [−0.140, −0.065] | +0.035 [0.018, 0.052] |
| E7: fixed second look | 0.728 [0.669, 0.786] | 0.483 | 0.550 | 0.189 | 0.231 [0.173, 0.298] | +0.047 [0.022, 0.072] | −0.022 [−0.038, −0.004] |

## 2. Replication on SLAKE dev_b (n = 191; run once, after the code lock)

| Config | AUROC [95% CI] | Log-loss | Error rate at 70% kept [95% CI] | Δ AUROC vs E0 | Δ log-loss vs E0 |
|---|---|---|---|---|---|
| E0 | 0.706 [0.630, 0.777] | 0.431 | 0.125 [0.074, 0.187] | | |
| E1 | 0.857 [0.790, 0.911] | 0.348 | 0.045 [0.015, 0.104] | +0.150 [0.074, 0.226] | −0.082 [−0.134, −0.027] |
| E2 | 0.328 [0.233, 0.432] | 0.481 | 0.209 [0.138, 0.287] | −0.378 [−0.486, −0.258] | +0.051 [0.020, 0.083] |
| E3 | 0.695 [0.620, 0.765] | 0.436 | 0.132 [0.074, 0.189] | −0.012 [−0.021, −0.003] | +0.005 [0.002, 0.008] |
| **E4** | **0.859 [0.793, 0.912]** | **0.343** | **0.050 [0.008, 0.104]** | **+0.152 [0.090, 0.216]** | **−0.088 [−0.136, −0.037]** |
| E5 | 0.866 [0.803, 0.919] | 0.344 | 0.045 [0.008, 0.090] | +0.160 [0.093, 0.221] | −0.086 [−0.137, −0.034] |
| E6 | 0.536 [0.407, 0.668] | 0.462 | 0.150 [0.085, 0.212] | −0.170 [−0.268, −0.077] | +0.031 [0.012, 0.049] |
| E7 | 0.788 [0.716, 0.854] | 0.389 | 0.102 [0.049, 0.157] | +0.081 [0.051, 0.114] | −0.042 [−0.062, −0.021] |

Per-pool tables for VQA-RAD dev and SLAKE dev_a are in `results/sprint3/exploration/tables.md`. On **VQA-RAD alone**, E4 still beats E0 in AUROC (0.693 vs 0.534; Δ +0.158 [0.058, 0.258]). Its log-loss gain there is uncertain: Δ −0.055 [−0.127, 0.022].

## 3. A methodological caution: AUROC of cross-fitted predictions

When one weak score is fed through per-fold logistic models and the folds' predictions are pooled, the ranking gets scrambled: each fold has its own intercept, and near-zero slopes can flip sign. The AUROC therefore **understates the score's own discrimination**:

| Single source | Cross-fitted AUROC | Raw-score AUROC |
|---|---|---|
| E0 on VQA-RAD | 0.534 | **0.605** |
| E2 on SLAKE dev_b | 0.328 | **0.531** |

Raw-score AUROCs for single sources are therefore in EVIDENCE_COMPLEMENTARITY_ANALYSIS.md §1. Configuration comparisons use cross-fitted predictions for every arm. The pre-declared gate uses **log-loss**, which does not suffer from this ranking artifact.

## 4. Quantization sensitivity (4B NF4 instead of int8)

| | E0 AUROC | E1 AUROC | E4 AUROC | 4B incremental log-loss reduction beyond E0 |
|---|---|---|---|---|
| Pooled exploration | 0.680 | 0.800 | 0.811 | 0.091 [0.042, 0.133] |
| SLAKE dev_b | 0.706 | 0.845 | 0.853 | 0.088 [0.032, 0.141] |

The conclusions are unchanged.

## 5. Findings

1. **The alternative VLM is the only source with consistent incremental value.** The 4B's confidence on the 2B's claims improves every metric over E0, on both exploration pools, pooled and in the replication. E1 (4B alone) is almost as good as E4 (both models); most of the gain comes from the 4B.
2. **BiomedCLIP adds nothing to E0.** E3 ≈ E0 everywhere. Alone, E2 is weak. On replication its cross-fitted AUROC (0.328) is worse than chance, because of the artifact in §3; its raw AUROC there is 0.531.
3. **Semantic entropy (E6) is the weakest configuration** and adds nothing to E0 (EVIDENCE_COMPLEMENTARITY_ANALYSIS.md §4).
4. **The fixed second look (E7) helps on SLAKE but not on VQA-RAD.** SLAKE dev_a: AUROC 0.769 vs 0.683; replication 0.788 vs 0.706. VQA-RAD: 0.515 vs 0.534. Sprint 2's conclusion that same-model rechecks add little therefore holds for VQA-RAD but **does not generalize to SLAKE**.
5. **Uncertainty.**
   - Intervals resample groups around fixed cross-fitted predictions (folds are not refitted), so they are somewhat optimistic.
   - VQA-RAD dev was already analysed in Sprint 2.
   - SLAKE dev_b is an internal replication from the same distribution as dev_a. It is not independent external evidence.
