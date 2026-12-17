# Evidence complementarity analysis (Sprint 3, task 7)

**Key question:** does a source carry information about unsupported claims that the primary model's own confidence (E0) lacks?
- **Data:** claims of Qwen3-VL-2B, as in INDEPENDENT_EVIDENCE_RESULTS.md. Exploratory development data.
- **Intervals:** 95% cluster bootstraps over image or case groups.
- **Low correlation is not treated as evidence of usefulness** (§3 shows why).
- **Pooled results** mix datasets whose base error rates differ (VQA-RAD claims 49% unsupported, SLAKE 18%), so the per-pool columns are the primary reading.

## 1. Each source alone: raw-score AUROC for detecting unsupported claims

| Source | VQA-RAD dev (164; 81 unsupported) | SLAKE dev_a (200; 35) | Pooled (364; 116) | SLAKE dev_b (191; 34) |
|---|---|---|---|---|
| 2B L1 confidence | 0.605 [0.504, 0.705] | 0.697 [0.625, 0.765] | 0.693 [0.637, 0.748] | 0.727 [0.654, 0.794] |
| 4B L1 confidence (int8) | **0.717 [0.611, 0.815]** | **0.863 [0.806, 0.914]** | **0.804 [0.747, 0.856]** | **0.868 [0.805, 0.919]** |
| BiomedCLIP margin | 0.615 [0.498, 0.729] | 0.594 [0.492, 0.695] | 0.590 [0.504, 0.669] | 0.531 [0.412, 0.648] |
| Semantic entropy (T = 1, 15 samples) | 0.572 [0.481, 0.667] | 0.624 [0.530, 0.717] | 0.640 [0.580, 0.701] | 0.651 [0.559, 0.748] |
| 2B L2 (1024 px) | 0.575 [0.453, 0.690] | 0.836 [0.764, 0.901] | 0.755 [0.693, 0.818] | 0.856 [0.791, 0.910] |
| 2B L3 (512 px) | 0.594 [0.492, 0.697] | 0.847 [0.781, 0.905] | 0.779 [0.723, 0.833] | 0.824 [0.754, 0.889] |
| Mean of L1 and L2 (E7) | 0.596 [0.477, 0.702] | 0.779 [0.705, 0.848] | 0.737 [0.678, 0.794] | 0.803 [0.732, 0.866] |

## 2. Correlations between sources (Spearman, on claims)

| Pair | VQA-RAD dev | SLAKE dev_a | Pooled | SLAKE dev_b |
|---|---|---|---|---|
| 2B ~ 4B | 0.349 | 0.233 | 0.339 | 0.353 |
| 2B ~ BiomedCLIP | 0.121 | 0.025 | 0.053 | 0.127 |
| 2B ~ semantic entropy | **0.855** | **0.811** | **0.868** | **0.825** |
| 4B ~ BiomedCLIP | 0.259 | 0.361 | 0.266 | 0.297 |

Semantic entropy is largely a re-expression of L1 confidence.

## 3. Error overlap when each source keeps 70% of claims (pooled exploration)

| Pair | Keep/reject decisions differ | Unsupported claims rejected only by the new source | Unsupported rate among claims only the new source rejects |
|---|---|---|---|
| 2B vs **4B** | 34.6% | 26.7% | **49.2%** (base rate 31.9%) |
| 2B vs **BiomedCLIP** | 41.2% | 25.0% | **38.7%** (base rate 31.9%) |

BiomedCLIP is almost uncorrelated with the 2B (0.05), and it disagrees with the 2B more often than the 4B does. Yet the claims only BiomedCLIP rejects are unsupported barely more often than average. Low correlation did not produce useful complementarity. On the replication, the claims only BiomedCLIP rejects were unsupported 8.1% of the time, *below* the 17.8% base rate; for the 4B the figure was 37.5%.

## 4. Incremental predictive value beyond E0

Values are cross-fitted log-loss reduction and error-rate reduction at 70% kept [95% CI]. Positive means better.

| Added to E0 | VQA-RAD dev | SLAKE dev_a | Pooled exploration | SLAKE dev_b |
|---|---|---|---|---|
| 4B confidence | 0.046 [−0.041, 0.120]; 0.106 [0.027, 0.153] | 0.096 [0.051, 0.140]; 0.086 [0.045, 0.131] | **0.090 [0.048, 0.131]; 0.068 [0.033, 0.109]** | **0.094 [0.044, 0.141]; 0.077 [0.034, 0.130]** |
| BiomedCLIP | 0.015 [−0.033, 0.066]; 0.054 [−0.013, 0.107] | 0.001 [−0.016, 0.018]; 0.007 [−0.023, 0.043] | 0.004 [−0.020, 0.025]; 0.008 [−0.016, 0.039] | −0.001 [−0.003, 0.001]; −0.005 [−0.015, 0.011] |
| Semantic entropy | 0.001 [−0.010, 0.012]; 0.009 [−0.035, 0.042] | 0.003 [−0.009, 0.014]; 0.000 [−0.029, 0.036] | 0.001 [−0.008, 0.010]; −0.019 [−0.036, 0.012] | −0.010 [−0.021, 0.002]; −0.020 [−0.043, 0.019] |
| 2B L2 (same model) | −0.035 [−0.055, −0.015]; −0.044 [−0.088, −0.019] | 0.084 [0.038, 0.129]; 0.079 [0.030, 0.120] | 0.020 [−0.011, 0.049]; 0.027 [−0.004, 0.065] | 0.096 [0.047, 0.141]; 0.047 [0.013, 0.104] |

## 5. Discrimination among the 2B's high-confidence claims (top third of L1 log-odds)

| | VQA-RAD dev | SLAKE dev_a | Pooled exploration | SLAKE dev_b |
|---|---|---|---|---|
| Claims (unsupported) | 55 (18) | 67 (**1**) | 122 (15) | 64 (**1**) |
| 4B AUROC | 0.644 [0.426, 0.832] | not estimable | 0.700 [0.540, 0.840] | not estimable |
| BiomedCLIP AUROC | 0.656 [0.419, 0.872] | not estimable | 0.749 [0.591, 0.887] | not estimable |
| Semantic entropy AUROC | 0.387 [0.276, 0.486] | not estimable | 0.572 [0.471, 0.674] | not estimable |

With one unsupported claim, a SLAKE AUROC is a single rank, not an estimate. Among high-confidence claims, BiomedCLIP does about as well as the 4B, unlike overall; but this rests on 15 unsupported claims and is hypothesis-generating only (see CONFIDENT_UNSUPPORTED_CLAIMS.md).

## 6. By modality and finding

Raw AUROC point estimates, shown only for strata with at least 10 claims and at least 3 claims of each class:

| Stratum | Claims (unsupported) | 2B | 4B | BiomedCLIP | Semantic entropy |
|---|---|---|---|---|---|
| VQA-RAD (modality unstated) | 164 (81) | 0.605 | 0.717 | 0.615 | 0.572 |
| SLAKE dev_a, X-ray | 151 (27) | 0.755 | 0.854 | 0.560 | 0.677* |
| SLAKE dev_a, MRI | 33 (6) | 0.623 | 0.920 | 0.858 | 0.676* |
| Generic "abnormality" questions, exploration | 170 (18) | 0.657 | 0.808 | 0.549 | 0.585 |
| "Mass", exploration | 16 (5) | 0.655 | 0.727 | 0.709 | 0.709 |
| SLAKE dev_b, X-ray | 149 (26) | 0.784 | 0.883 | 0.487 | 0.651 |
| SLAKE dev_b, MRI | 28 (5) | 0.565 | 0.835 | 0.661 | 0.561 |
| SLAKE dev_b, CT | 14 (3) | 0.636 | 0.939 | 0.909 | 0.788 |

\* Pooled-exploration stratum values (the same claims).

The 4B leads in every stratum. BiomedCLIP is near chance on X-rays, the largest stratum, in both SLAKE partitions, and higher on MRI and CT, where the strata are tiny. The same pattern appears on all questions (BIOMEDCLIP_INTEGRATION.md §5).

## 7. Conclusion

- **4B confidence carries information the 2B lacks.** The gain is consistent in direction across pools and replicated on SLAKE dev_b. The two models share a family, so part of this may simply be "a better model", not independent evidence.
- **BiomedCLIP's near-zero correlation with the 2B did not translate into incremental value.**
- **Semantic entropy is mostly redundant with L1** (Spearman 0.81–0.87).
- **Same-model resolution rechecks are dataset-dependent.** Strong on SLAKE, harmful on VQA-RAD.
