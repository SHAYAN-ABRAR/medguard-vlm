# Evidence diversity, semantic entropy and acquisition: development results

> **Exploratory development data only.** 164 claims (84 case groups; 81 unsupported, 49.4%) from the VQA-RAD calibration partition, which the pilot used only to fit calibrators. One model: Qwen3-VL-2B-Instruct. The spent pilot evaluation partition was not used. Nothing here is confirmatory, and nothing is claimed as new.

- **Run:** `20261216T052430Z_sprint2_verification_ops__vqa_rad_dev_eb8da9`.
- **Analysis:** `scripts/analyze_evidence.py`, output in `results/sprint2/<run>/analysis.json`.
- **Code:** `evaluation/evidence_diversity.py` and `src/adaptive_inference/acquisition.py`.

## 1. Each operation alone

Support score for each claim (higher = more support).

| Operation | AUROC, supported vs unsupported | Unsupported among kept claims at 70% kept |
|---|---|---|
| Keep all | 0.500 | 0.494 |
| L1 (original, 768 px) | **0.605** | 0.462 |
| L2 (1,024 px) | 0.575 | 0.448 |
| L3 (512 px) | 0.594 | 0.488 |
| Crop to VLM-proposed region | 0.593 | 0.479 |
| Mask VLM-proposed region | 0.506 | 0.514 |
| Semantic entropy, T = 1.0, 15 samples (claim agreement) | 0.574 | 0.457 |
| Semantic entropy, T = 0.7, 15 samples (claim agreement) | 0.568 | 0.474 |

With n = 164, the 95% interval for a single AUROC is roughly ±0.09, so these operations are not distinguishable from one another.

## 2. Are operations complementary?

Coverage 0.7: each operation rejects its lowest-scoring 30% of claims.

| Pair | Spearman ρ | Keep/reject disagreement | Errors rejected only by the second | Error rate where only the second rejects |
|---|---|---|---|---|
| L1 – L2 | 0.74 | 0.23 | 0.15 | 0.63 |
| L1 – L3 | 0.80 | 0.21 | 0.10 | 0.47 |
| L1 – crop | 0.75 | 0.20 | 0.10 | 0.50 |
| L1 – mask | 0.46 | 0.32 | 0.11 | 0.35 |
| L1 – semantic entropy T = 1.0 | 0.86 | 0.13 | 0.06 | 0.46 |
| L1 – semantic entropy T = 0.7 | 0.88 | 0.15 | 0.07 | 0.50 |

**Low correlation is not usefulness.** The mask look is the least correlated with L1 (ρ = 0.46), but the claims only it rejects are *less* often errors (35%) than the base rate (49%). Its disagreement is noise, not complementary signal.

### Incremental utility

Grouped 5-fold cross-fitting; 1,000 cluster-bootstrap replicates of the cross-fitted predictions. These intervals are optimistic because the folds are not refitted.

| Added to L1 | Log-loss reduction [95% CI] | Risk reduction at 70% kept [95% CI] |
|---|---|---|
| L2 | **−0.037 [−0.059, −0.016]** (worse) | −0.044 [−0.096, −0.017] (worse) |
| L3 | −0.011 [−0.021, −0.001] (worse) | +0.002 [−0.039, +0.033] |
| crop | −0.003 [−0.011, +0.006] | 0.000 [−0.046, +0.018] |
| mask | −0.027 [−0.071, +0.002] | +0.009 [−0.027, +0.037] |
| Semantic entropy T = 0.7 | −0.003 [−0.005, −0.000] (worse) | +0.002 [−0.029, +0.016] |
| Semantic entropy T = 1.0 | −0.002 [−0.003, −0.000] (worse) | −0.007 [−0.018, +0.012] |

The pattern is the same when each operation is added to L1+L2+L3.

**Is the learning or the evidence to blame?** A fusion with no fitting (the mean of look log-odds) keeps AUROC at about the L1 level:

| Mean of | L1+L2 | L1+L3 | L1+L2+L3 | L1+crop | L1+mask | L1+L2+L3+crop |
|---|---|---|---|---|---|---|
| AUROC | 0.596 | 0.603 | 0.604 | 0.602 | 0.556 | 0.602 |

**Conclusion.** These operations carry little information beyond L1. Each re-asks the same 2B model, and their scores are strongly correlated. Learned fusion on ~130 training claims per fold over-fits and makes predictions worse. Complementary evidence will need a *different source*: another model or an independent encoder or classifier, plus more development data.

## 3. Semantic entropy (task 5)

The method here is a local approximation, not a reproduction of Wienholt et al.:

| | Wienholt et al. | This project |
|---|---|---|
| Samples | 15 | 15 (nested budgets 2/3/5/10/15) |
| Model | hosted GPT-4o / GPT-4.1 | local Qwen3-VL-2B |
| Answers | free text | closed yes/no |
| Clustering | mutual entailment, judged by the same GPT model | by committed polarity (no judge needed for yes/no) |
| Log base | 10 | natural (ranking unaffected) |
| Use | thresholds 0.3 and 0.6 | matched coverage, no thresholds |

Results:
- **Clustering reliability.** 0 of 4,920 sampled answers were unparseable at either temperature, so polarity clustering was exact here. Free-text clustering with a local entailment judge remains untested.
- **Budgets.** Discrimination needs many samples:

  | Budget | 2 | 3 | 5 | 10 | 15 |
  |---|---|---|---|---|---|
  | AUROC, −entropy, T = 1.0 | 0.497 | 0.517 | 0.526 | 0.567 | 0.572 |
  | AUROC, −entropy, T = 0.7 | 0.502 | 0.510 | 0.508 | 0.555 | 0.568 |

  At budgets that match the pilot (2–3 calls) the signal is at chance level.
- **Repeated confident errors.** Among unsupported claims, the share where *every* sample repeated the wrong abnormal answer (entropy 0):

  | Temperature | 2 samples | 5 samples | 15 samples |
  |---|---|---|---|
  | 1.0 | 70% | 46% | 24% |
  | 0.7 | 79% | 58% | 37% |

  Semantic entropy cannot see these errors.
- **Synthetic validation.**
  - The estimator matches known values.
  - With an 80/20 answer split, 2 samples give zero entropy 68% of the time.
  - The mean estimate reaches 93% of the true entropy only at 15 samples.
  - A test now locks this small-budget bias in (`tests/test_semantic_entropy.py`).
- **Cost.** One batched 15-sample call: 1.12 s, 30 generated tokens, peak 5.7 GB. That is about 4.4 L1 calls in time.

## 4. Adaptive acquisition prototype (task 7)

Every policy was simulated offline on the same claims:
- **Budget:** measured warm seconds per claim.
- **Scoring:** cross-fitted logistic models on whatever each policy acquired.
- **Utility estimate:** "utility-guided" picks the operation with the largest estimated drop in misclassification risk min(p, 1 − p) per second, using a Gaussian model of the unseen score fitted on the training folds.

Unsupported among kept claims at 70% kept (L1 alone: 0.497):

| Budget (s/claim) | Random | Fixed order | Cost-guided | Confidence-guided | Utility-guided | Redundancy-penalized |
|---|---|---|---|---|---|---|
| 0.25 (L1 only) | 0.497 | 0.497 | 0.497 | 0.497 | 0.497 | 0.497 |
| 0.50 | 0.495 | 0.495 | 0.495 | 0.495 | 0.503 | 0.503 |
| 1.25 | 0.549 | 0.549 | 0.549 | 0.547 | 0.531 | 0.531 |
| 2.25 | 0.556 | 0.556 | 0.556 | 0.547 | 0.531 | 0.531 |
| all (≈ 6.8 s) | 0.540 | 0.540 | 0.540 | 0.531 | 0.523 | 0.530 |

**More acquisition made every policy worse than L1 alone**, which is consistent with §2. The utility-guided policies degrade least: they stop earlier (mean cost 4.8 s against 6.8 s at the largest budget). That reflects buying less of an unhelpful signal, not finding a useful one.

**This prototype supports no claim about adaptive acquisition.** Its value is the infrastructure: one interface, cross-fitting, and measured costs.

## What would change the picture

1. Evidence from a different model: an independent encoder or classifier, or a second VLM.
2. More development claims, so learned fusion stops over-fitting.
3. Constrained fusion (fixed-weight averaging, or monotone and shrunken models).

All three need decisions in RESEARCH_HANDOFF_V2.md.
