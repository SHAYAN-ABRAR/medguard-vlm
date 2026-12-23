# Direct models against the cascade (Sprint 4, tasks 2 and 4)

> **Clarification, 2026-12-23 (Sprint 5).** "SLAKE" in this document means the 550 closed yes/no abnormality questions used here, 9% of the 5,972 English training and validation questions. The no-image result holds for that subset. It does not show that SLAKE as a whole is visually uninformative. Likewise, the 4B's added value as a Sprint 3 verifier became inconclusive under the no-image control; it was not disproved. The text and numbers below are unchanged.

**Exploratory.** All 812 questions are development data that earlier sprints already analysed. Nothing here is independent validation.

## 1. Answer

- **No, not here.** Escalating the 2B's uncertain questions to the 4B did not give a better reliability–compute trade-off than using the 4B directly.
- **At the primary budget** (30% of questions escalated, 15% less compute than the 4B alone), the cascade made 3.8 [0.7, 6.7] **more** errors per 100 answered questions than the 4B alone. It was also no better than escalating at random.
- **A bigger problem surfaced.** On SLAKE, a predictor that never sees the image beats both models. Two thirds of the questions therefore cannot measure visual reliability (§5).

## 2. How the comparison works

- **Same questions for everyone.** Each policy answers all 812 incoming yes/no questions: 262 from VQA-RAD and 550 from SLAKE. No policy is scored only on the claims it chose to make.
- **Predictions.** Cached from Sprint 3. The 257 missing 1024 px looks were run now. A re-run of 203 questions reproduced every cached log-odds value exactly.
- **Calibration, routing and thresholds** are fitted inside training folds, separately per dataset. Folds never split a case group (VQA-RAD) or a group of near-duplicate images (SLAKE). Results average 20 fold assignments.
- **Coverage.** Each policy answers its most confident 70% of questions and abstains on the rest. **An abstention is never counted as a "normal" answer.**
- **Compute.** Mean GPU seconds per incoming question, timed for both models in one process on mains power.
- **Intervals.** 95% paired cluster bootstrap, 2,000 replicates. Folds are not refitted, so intervals are somewhat optimistic.
- **The plan and the decision rule** were committed (`d3430c1`) before any of these numbers existed.

## 3. Results, both datasets pooled

| Policy | GPU s per question | Error at 70% coverage, % | Error with no abstention, % |
|---|---|---|---|
| 2B alone, raw answers | 0.197 | 26.4 [22.7, 30.2] | 31.4 [28.1, 34.6] |
| 4B alone, raw answers | 0.357 | 22.2 [18.6, 26.7] | 27.7 [24.3, 31.4] |
| (1) 2B alone, calibrated | 0.197 | 21.1 [17.6, 24.9] | 26.7 [23.4, 30.0] |
| **(2, 6) 4B alone, calibrated** | 0.357 | 16.4 [12.9, 20.2] | 26.5 [23.0, 29.8] |
| (3) 2B then 4B on every question | 0.554 | 15.5 [12.4, 18.8] | 24.9 [21.9, 27.9] |
| **(4) Cascade: escalate the least confident 30%** | 0.304 | 20.2 [16.8, 23.5] | 26.7 [23.4, 29.9] |
| (5) Cascade: escalate a random 30% | 0.304 | 19.4 [16.2, 22.8] | 26.1 [23.1, 29.0] |
| (5) Coin flip between the models, same compute | 0.304 | 18.0 [14.9, 21.3] | 26.4 [23.5, 29.4] |
| (7) 2B second look at 1024 px, same compute | 0.304 | 21.4 [18.0, 25.1] | 28.8 [25.5, 32.1] |
| (8) Learned routing before inference, same compute | 0.304 | 16.0 [12.6, 19.5] | 24.9 [21.9, 27.9] |

The numbers in brackets are the methods in the Sprint 4 brief. Differences at the primary budget, in points of error at 70% coverage:

| Cascade minus | Difference [95% CI] |
|---|---|
| 4B alone | +3.8 [0.7, 6.7] |
| random escalation | +0.8 [−0.6, 2.1] |
| coin flip between the models | +2.2 [0.1, 4.2] |
| learned routing | +4.2 [1.3, 6.9] |
| 2B second look | −1.2 [−2.8, 0.1] |

- **Calibration helped the 4B only on SLAKE.** There its error fell from 23.9% to 13.8%, largely because a calibrator can learn that most SLAKE answers are "abnormal". On VQA-RAD it did not help (18.8% raw, 20.6% calibrated).
- **Without abstention, the calibrated 2B and 4B tie when pooled** (26.7% and 26.5% errors), but that hides opposite results: the 4B is better on VQA-RAD (29% vs 35%) and the 2B on SLAKE (23% vs 25%). With abstention, the 4B is better on both.
- **The learned router looks good for the wrong reason.** It is the only policy told what kind of question it is answering. When every policy gets that information, routing is worse than the 4B alone by 1.1 [0.1, 2.0] points.

### Other reliability measures

| Policy | AURC | AUROC | Brier | Log-loss | Calibration error (ECE) |
|---|---|---|---|---|---|
| 2B alone, raw answers | 0.180 | 0.739 | 0.240 | 0.801 | 0.184 |
| 4B alone, raw answers | 0.181 | 0.810 | 0.232 | 1.129 | 0.218 |
| (1) 2B alone, calibrated | 0.151 | 0.782 | 0.182 | 0.538 | 0.059 |
| **(2, 6) 4B alone, calibrated** | 0.124 | 0.819 | 0.166 | 0.500 | 0.048 |
| (3) 2B then 4B on every question | 0.112 | 0.834 | 0.160 | 0.482 | 0.036 |
| **(4) Cascade: escalate the least confident 30%** | 0.148 | 0.789 | 0.180 | 0.535 | 0.060 |
| (5) Cascade: escalate a random 30% | 0.139 | 0.798 | 0.175 | 0.521 | 0.044 |
| (5) Coin flip between the models, same compute | 0.133 | 0.807 | 0.171 | 0.512 | 0.037 |
| (7) 2B second look at 1024 px, same compute | 0.163 | 0.771 | 0.187 | 0.551 | 0.060 |
| (8) Learned routing before inference, same compute | 0.111 | 0.835 | 0.161 | 0.485 | 0.045 |

AUROC measures how well the score separates abnormal from normal references. Lower is better for the other four.

### Missed abnormalities, false alarms and abstentions

| Policy | Abnormal questions answered "normal" (missed) | Abnormal questions abstained on | Share of positive claims unsupported | Sensitivity / specificity among answered | FPR / FNR, no abstention |
|---|---|---|---|---|---|
| 2B alone, raw answers | 9.8% | 26.0% | 23.4% | 87% / 48% | 50% / 21% |
| 4B alone, raw answers | 20.5% | 33.2% | 8.5% | 69% / 90% | 15% / 35% |
| (1) 2B alone, calibrated | 7.4% | 25.2% | 19.3% | 90% / 56% | 43% / 17% |
| **(2, 6) 4B alone, calibrated** | 5.6% | 23.6% | 15.2% | 93% / 64% | 43% / 17% |
| (3) 2B then 4B on every question | 6.9% | 22.9% | 12.9% | 91% / 70% | 40% / 16% |
| **(4) Cascade: escalate the least confident 30%** | 6.2% | 23.5% | 18.8% | 92% / 54% | 43% / 17% |
| (5) Cascade: escalate a random 30% | 7.2% | 24.4% | 17.4% | 90% / 60% | 42% / 16% |
| (5) Coin flip between the models, same compute | 6.1% | 24.2% | 16.7% | 92% / 61% | 43% / 17% |
| (7) 2B second look at 1024 px, same compute | 6.6% | 24.6% | 20.1% | 91% / 52% | 44% / 19% |
| (8) Learned routing before inference, same compute | 8.2% | 23.0% | 12.3% | 89% / 72% | 36% / 18% |

The first three columns are at 70% coverage; every policy abstains on 30% of all questions.

- **For the calibrated 4B, fewer unsupported claims did not cost detections.** Against the calibrated 2B, both its unsupported claims and its missed abnormalities are lower.
- **For the raw 4B, it did.** Its positive claims are rarely unsupported (8.5%), but it answers "normal" on 20.5% of abnormal questions.

## 4. By dataset

| Policy | VQA-RAD (262): error at 70%, % | SLAKE (550): error at 70%, % |
|---|---|---|
| 2B alone, raw answers | 37.3 [28.3, 47.2] | 20.5 [16.5, 24.6] |
| 4B alone, raw answers | 18.8 [12.0, 26.7] | 23.9 [18.8, 28.9] |
| (1) 2B alone, calibrated | 30.3 [22.4, 38.8] | 18.7 [14.9, 22.7] |
| **(2, 6) 4B alone, calibrated** | 20.6 [13.7, 28.3] | 13.8 [10.0, 18.1] |
| (3) 2B then 4B on every question | 20.1 [13.3, 27.8] | 13.5 [10.1, 17.1] |
| **(4) Cascade: escalate the least confident 30%** | 25.0 [18.0, 33.2] | 19.1 [15.1, 23.3] |
| (5) Cascade: escalate a random 30% | 27.0 [20.0, 34.6] | 17.1 [13.8, 20.8] |
| (5) Coin flip between the models, same compute | 22.9 [16.8, 30.1] | 15.6 [12.0, 19.1] |
| (7) 2B second look at 1024 px, same compute | 30.5 [22.5, 39.1] | 19.8 [15.9, 24.0] |
| (8) Learned routing before inference, same compute | 22.4 [15.8, 29.6] | 12.7 [9.2, 16.6] |

| Cascade minus | VQA-RAD | SLAKE |
|---|---|---|
| 4B alone | +4.4 [−1.3, 10.7] | +5.2 [1.6, 8.5] |
| random escalation | −2.0 [−4.4, 0.7] | +1.9 [0.2, 3.5] |
| coin flip between the models | +2.1 [−1.4, 5.8] | +3.5 [1.0, 5.9] |

By point estimate, the cascade is worse than the 4B alone in both datasets at every budget that would save compute.

## 5. The no-image control

This check was added after seeing the main results. The blind predictor uses only the question type, the body region and the image size. No model looks at the image.

| Error at 70% coverage, % | VQA-RAD | SLAKE | Pooled |
|---|---|---|---|
| Always give the commoner answer | 42.7 [33.6, 52.4] | 27.6 [23.4, 32.1] | 26.6 [22.7, 31.1] |
| Blind: question type and body region | 37.9 [29.3, 47.0] | 13.9 [9.8, 18.2] | 21.3 [17.3, 25.6] |
| **Blind: the same plus image size** | 39.0 [29.9, 48.0] | 8.2 [4.8, 12.3] | 18.4 [14.2, 22.8] |
| 2B, calibrated | 30.3 [22.4, 38.8] | 18.7 [14.9, 22.7] | 21.1 [17.6, 24.9] |
| 4B, calibrated | 20.6 [13.7, 28.3] | 13.8 [10.0, 18.1] | 16.4 [12.9, 20.2] |
| 4B plus the blind predictor's features | 23.9 [16.5, 32.4] | 6.0 [3.6, 8.8] | 11.0 [8.1, 14.3] |

- **VQA-RAD needs the image.** The blind predictor is close to guessing, and the 4B beats it by 18.4 [9.6, 27.8] points.
- **SLAKE does not.** The blind predictor beats the calibrated 4B by 5.7 [0.9, 10.4] points and the 2B by more. The answers follow largely from the question's wording and the image's format, which reveals the source collection.
- **On VQA-RAD alone the verdict is the same**, with wider intervals: the cascade makes 4.4 [−1.3, 10.7] points more errors than the 4B, an interval that includes 0.

## 6. Verifying claims is not the same task as answering questions

| The 2B's positive claims (native answers) | Count |
|---|---|
| Positive claims by the 2B | 555 |
| of which unsupported by the reference | 150 (27%) |
| Claims the 4B agrees with | 310 |
| of which unsupported | 28 (9%) |
| Correct claims the 4B would discard | 123 |
| Abnormal questions the 2B never claimed | 105 |

- **As a verifier, the 4B looks excellent.** Keeping only the claims it agrees with cuts the unsupported share from 27% to 9%.
- **End to end, that is misleading.** It discards 123 correct abnormality claims (30%), and it never sees the 105 abnormal questions the 2B answered "normal".
- Sprint 3 measured the first task. This sprint measures the second, which is what a user experiences.

## 7. Does the conclusion depend on our choices?

Difference between the cascade and each comparator, in points of error at 70% coverage. Negative means the cascade is better.

| Setting | Budget | minus 4B alone | minus random escalation | minus coin flip | Verdict |
|---|---|---|---|---|---|
| **As planned** | 30% | +3.8 [0.7, 6.7] | +0.8 [−0.6, 2.1] | +2.2 [0.1, 4.2] | STOP/PIVOT |
| Sprint 3's timings | 20% | +5.0 [1.7, 8.0] | +1.4 [−0.1, 2.5] | +3.3 [1.1, 5.2] | STOP/PIVOT |
| One calibrator for both datasets | 30% | +2.4 [−1.1, 5.9] | −2.3 [−4.0, −0.7] | +0.1 [−2.5, 2.5] | STOP/PIVOT |
| Question features in every calibrator (added later) | 30% | +1.2 [−0.5, 2.8] | −0.3 [−1.0, 0.3] | +0.5 [−0.6, 1.6] | STOP/PIVOT |
| VQA-RAD alone (added later) | 30% | +4.4 [−1.3, 10.7] | −1.9 [−4.3, 0.9] | +2.0 [−1.3, 5.6] | STOP/PIVOT |
| 4B in int8 | 40% | +1.9 [−1.1, 4.7] | −0.8 [−2.1, 0.5] | +0.5 [−1.7, 2.4] | STOP/PIVOT |
| Batched, one model swap per 1,000 questions | 20% | +5.0 [1.7, 8.0] | +1.4 [−0.1, 2.5] | +2.6 [0.7, 4.2] | STOP/PIVOT |

- **Every variant returns the same verdict.**
- With one shared calibrator, the cascade does beat random escalation. By point estimate it still makes more errors than the 4B (the interval includes 0), and it only ties with a coin flip between the two models.

By share of questions answered, at the primary budget:

| Questions answered | Cascade error, % | 4B alone error, % | Cascade minus 4B alone | Cascade minus random escalation |
|---|---|---|---|---|
| 50% | 17.4 [13.6, 21.0] | 9.6 [6.8, 13.1] | +7.8 [4.2, 10.8] | +1.8 [0.3, 3.1] |
| 60% | 19.0 [15.4, 22.4] | 13.4 [9.8, 17.0] | +5.6 [2.3, 8.8] | +1.4 [−0.1, 2.8] |
| 70% | 20.2 [16.8, 23.5] | 16.4 [12.9, 20.2] | +3.8 [0.7, 6.7] | +0.8 [−0.6, 2.1] |
| 80% | 21.8 [18.5, 25.2] | 19.9 [16.4, 23.7] | +1.9 [−0.9, 4.7] | −0.2 [−1.5, 1.0] |
| 90% | 24.2 [20.8, 27.5] | 24.0 [20.4, 27.4] | +0.2 [−2.5, 3.3] | +0.3 [−0.9, 1.3] |
| 100% | 26.7 [23.4, 29.9] | 26.5 [23.0, 29.8] | +0.2 [−2.4, 3.1] | +0.6 [−0.6, 1.7] |

The cascade is worse than the 4B when it may abstain a lot, and equal when it must answer everything. It is better at no coverage.

## 8. Limits

- The questions were reused from earlier sprints, and only the gate was fixed in advance. Sections 5 and 7 include checks added later, marked as such.
- Labels are dataset reference answers, not a fresh clinical reading.
- Patients are unknown in both datasets, so patient-level separation cannot be claimed.
- Both models are from the Qwen3-VL family, and their training data is undisclosed.
