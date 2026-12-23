# Reliability–cost frontier (Sprint 4, task 5)

> **Clarification, 2026-12-23 (Sprint 5).** "SLAKE" in this document means the 550 closed yes/no abnormality questions used here, 9% of the 5,972 English training and validation questions. The no-image result holds for that subset. It does not show that SLAKE as a whole is visually uninformative. Likewise, the 4B's added value as a Sprint 3 verifier became inconclusive under the no-image control; it was not disproved. The text and numbers below are unchanged.

Exploratory development data. The escalation grid (0% to 100% in steps of 10) was fixed in advance.

![Error, coverage, missed abnormalities and use of the 4B against GPU time per question](../../figures/sprint4/frontier.png)

## 1. What the frontier shows

- **The cascade never offers a cheaper way to reach the 4B's reliability.** It first matches the 4B's error rate at 60% escalation, where it costs 0.411 s per question against 0.357 s for the 4B alone.
- **Below break-even it is worse than flipping a coin.** Sending a random share of questions straight to the 4B, at the same compute, gives fewer errors at every cheaper budget.
- **Small escalation budgets backfire.** At 10–20% escalation, the cascade makes slightly more errors than the 2B alone.
- **Paying more buys little.** Running both models on every question costs 55% more than the 4B alone, for −0.9 [−2.9, 0.9] points of error.

| Escalated | GPU s | Cascade error, % | minus 4B alone | minus random escalation | minus coin flip | Missed abnormalities, % |
|---|---|---|---|---|---|---|
| 0% | 0.197 | 21.1 [17.6, 24.9] | +4.7 [1.3, 8.3] | same policy | same policy | 7.4 |
| 10% | 0.233 | 21.6 [18.2, 25.2] | +5.2 [1.9, 8.5] | +1.1 [0.1, 1.9] | +1.5 [0.4, 2.5] | 7.5 |
| 20% | 0.268 | 21.4 [17.8, 24.8] | +5.0 [1.7, 8.0] | +1.4 [0.0, 2.5] | +2.3 [0.5, 3.7] | 7.1 |
| 30% | 0.304 | 20.2 [16.8, 23.5] | +3.8 [0.7, 6.7] | +0.8 [−0.6, 2.1] | +2.2 [0.1, 4.2] | 6.2 |
| 40% | 0.341 | 18.8 [15.4, 22.1] | +2.4 [−0.5, 5.1] | −0.0 [−1.5, 1.2] | +1.9 [−0.7, 4.3] | 6.4 |
| 50% | 0.376 | 17.3 [14.1, 20.6] | +0.9 [−1.7, 3.4] | −0.9 [−2.2, 0.3] | +0.8 [−1.7, 3.2] | 7.3 |
| 60% | 0.411 | 16.2 [12.9, 19.4] | −0.3 [−2.7, 1.9] | −1.7 [−2.9, −0.6] | −0.3 [−2.7, 1.9] | 8.0 |
| 70% | 0.446 | 15.8 [12.6, 19.0] | −0.6 [−2.8, 1.4] | −1.4 [−2.2, −0.5] | −0.6 [−2.8, 1.4] | 7.7 |
| 80% | 0.481 | 15.5 [12.4, 18.8] | −0.9 [−2.9, 1.0] | −1.1 [−1.7, −0.4] | −0.9 [−2.9, 1.0] | 7.3 |
| 90% | 0.517 | 15.4 [12.3, 18.7] | −1.0 [−2.9, 0.9] | −0.7 [−1.1, −0.2] | −1.0 [−2.9, 0.9] | 7.0 |
| 100% | 0.554 | 15.5 [12.4, 18.8] | −0.9 [−2.9, 0.9] | same policy | −0.9 [−2.9, 0.9] | 6.9 |

Differences are in points of error at 70% coverage; negative means the cascade is better.

## 2. Which options are on the frontier

By point estimates, with the learned router set aside for the reason below:

| GPU time per question | Best option |
|---|---|
| 0.20 s | 2B alone, calibrated |
| 0.20–0.36 s | A coin-flip mixture of the 2B and the 4B |
| 0.36 s | **4B alone, calibrated** |
| 0.41 s and above | The cascade or both models always, with no distinguishable gain over the 4B |

**Why the router is set aside.** It uses the question type, body region and image size, which the other policies' calibrators never saw. Giving every policy the same information removes its lead: it is then 1.1 [0.1, 2.0] points worse than the 4B alone.

## 3. By dataset

![Error against compute in each dataset](../../figures/sprint4/frontier_by_dataset.png)

- **VQA-RAD:** the cascade lies above the coin-flip line at every cheaper budget. It reaches the 4B's error only at 80% escalation.
- **SLAKE:** the cascade is worse than *random* escalation at 10–30%, and clearly so. A predictor that never sees the image beats every policy, so SLAKE cannot rank them on visual reliability.

## 4. The gate comparisons

![Differences with 95% intervals](../../figures/sprint4/gate_differences.png)

Confidence-based escalation beats random escalation only from about 60%, which is past break-even.

## 5. Coverage at a fixed error rate

Share of questions that can be answered with at most 20% errors:

| Policy | GPU s per question | Coverage at 20% error |
|---|---|---|
| (1) 2B alone, calibrated | 0.197 | 65% |
| (2, 6) 4B alone, calibrated | 0.357 | 80% |
| (3) 2B then 4B on every question | 0.554 | 84% |
| (4) Cascade: escalate the least confident 30% | 0.304 | 70% |
| (5) Cascade: escalate a random 30% | 0.304 | 72% |
| (5) Coin flip between the models, same compute | 0.304 | 77% |

## 6. Robustness

The same conclusion holds with Sprint 3's timings, batched inference, int8, a shared calibrator, question features everywhere, and VQA-RAD alone (DIRECT_MODEL_COMPARISON.md §7).
