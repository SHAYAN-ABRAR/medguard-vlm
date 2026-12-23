# Error analysis (Sprint 4)

> **Clarification, 2026-12-23 (Sprint 5).** "SLAKE" in this document means the 550 closed yes/no abnormality questions used here, 9% of the 5,972 English training and validation questions. The no-image result holds for that subset. It does not show that SLAKE as a whole is visually uninformative. Likewise, the 4B's added value as a Sprint 3 verifier became inconclusive under the no-image control; it was not disproved. The text and numbers below are unchanged.

Exploratory development data, calibrated answers, primary budget of 30% escalation. "Error" means disagreement with the dataset's reference answer.

## 1. Why the cascade fails

**Pooled over both datasets, escalation spoils as many answers as it corrects.**

| Among escalated questions (30%) | Pooled | VQA-RAD | SLAKE |
|---|---|---|---|
| Wrong answer corrected | 12.9% | 23.5% | 8.0% |
| Right answer spoiled | 12.8% | 14.9% | 11.8% |
| Share of all fixable errors that were escalated | 51.8% | 53.1% | 50.1% |

- **The 2B's uncertainty does find its fixable mistakes.** Escalating the least certain 30% of questions reaches about half of them.
- **But the 4B is not reliably right there.** On SLAKE it spoils more answers than it corrects. On VQA-RAD it corrects more than it spoils, yet the cascade still loses to the 4B alone, because the 4B also improves the 70% of questions that were never escalated.
- **There is little to fix.** Running both models on every question corrects 7% of answers and spoils 6%. On 16% of questions both models are wrong, and no routing can help those.

**Escalation also works against abstention.** A system that answers 70% of questions already drops its least certain ones. Escalation spends its compute on those same questions, and leaves the confident mistakes among the answered 70% untouched. After escalation, some hard questions return with more confidence and push out easier ones. That is why small budgets make things worse.

## 2. Who fails where

All questions answered, no abstention:

| Group | Questions (abnormal) | Error, 2B | Error, 4B | Error, both | False-positive rate, 2B / 4B | False-negative rate, 2B / 4B |
|---|---|---|---|---|---|---|
| VQA-RAD | 262 (102) | 35% | 29% | 30% | 17% / 17% | 62% / 48% |
| SLAKE | 550 (408) | 23% | 25% | 23% | 73% / 73% | 6% / 9% |
| SLAKE X-ray | 340 (286) | 18% | 17% | 18% | 100% / 57% | 3% / 9% |
| SLAKE CT | 93 (54) | 40% | 38% | 33% | 72% / 82% | 18% / 6% |
| SLAKE MRI | 117 (68) | 23% | 40% | 29% | 44% / 82% | 9% / 9% |
| Chest | 501 (335) | 21% | 21% | 21% | 49% / 34% | 8% / 14% |
| Abdomen | 172 (82) | 44% | 50% | 43% | 43% / 70% | 45% / 28% |
| Head | 139 (93) | 25% | 17% | 18% | 25% / 22% | 25% / 15% |
| Asks about a finding | 551 (337) | 27% | 24% | 24% | 46% / 32% | 15% / 19% |
| Asks about normality | 261 (173) | 27% | 32% | 27% | 38% / 71% | 21% / 12% |

- **SLAKE X-rays: the calibrated 2B learned to always say "abnormal".** Its false-positive rate there is 100%, because 84% of those questions have an abnormal reference. This is the no-image problem seen from another side.
- **Abdomen: both models do little better than guessing.** The 2B is wrong on 44% of those questions and the 4B on 50%, where always giving the commoner answer would be wrong on 48%.
- **VQA-RAD: many abnormal cases are missed** after calibration (62% by the 2B, 48% by the 4B), because most reference answers there are normal.
- **Questions about normality ("Is the lung healthy?") hurt the 4B most:** its false-positive rate is 71%, against 38% for the 2B.

## 3. Verification hides missed abnormalities

Of the 2B's 555 positive claims, 150 are unsupported. Keeping only the claims the 4B agrees with leaves 28 unsupported ones, but it also removes 123 correct claims. The 105 abnormal questions that the 2B answered "normal" are never checked at all.

## 4. Implications

- **A better routing signal would be needed, and none was found.** A perfect router that escalated only the fixable questions would cut the pooled error without abstention from 26.7% to 19.3%. Neither the 2B's confidence nor the question's features came close.
- **Any future method should report** missed abnormalities next to unsupported claims, and a no-image baseline next to every model.
- **No individual case was reviewed by a clinician**, so some "errors" may be mistakes in the reference answers.
