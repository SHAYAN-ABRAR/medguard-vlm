# Protocol V2: DRAFT for discussion

> **Superseded, 2026-12-23**, by `docs/sprint5/PROTOCOL_V3_DRAFT.md`. The researcher accepted the stop, did not approve Design B in this form, and asked for a paired design. The rule below that rebuilt the evaluation pool after a failed blind check was wrong, and is corrected in §3 and §8.

**Not final, not approved, not to be run.** Items marked ❓ need the researcher's decision before anything is locked.

The Sprint 4 gate returned STOP/PIVOT for the cascade. This draft therefore holds two designs:
- **Design A** is the cascade question from the brief. It is written out for completeness and **not recommended**.
- **Design B** is the recommended pivot.

## 1. Research questions

- **A.** Can adaptive escalation between a small and a larger VLM give a better reliability–compute trade-off than using the larger model directly?
- **B.** On chest X-ray questions that cannot be guessed blind, how much more reliable is a calibrated VLM that may abstain than a predictor that never sees the image?

## 2. Estimand (both designs)

| Element | Definition |
|---|---|
| Population | Adult chest X-rays, each with a yes/no question about one finding |
| Denominator | **Every incoming question.** Never only the claims a model chose to make |
| Outcome | Error rate among answered questions when 70% are answered |
| Contrast, A | Cascade at a fixed escalation share minus the calibrated 4B, reported with the difference in GPU time per question |
| Contrast, B | Calibrated 4B minus the no-image predictor |
| Abstentions | Reported separately for abnormal and normal questions. Never counted as "normal" answers |
| Failed or unparsed calls | Count as abstentions and are reported. More than 1% stops the run (§8) |
| Always reported beside it | Missed abnormalities as a share of all abnormal questions, and the unsupported share of positive claims |

**Primary coverage: 70%** ❓. The full error–coverage curve is secondary.

## 3. Data and partitions

| Role | Source | Needs |
|---|---|---|
| Calibration (30% of patients) and evaluation (70%), Design A | MIMIC-Ext-MIMIC-CXR-VQA train and valid | Credentialing and two agreements |
| Calibration and evaluation, Design B | VinDr-CXR training images: majority of 3 radiologists, one question per image, each positive matched with a negative about the same finding | Credentialing, one agreement, a download above 2 GB |
| Final test ❓ | VinDr-CXR test set (5-reader consensus), or MIMIC-Ext's 500 gold images | **Phase C approval** |

- **Patients never cross partitions** in MIMIC. VinDr removed patient IDs, so separation there is by image and near-duplicate group. That is a stated limitation.
- **Partitions are locked by hash** before any model runs, and the evaluation part is used once.
- **Blind check on development data only.** *Corrected 2026-12-23:* this rule used to rebuild the evaluation pool when guessing got more than 55% right. Rebuilding a test pool until it looks good is itself a form of tuning. Shortcut checks now run on development data, and shortcuts found in a locked evaluation pool are reported as a result.
- **Not eligible:** VQA-RAD dev, SLAKE dev_a and dev_b, the spent pilot half, and any image duplicated in them.

## 4. Policies

1. No-image predictor: question type, finding, view and image size.
2. 2B alone, calibrated.
3. **4B alone, calibrated.** The main baseline in A and the main subject in B.
4. Design A only: the cascade, random escalation, a coin flip between the models at equal compute, and both models on every question.

Every calibrator sees the same inputs. In Sprint 4, one policy with extra inputs looked better than it was.

## 5. Models

| Model | Revision | Precision |
|---|---|---|
| Qwen3-VL-2B-Instruct | `89644892e4d85e24eaac8bacfd4f463576704203` | bf16 |
| Qwen3-VL-4B-Instruct | `ebb281ec70b05090aa6165b016eac8ec08e71b17` | NF4 ❓ (int8 is slower and no more accurate) |

Prompt, image size (768 px) and decoding are those of the pilot's first look. No other model is added.

## 6. Test designs and sample size

**The margin is not chosen here** ❓. It must be fixed by the researcher, on clinical grounds, before any evaluation result exists.

### Design A

- **Superiority:** the cascade makes fewer errors than the 4B at lower compute. Sprint 4 points the other way.
- **Non-inferiority:** the cascade is at most *m* points worse than the 4B while using at least 10% less GPU time, **and** better than random escalation.

Evaluation questions needed for non-inferiority if the true difference is zero:

| Margin | Power | 1 question per patient | 2 per patient | 5 per patient |
|---|---|---|---|---|
| 2 points | 80% | 3,124 | 3,607 | 5,055 |
| 2 points | 90% | 4,182 | 4,829 | 6,767 |
| 3 points | 80% | 1,389 | 1,604 | 2,248 |
| 3 points | 90% | 1,859 | 2,147 | 3,008 |
| 5 points | 80% | 500 | 578 | 809 |
| 5 points | 90% | 669 | 773 | 1,083 |

The variance comes from the Sprint 4 development data (design effect 1.22, within-group correlation 0.15). Groups there are cases or near-duplicate images, so the correlation within a *patient* may be higher.

- **More questions per patient means more questions but fewer patients.** For 3 points at 80% power: 1,389 patients at one question each, 802 at two, 450 at five.
- MIMIC-Ext's 500 gold images could support a 5-point margin with one question per image, and about 3 points with five.

### Design B

Superiority of the calibrated 4B over the no-image predictor, using the variance seen on VQA-RAD, the only development set where the image matters:

| Smallest gap to detect | 80% power | 90% power |
|---|---|---|
| 3 points | 4,915 | 6,580 |
| 5 points | 1,770 | 2,369 |
| 10 points | 443 | 593 |

On VQA-RAD the observed gap was 18.4 [9.6, 27.8] points, so a gap of that size would show with far fewer questions. The table is for detecting a much smaller one.

## 7. Analysis

- Calibrators, thresholds and any router are fitted on the calibration partition only, then frozen.
- One primary contrast and one primary coverage. Everything else is secondary and labelled so.
- 95% intervals from 2,000 paired bootstrap samples of whole patients (images for VinDr).
- Results are also reported per finding, sex and view where numbers allow.
- **Compute:** both models timed in the same run on mains power, with the power state logged. Median and 95th-percentile response times are reported, not only means.

## 8. Failure and stopping rules

| Trigger | Action |
|---|---|
| A cached prediction does not reproduce | Stop and find the cause |
| More than 1% of calls fail or cannot be parsed | Stop, fix, and restart on untouched data |
| The blind check fails on development data | Fix the matching rules before the evaluation pool is locked |
| The locked evaluation pool turns out to contain shortcuts | Report it. The pool is not rebuilt (*corrected 2026-12-23*) |
| A patient or duplicate image is found across partitions | Discard the evaluation result |
| Design A: the calibration data show no gain over random escalation | Do not open the evaluation partition |
| Any look at evaluation results before the lock | The evaluation is spent and must be replaced |

There is no interim analysis.

## 9. Known limits

- **Contamination.** Qwen's training data is undisclosed, so exposure to any public image or question cannot be ruled out.
- **Labels.** MIMIC-Ext answers come from reports, not from reading the image. VinDr labels come from radiologists reading the image, but for a fixed list of findings.
- **Scope.** Chest X-rays, English, template-like yes/no questions, two models of one family, one laptop.
- **No clinical claim** can follow from either design.

## 10. Decisions needed before a lock

1. ❓ Design A, Design B, or neither.
2. ❓ Primary coverage: 70% is proposed.
3. ❓ The margin, its clinical justification, and the power.
4. ❓ Evaluation data, and Phase C approval if an official test split is used.
5. ❓ The 4B's precision.
