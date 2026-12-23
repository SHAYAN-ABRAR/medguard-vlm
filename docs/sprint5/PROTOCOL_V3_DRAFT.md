# Protocol V3: DRAFT for discussion

**Not final, not approved, not to be run.** It replaces PROTOCOL_V2_DRAFT.md. Items marked ❓ need the researcher's decision before anything is locked.

## 1. Research question

> Does confidence-based selective prediction preferentially retain correct, image-dependent medical VLM answers, or does it retain answers supported primarily by dataset shortcuts?

**Setting:** pairs of real adult chest X-rays with the same yes/no question and opposite labels (MATCHED_PAIR_PROTOCOL.md). The model answers each film alone. The 70% of answers with the highest confidence are kept.

## 2. What is measured

Each pair has one of three outcomes: **right on both films**, **the same answer twice** (right on exactly one film, whatever the reason), or **wrong on both**.

| Measure | Definition |
|---|---|
| **Gain** (the brief's endpoint) | Share of pairs right on both films among the 70% of pairs with the highest confidence, minus the share among all pairs. A pair's confidence is the lower of its two |
| **Follow share** | Of the right answers, the share whose partner film was also answered correctly. These are the right answers that changed when the label did |
| **Change in follow share** (recommended endpoint) | Follow share among the kept 70% of answers, minus the follow share among all answers |
| **Same-label flips** | Of the right answers, the share that another film with the same finding and the same label would have changed |
| **Net follow share** (required check) | Follow share minus same-label flips. It is 0 for answers that are fixed and for answers that change at random |

- **Selection never uses labels** or correctness. Labels are used only to score.
- **Random selection** leaves every measure unchanged on average, so each change is a comparison with random selection.
- **None of this is ours.** arXiv:2606.17710 publishes the follow share as "OFR", one minus the same-label flips as "UAR", and the net follow share as "SSP". New here would only be comparing them before and after selection.

## 3. No single measure is enough

We scored nine invented readers whose habits are known (`scripts/endpoint_check.py`; no model and no data involved):

| # | Invented reader | Gain, points | Change in follow share, points | Net follow share of kept answers |
|---|---|---|---|---|
| 1 | Reads every film equally well | **+7.4** | 0.0 | 58% |
| 2 | The same, but leans towards "no" | +1.4 | −4.4 | 45% |
| 3 | Reader 2, recalibrated | +7.3 | 0.0 | 58% |
| 4 | Sees three findings, and is unsure about the other three | +8.0 | +3.3 | 59% |
| 5 | Sees three findings, and answers the rest fairly surely from the question alone | **+1.2** | −1.7 | 36% |
| 6 | Sees three findings, and answers the rest very surely from the question alone | −6.6 | −10.8 | 28% |
| 7 | Reads half of the films, and says a very sure "no" to the rest | −9.7 | −5.5 | 50% |
| 8 | Reader 7, recalibrated | +5.1 | **+5.3** | 35% |
| 9 | **Never reads a film:** sure but random answers for three findings, an unsure fixed answer for the rest | **+5.4** | **+10.7** | **0%** |

- **The brief's endpoint cannot stand alone.** It is large when confidence has nothing to prefer (1). It is positive when confidence favours answers taken from the question (5), and even when no film is read (9).
- **The change in follow share is negative in every row where confidence favours fixed answers** (2, 5, 6, 7).
- **A rise in the follow share needs a check.** Reader 9 never reads a film, but its answers change at random, and that looks like following. The net follow share of 0 gives it away.
- **Calibration answers a different question.** It removes a simple lean (3), but it can also reverse the sign (8). So raw confidence is proposed for the primary analysis, with calibrated confidence beside it.

*Changed on the day it was written:* a first version recommended calibrated confidence and had no same-label check. Readers 7 to 9 showed why that was wrong.

## 4. Proposed endpoints ❓

| | Endpoint | Model and confidence |
|---|---|---|
| **Primary** | Change in follow share at 70% of answers kept | Qwen3-VL-4B NF4, raw confidence |
| **Required check** | Net follow share among the kept answers | The same |
| Key secondary 1 | The brief's endpoint: gain at 70% of pairs kept | The same |
| Key secondary 2 | All of the above with confidence calibrated on the calibration pairs. If a fall disappears, it was a lean towards one answer | The same |
| Key secondary 3 | All of the above | Qwen3-VL-2B |

**How the primary result will be read:**

| 95% interval of the change | Conclusion |
|---|---|
| Entirely below 0 | Confidence prefers right answers that are less tied to the finding |
| Entirely above 0, and the net follow share of the kept answers is clearly above 0 | Confidence prefers right answers that follow the finding |
| Entirely above 0, but the net follow share is not clearly above 0 | Confidence prefers answers that change at random. Nothing is shown about the finding |
| Contains 0 and lies within ±5 points | Any preference is smaller than five points |
| Contains 0 and is wider | Inconclusive |

In every case the follow share and the net follow share of the kept answers are stated beside it, and the table of single findings has to agree with the conclusion.

## 5. Also reported

- **Error among the kept 70% of answers,** and the share of pairs that this leaves complete.
- **Missed findings, false alarms and abstentions**, separately for films with and without the finding.
- **All controls** in CONTROL_POLICY_SPECIFICATION.md: no film, blank film, swapped films, metadata.
- **AURC, AUROC, Brier score and calibration error.**
- **Each finding** with at least 20 pairs, with intervals. Descriptive only.
- **Gain within each finding.** Pooled, a model can gain merely by keeping the easy findings.
- **The unmatched films,** which keep the dataset's own mix of answers, next to each finding's base rate. No clinical prevalence can be claimed for them.

**Two analyses are kept apart:**

| | Retrospective audit (primary) | Frozen threshold (secondary) |
|---|---|---|
| Asks | What does ranking by confidence favour? | What happens when each film is judged alone? |
| Coverage | 70% by construction | Whatever the threshold gives, and reported |
| Cut-off comes from | The ranking of the scored films | The calibration pairs, fixed beforehand |
| Could be used on new films | No | In form, yes. It is not validated for any use |

**Weak point: two small general models of one family.** The closest papers test five to eight. MedGemma 1.5 4B is the natural addition: it fits this GPU, and VinDr-CXR is not among its disclosed training data. It needs its licence accepted and an 8.6 GB download ❓.

## 6. Data, models and size

- **Data:** VinDr-CXR official training films, rules in MATCHED_PAIR_PROTOCOL.md. MIMIC-Ext-MIMIC-CXR-VQA only as a separate validation, never pooled.
- **Models:** Qwen3-VL-2B-Instruct (`89644892e4d85e24eaac8bacfd4f463576704203`, bf16) and Qwen3-VL-4B-Instruct (`ebb281ec70b05090aa6165b016eac8ec08e71b17`, NF4). The prompt and 768 px size are those of the pilot's first look.
- **Size:** 356 evaluation pairs for five points at 80% power, more if they exist, 600 at most. 240 calibration and 120 development pairs. See SAMPLE_SIZE_ANALYSIS.md.

## 7. Analysis rules

- **Fitted on the calibration pairs only,** then frozen: calibration, the threshold, the metadata predictor.
- **Intervals:** 95%, from 2,000 bootstrap samples of whole pairs, drawn within each finding.
- **One primary test** at 5%, two-sided. If both models become primary: 2.5% each, and 431 pairs.
- **Everything else is secondary** and labelled so.
- **No interim analysis.**

| If this happens | Then |
|---|---|
| A model call returns no probabilities for "yes" and "no" | The run stops. Find the cause before going on |
| The development pairs contain a shortcut | Tighten the limits while the rules are still a draft |
| On the development pairs, the primary model is right on both films no more often than wrong on both | It does not read these findings, so there is nothing to compare. Do not open the evaluation pool |
| Fewer pairs exist than planned | State the smallest detectable difference **before** the evaluation pool is opened |
| The locked evaluation pool contains a shortcut | Report it. Do not rebuild |
| Anyone sees evaluation answers before approval | The pool is spent |

## 8. Known limits

- **"Follows the label" is not "looked at the finding".** The answer may have changed because of something else that differs between the films, such as the hospital.
- **The design judges findings better than single films.** The partner film belongs to another person, so its answer shows how the model treats that finding. It cannot show whether one particular film was read.
- **Unanimous labels** leave out the hard films.
- **No patient IDs in VinDr-CXR.** Two films of one patient may be in the pool, which would make the intervals too narrow.
- **Intervals ignore** the uncertainty of the fitted calibration.
- **Contamination** cannot be excluded. Qwen's training data is undisclosed.
- **Scope:** adult chest X-rays from two hospitals in Hanoi, six findings, one question wording, English.
- **No clinical claim** can follow. Nobody has justified 70% coverage or five points clinically.

## 9. Decisions needed before a lock

1. ❓ Primary endpoint: the change in follow share with the net follow share as a check (recommended), or the brief's gain.
2. ❓ Raw confidence for the primary analysis (recommended), or calibrated.
3. ❓ One primary model (4B recommended) or two, and whether to add MedGemma.
4. ❓ 70% coverage and five points: keep them as planning values, or replace them with values a clinician can justify.
5. ❓ The radiologist who reviews the findings, the wording and the eligibility rules.
