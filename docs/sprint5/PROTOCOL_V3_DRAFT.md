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

- **Selection never uses labels** or correctness. Labels are used only to score.
- **Random selection** leaves both measures unchanged on average, so each difference is a comparison with random selection.
- **The follow share is not ours.** arXiv:2606.17710 publishes it as "OFR". We compute it on both films of a pair.

## 3. The brief's endpoint does not answer the question by itself

It rises whenever confidence tracks correctness, whatever the answers depend on. We scored six invented readers whose habits are known (`scripts/endpoint_check.py`; no model and no data involved):

| Invented reader | Gain, points | Change in follow share, points | Follow share: all → kept |
|---|---|---|---|
| Reads every film equally well | **+7.4** | 0.0 | 79% → 79% |
| The same, but leans towards "no" | +1.4 | −4.4 | 65% → 61% |
| The same leaning reader, recalibrated | +7.3 | 0.0 | 79% → 79% |
| Sees three findings, and is unsure about the other three | +8.0 | **+3.3** | 76% → 79% |
| Sees three findings, and answers the rest fairly surely from the question alone | **+1.2** | **−1.7** | 59% → 57% |
| Sees three findings, and answers the rest very surely from the question alone | −6.6 | −10.8 | 49% → 38% |

- **First row:** confidence has nothing to prefer, yet the gain is large.
- **Fifth row:** confidence favours answers taken from the question, yet the gain is still positive. **The brief's endpoint would give the wrong answer here.**
- **The change in follow share has the right sign in every row.** It is above zero exactly when right answers that follow the finding are kept more often than right answers that do not.
- **Its level must be reported too.** The first reader shows no change, but 21% of its kept right answers would have been the same on the partner film.
- **A lean must be removed first.** Leaning towards "no" looks like a preference for shortcuts (−4.4) and disappears after calibration.

## 4. Proposed endpoints ❓

| | Endpoint | Model and confidence |
|---|---|---|
| **Primary** | Change in follow share at 70% of answers kept | Qwen3-VL-4B NF4, calibrated on the calibration pairs |
| Key secondary 1 | The brief's endpoint: gain at 70% of pairs kept | The same |
| Key secondary 2 | Both measures with raw confidence | The same |
| Key secondary 3 | All of the above | Qwen3-VL-2B |

**How the primary result will be read:**

| 95% interval of the change | Conclusion |
|---|---|
| Entirely above 0 | Confidence prefers right answers that follow the finding |
| Entirely below 0 | Confidence prefers right answers that do not follow it |
| Contains 0 and lies within ±5 points | Any preference is smaller than five points |
| Contains 0 and is wider | Inconclusive |

In all four cases the follow share among kept answers is stated beside it.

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
| Fewer pairs exist than planned | State the smallest detectable difference **before** the evaluation pool is opened |
| The locked evaluation pool contains a shortcut | Report it. Do not rebuild |
| Anyone sees evaluation answers before approval | The pool is spent |

## 8. Known limits

- **"Follows the label" is not "looked at the finding".** The answer may have changed because of something else that differs between the films, such as the hospital.
- **Unanimous labels** leave out the hard films.
- **No patient IDs in VinDr-CXR.** Two films of one patient may be in the pool, which would make the intervals too narrow.
- **Intervals ignore** the uncertainty of the fitted calibration.
- **Contamination** cannot be excluded. Qwen's training data is undisclosed.
- **Scope:** adult chest X-rays from two hospitals in Hanoi, six findings, one question wording, English.
- **No clinical claim** can follow. Nobody has justified 70% coverage or five points clinically.

## 9. Decisions needed before a lock

1. ❓ Primary endpoint: the change in follow share (recommended), or the brief's gain.
2. ❓ Calibrated confidence for the primary analysis (recommended), or raw.
3. ❓ One primary model (4B recommended) or two, and whether to add MedGemma.
4. ❓ 70% coverage and five points: keep them as planning values, or replace them with values a clinician can justify.
5. ❓ The radiologist who reviews the findings, the wording and the eligibility rules.
