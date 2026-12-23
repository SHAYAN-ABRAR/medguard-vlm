# Protocol V3: DRAFT for discussion

**Not final, not approved, not to be run.** It replaces PROTOCOL_V2_DRAFT.md. Items marked ❓ need the researcher's decision before anything is locked.

## 1. Research question

> Does confidence-based selective prediction preferentially retain correct, image-dependent medical VLM answers, or does it retain answers supported primarily by dataset shortcuts?

**Setting:** pairs of real adult chest X-rays with the same yes/no question and opposite labels (MATCHED_PAIR_PROTOCOL.md). The model answers each film alone. The 70% of answers with the highest confidence are kept.

## 2. What is measured

Each pair has one of three outcomes: **right on both films**, **the same answer twice** (right on exactly one film, whatever the reason), or **wrong on both**.

| Measure | Definition |
|---|---|
| **Follow share** | Of the right answers, the share whose partner film was also answered correctly. These are the right answers that changed when the label did |
| **Same-label flips** | Of the right answers, the share that another film with the same finding and the same label would have changed |
| **Net follow share** | Follow share minus same-label flips. It is 0 for answers that are fixed and for answers that change at random |
| **Change in net follow share** (recommended endpoint) | Net follow share among the kept 70% of answers, minus the net follow share among all answers |
| **Gain** (the brief's endpoint) | Share of pairs right on both films among the 70% of pairs with the highest confidence, minus the share among all pairs. A pair's confidence is the lower of its two |

- **What the net follow share means.** For one finding it equals sensitivity + specificity − 1: how well the model tells films with the finding from films without it. Over all findings it is the average of that number, weighted by the right answers. The recommended endpoint therefore says whether selection moves the right answers towards **findings the model can tell apart**.
- **What it cannot say:** whether one particular film was read, because the partner film belongs to another person.
- **Selection never uses labels** or correctness. Labels are used only to score.
- **Random selection** leaves every measure unchanged on average, so each change is a comparison with random selection.
- **None of these measures is ours.** arXiv:2606.17710 publishes the follow share as "OFR", one minus the same-label flips as "UAR", and the net follow share as "SSP". New here would only be comparing them before and after selection.

## 3. How the measures behave

We scored ten invented readers whose habits are known (`scripts/endpoint_check.py`; no model and no data involved). For them the right result is known. The **truth** is the share of right answers that came from reading the finding, among the kept answers minus among all. Everything is in points, and **bold** marks a misleading result:

| # | Invented reader | Truth | Gain | Change in follow share | Change in net follow share |
|---|---|---|---|---|---|
| 1 | Reads every film equally well | 0.0 | **+7.4** | 0.0 | 0.0 |
| 2 | The same, but leans towards "no" | 0.0 | +1.4 | **−4.4** | 0.0 |
| 3 | Reader 2, recalibrated | 0.0 | **+7.3** | 0.0 | 0.0 |
| 4 | Sees three findings, and is unsure about the other three | +8.2 | +8.0 | +3.3 | +6.6 |
| 5 | Sees three findings, and answers the rest fairly surely from the question alone | +0.8 | +1.2 | −1.7 | +0.4 |
| 6 | Sees three findings, and answers the rest very surely from the question alone | −13.5 | −6.6 | −10.8 | −7.8 |
| 7 | Reads half of the films of every finding, and says an unsure "no" to the rest | +16.7 | +9.3 | +3.6 | 0.0 (blind) |
| 8 | Reads half of the films of every finding, and says a very sure "no" to the rest | −22.2 | −9.7 | −5.5 | +0.1 (blind) |
| 9 | Reader 8, recalibrated | −9.8 | **+5.1** | **+5.3** | 0.0 (blind) |
| 10 | Never reads a film: sure but random answers for three findings, an unsure fixed answer for the rest | 0.0 | **+5.4** | **+10.7** | 0.0 |

Ten examples can be picked to suit an argument, so we also drew 1,600 readers with random habits. A change of more than three points pointed the wrong way this often:

| Measure | Raw confidence | Calibrated confidence |
|---|---|---|
| Gain (the brief's endpoint) | 35 of 541 (6.5%) | 36 of 555 (6.5%) |
| Change in follow share | 41 of 604 (6.8%) | 46 of 538 (8.6%) |
| **Change in net follow share** | **15 of 538 (2.8%)** | **9 of 490 (1.8%)** |

- **The brief's endpoint cannot stand alone.** It is large when confidence merely tracks correctness (1, 3), and positive when no film is read (10).
- **The follow share takes a lean for a shortcut (2)** and chance for following (10).
- **The net change was wrong least often.** Where it cannot see, it stays near 0 instead of pointing the wrong way.
- **Its blind spot is real.** In readers 7 to 9, confidence strongly prefers or avoids films that were read, and the net change does not notice.
- **The percentages compare the measures.** They depend on how the habits were drawn and predict no error rate for a real model.

*Corrected twice on the day it was written.* The first version recommended the change in follow share with calibrated confidence. The second used raw confidence and required the net follow share to stay above 0, but that check turned out to exclude nothing. The second version also said that the brief's endpoint has the wrong sign for reader 5; it does not.

## 4. Proposed endpoints ❓

| | Endpoint | Model and confidence |
|---|---|---|
| **Primary** | Change in net follow share at 70% of answers kept | Qwen3-VL-4B NF4, raw confidence |
| Key secondary 1 | The brief's endpoint: gain at 70% of pairs kept | The same |
| Key secondary 2 | Change in follow share | The same |
| Key secondary 3 | All of the above with confidence calibrated on the calibration pairs | The same |
| Key secondary 4 | All of the above | Qwen3-VL-2B |

**Why raw confidence:** it needs no fitted step. On the invented readers neither version was clearly more reliable for the recommended endpoint.

**How the primary result will be read:**

| 95% interval of the change | Conclusion |
|---|---|
| Entirely above 0 | Confidence prefers findings that the model can tell apart |
| Entirely below 0 | Confidence prefers findings that the model answers without telling the films apart |
| Contains 0 and lies within ±5 points | Any preference between these six findings is smaller than five points. Nothing is shown about single films |
| Contains 0 and is wider | Inconclusive |

- **If the follow share moves and the net follow share does not,** the kept answers change more, or less, from film to film whatever the label. That can be a lean, a default answer or chance.
- **Always stated beside it:** the net follow share of all answers and of the kept ones, and the table of single findings.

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
- **Size:** 389 evaluation pairs for five points at 80% power, more if they exist, 600 at most. 240 calibration and 120 development pairs. See SAMPLE_SIZE_ANALYSIS.md.

## 7. Analysis rules

- **Fitted on the calibration pairs only,** then frozen: calibration, the threshold, the metadata predictor.
- **Intervals:** 95%, from 2,000 bootstrap samples of whole pairs, drawn within each finding.
- **One primary test** at 5%, two-sided. If both models become primary: 2.5% each, and 471 pairs.
- **Everything else is secondary** and labelled so.
- **No interim analysis.**

| If this happens | Then |
|---|---|
| A model call returns no probabilities for "yes" and "no" | The run stops. Find the cause before going on |
| The development pairs contain a shortcut | Tighten the limits while the rules are still a draft |
| On the development pairs, the primary model is right on both films no more often than wrong on both | It does not read these findings, so there is nothing to compare. Do not open the evaluation pool |
| On the development and calibration pairs, even keeping the best-read findings first could not change the net follow share by five points (§8) | The study cannot answer its question. Do not open the evaluation pool ❓ *Proposed, not coded yet* |
| Fewer pairs exist than planned | State the smallest detectable difference **before** the evaluation pool is opened |
| The locked evaluation pool contains a shortcut | Report it. Do not rebuild |
| Anyone sees evaluation answers before approval | The pool is spent |

## 8. Known limits

- **"Follows the label" is not "looked at the finding".** The answer may have changed because of something else that differs between the films, such as the hospital.
- **The design judges findings, not single films.** The partner film belongs to another person, so its answer shows how the model treats that finding. It cannot show whether one particular film was read (readers 7 to 9 in §3).
- **The endpoint can move only if the model reads some findings much better than others.** If it kept the best-read findings first, the change could reach at most 14 points when three findings have a sensitivity + specificity − 1 of 80% and three have 0%. It could reach 6 points when three have 60% and three have 30%, and 0 when all six are alike.
- **Six findings are too few to speak for findings in general.** The result holds for these six.
- **Hiding the finding on the same film would not settle it either.** An answer close to the yes/no boundary is easier to tip. So even an invented reader that uses the finding on every film is less sure of the answers that change (77% against 93%). Such a study needs a comparison that allows for this.
- **Unanimous labels** leave out the hard films.
- **No patient IDs in VinDr-CXR.** Two films of one patient may be in the pool, which would make the intervals too narrow.
- **Intervals ignore** the uncertainty of the fitted calibration.
- **Contamination** cannot be excluded. Qwen's training data is undisclosed.
- **Scope:** adult chest X-rays from two hospitals in Hanoi, six findings, one question wording, English.
- **No clinical claim** can follow. Nobody has justified 70% coverage or five points clinically.

## 9. Decisions needed before a lock

1. ❓ The question itself: does confidence prefer **findings** the model can read (this design can answer it), or **films** it has read (it cannot)?
2. ❓ Primary endpoint: the change in net follow share (recommended), or the brief's gain.
3. ❓ Raw confidence for the primary analysis (recommended), or calibrated.
4. ❓ One primary model (4B recommended) or two, and whether to add MedGemma.
5. ❓ 70% coverage and five points: keep them as planning values, or replace them with values a clinician can justify.
6. ❓ The radiologist who reviews the findings, the wording and the eligibility rules.
