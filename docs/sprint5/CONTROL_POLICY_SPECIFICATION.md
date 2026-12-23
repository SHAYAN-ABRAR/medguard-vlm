# Policies and controls (Sprint 5, task 4)

**Status: DRAFT.** All nine are implemented (`scripts/run_matched_pairs.py`, `scripts/analyze_matched_pairs.py`, `evaluation/pairs.py`) and tested on artificial films. Nothing was run on real films.

Every policy is reduced to one number per question and film: the log-odds of "yes". A positive number means "yes", and its size is the confidence. For the models it comes from the probabilities of "yes" and "no" at the first word of the answer, with no sampling, so a rerun gives the same answer.

## 1. The nine policies

| # | Policy | What it sees | What it tells us |
|---|---|---|---|
| 1 | Question only, Qwen | The question. No image | **True text-only control:** what the wording alone suggests |
| 2 | Question and metadata | Finding asked about, sex, age, film size and shape, stored bits, photometric type | Whether matching left a clue. **Not text-only** |
| 3 | Qwen3-VL-2B | Question and real film | Secondary model |
| 4 | Qwen3-VL-4B, NF4 | Question and real film | Proposed primary model |
| 5 | Blank film, both models | Question and a uniform grey film of the same size | What the presence and shape of an image add |
| 6 | Swapped film, both models | The question, answered on another real film | How often a right answer changes with an opposite-label film (follow share), and with another film of the same label (same-label flips). The difference, the net follow share, is the basis of the recommended endpoint |
| 7 | Random selection at 70% | Nothing | The reference for policies 8 and 9 |
| 8 | Confidence selection at 70% | The model's own confidence, raw and calibrated | Which answers confidence favours |
| 9 | Calibrated confidence, frozen threshold | As 8, with the calibration and the threshold fixed on the calibration pairs | What happens when each film is judged alone |

- **One more text-only control** applies to the unmatched films: each finding's base rate, learned from the calibration partition. It shows how far guessing "no" for rare findings gets.
- **Same inputs for every model policy.** Prompt, image size and calibration data are identical.
- **No learned router, detector or extra model** was added.

## 2. True by construction, so not findings

| On matched pairs | Why |
|---|---|
| Question only gets exactly 50% of films and no pair right | Both films get the same answer. Anything else means the pool is broken |
| Accuracy on the opposite-label film is one minus the ordinary accuracy | The partner is already in the pool. The swap adds no new information, only another view of it |
| Random selection leaves every rate unchanged on average | So it is computed exactly, not simulated |
| Balanced labels | Error rates here do not describe any clinic |

The text-only control is therefore a check of the construction on matched pairs, and **informative only on the unmatched films**.

## 3. What calibration can change

The brief says that Platt scaling alone does not improve a model's ranking. That is right for ranking by the probability of "yes". It is not the whole story for confidence in a yes/no answer:

- **The slope** changes no answer and no order.
- **The intercept** moves the boundary between "yes" and "no". Some answers flip, and their confidence is re-ordered.

This matters here, because both models leaned before calibration in Sprint 4, and in opposite directions. The 4B missed 35% of abnormal questions and raised false alarms on 15% of normal ones. For the 2B it was 21% and 50%. Raw and calibrated confidence can therefore disagree, even in sign (PROTOCOL_V3_DRAFT.md, readers 8 and 9), and both are reported.

## 4. Compute

Measured on artificial films of VinDr-CXR's usual size (2784 × 2440), mains power, median seconds per call:

| | No film | Real film | Blank film |
|---|---|---|---|
| Qwen3-VL-2B | 0.15 | 0.27 | 0.27 |
| Qwen3-VL-4B NF4 | 0.13 | 0.45 | 0.45 |

Reading one film from disk takes 0.14 s uncompressed and 0.70 s in JPEG 2000 (one film measured).

| Work | 2B | 4B |
|---|---|---|
| Evaluation partition, 1,500 films, real and blank | 0.3–0.5 h | 0.4–0.7 h |
| All partitions, 2,220 films | 0.4–0.8 h | 0.6–1.0 h |
| **Each further image intervention**, 1,500 films | about 7 min | about 11 min |
| Swapped films | none | none |
| Question only | one call per question text | one call per question text |

- **Blank films cost half of all model time.** They are the only control that needs a second pass.
- **Memory:** one model at a time fits in 8 GB.

## 5. Not included

- **Noise, or a photograph of something else.** Published work already compares these, and they would not change our main question.
- **Masking the radiologists' boxes.** It needs the box files, and it asks a different question.
- **More models.** The brief excludes them for this sprint. Section 5 of PROTOCOL_V3_DRAFT.md explains why the next one may need a medical model.
