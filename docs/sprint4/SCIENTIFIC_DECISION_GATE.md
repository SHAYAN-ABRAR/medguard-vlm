# Scientific decision gate (Sprint 4, task 8)

> **Clarification, 2026-12-23 (Sprint 5).** "SLAKE" in this document means the 550 closed yes/no abnormality questions used here, 9% of the 5,972 English training and validation questions. The no-image result holds for that subset. It does not show that SLAKE as a whole is visually uninformative. Likewise, the 4B's added value as a Sprint 3 verifier became inconclusive under the no-image control; it was not disproved. The text and numbers below are unchanged.

## Recommendation: **STOP/PIVOT**

Stop developing the 2B→4B cascade. The rule was committed (`d3430c1`) before any end-to-end result was computed, and two of its three stopping conditions are met.

## 1. The rule and the result

The primary budget was chosen from measured cost alone: the largest escalation share that keeps the cascade at least 10% cheaper than the 4B. That is **30%**.

| Condition | Result | Met? |
|---|---|---|
| **Stop if S1:** no useful budget saves at least 10% | 30% escalation saves 15% | No |
| **Stop if S2:** no cheaper budget reaches the 4B's error rate, *and* the cascade is no better than a coin flip between the models | Error is higher at every cheaper budget. Against the coin flip: +2.2 [0.1, 4.2] points | **Yes** |
| **Stop if S3:** no distinguishable advantage over random escalation | +0.8 [−0.6, 2.1] points | **Yes** |
| Go needs G2: no worse than the 4B, pooled and in each dataset | +3.8 [0.7, 6.7] pooled; +4.4 on VQA-RAD; +5.2 on SLAKE | No |
| Go needs G3: better than random escalation, pooled and in each dataset | Not pooled, and worse on SLAKE | No |
| Go needs G4: no worse than every matched-compute control | Worse than the coin flip and the learned router | No |

Values are differences in error rate at 70% coverage, in points. Positive means the cascade is worse.

**The verdict is stable.** Six other settings give the same answer: other timings, int8, batching, a shared calibrator, equal question features, and VQA-RAD alone. One of them clears S3 (a shared calibrator), but it still meets S2.

## 2. Why it fails

1. **The 2B is not cheap enough.** One 2B call costs 55% of a 4B call, so there is little left to save.
2. **Uncertainty is the wrong signal here.** The least certain questions are the ones an abstaining system would drop anyway, and the 4B is not reliably right on them.
3. **A simpler option wins.** Sending a random share of questions straight to the 4B uses the same compute and makes fewer errors.

## 3. A finding that matters more than the cascade

**SLAKE cannot measure visual reliability.** A predictor that never sees the image makes 8.2% errors there at 70% coverage. The calibrated 4B makes 13.8% and the 2B 18.7%. Only VQA-RAD, with 262 development questions, tests whether the models use the image.

### Correction to Sprint 3

Sprint 3 reported that the 4B's confidence met its gate and replicated on SLAKE. Repeating that test exactly, and then giving the baseline the question type, body region and image size:

| Reduction in log-loss from adding the 4B | As in Sprint 3 | With the question features in the baseline |
|---|---|---|
| Exploration (364 claims) | 0.090 [0.048, 0.131] | **0.020 [−0.006, 0.046]** |
| Replication on SLAKE dev_b (191 claims) | 0.094 [0.044, 0.141] | **0.025 [−0.002, 0.048]** |

Both intervals now include 0. **Most of the 4B's apparent value as a verifier came from information available without looking at the image.** The Sprint 3 documents carry a dated correction.

## 4. What this does not show

- That cascades never work. This is one pair of models, one uncertainty signal and one machine.
- That the 4B is reliable. On VQA-RAD it still errs on 21% of the questions it chooses to answer.
- Anything clinical. Labels are dataset reference answers, and the questions were reused from earlier sprints.

## 5. Prior work

The idea is not new, and no novelty is claimed. Titles and dates were checked on arXiv; the two medical papers were read only as abstracts.
- **Cascades and routing for language models:** FrugalGPT (2305.05176), AutoMix (2310.12963), Hybrid LLM (2404.14618), RouteLLM (2406.18665), and a unified treatment of both (2410.10347).
- **Medical imaging, October 2026:** a confidence-gated cascade for triage (2610.02269), and decision-time escalation for chest X-ray models (2610.02270). Both abstracts report better cost–quality trade-offs. Their settings differ from ours, and they should be read in full before any further work on this idea.

## 6. Recommended pivot

1. **Fix the measurement before the method.** Use questions that cannot be guessed blind, with labels from radiologists who read the image. VinDr-CXR fits best once access is granted.
2. **Ask a simpler question first.** How much does a calibrated 4B, allowed to abstain, add over a predictor that never sees the image?
3. **Report a no-image baseline with every result** from now on.
4. **Do not tune further on VQA-RAD dev or SLAKE.** Both are used up.

PROTOCOL_V2_DRAFT.md sets this out as Design B.
