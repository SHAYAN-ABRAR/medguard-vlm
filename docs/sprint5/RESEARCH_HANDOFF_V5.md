# Research handoff v5: Sprint 5 (matched pairs, controls and feasibility)

**Date:** 2026-12-23. **From:** Claude Code. **To:** Shayan Abrar.

**No experiment was run.** This sprint wrote a draft protocol and the tools for it. The tools were tested on artificial films. No restricted data and no official test data were read, and nothing was tuned on VQA-RAD or SLAKE.

## 1. The answer: **HOLD**

The research question is still open and the tools to ask it are ready. The study cannot start, because two things are missing that only you can arrange: **access to VinDr-CXR** and **a radiologist**. A third is unknown until access is granted: how many usable pairs the dataset holds. Counting them takes minutes and no large download. See FEASIBILITY_DECISION.md.

## 2. What we learned

1. **Nobody we read has published the comparison, but the gap is narrow.** Opposite-label pairs, right-on-both scoring and confidence without the image all exist for medical images. The authors of arXiv:2606.17710 could combine them at any time. This can be a careful evaluation result, not a new method.

2. **No single measure answers the research question. That includes the one we first recommended.** On invented readers with known habits:

   | Invented reader | Brief's endpoint | Change in follow share | Net follow share of kept answers |
   |---|---|---|---|
   | Reads every film equally well, so there is nothing to prefer | +7.4 points | 0.0 | 58% |
   | Sees three findings, answers the other three fairly surely from the question alone | **+1.2 (wrong sign)** | −1.7 | 36% |
   | Never reads a film, but some of its random answers are sure | **+5.4 (wrong)** | **+10.7 (wrong)** | 0% |

   The **follow share** is the part of the right answers whose partner film was also answered correctly. The **net follow share** subtracts the answers that would also change on another film with the same label. We now recommend the change in follow share as the primary endpoint **with the net follow share as a required check**. The brief's endpoint stays as the first secondary measure.

3. **Five points is feasible on paper, three is not.** Five points needs 356 evaluation pairs, 28 GB of films and one to two hours of GPU time. Three needs 1,003 pairs and 50 GB. The old figure of 1,770 questions does not carry over.

4. **Calibration can change more than the brief assumed, even the sign of the result.** It never reorders the probability of "yes", but it moves the boundary between "yes" and "no". That can remove a simple lean towards one answer, and it can also hide a real preference for fixed answers. Both Qwen models leaned in Sprint 4. We therefore recommend raw confidence for the primary analysis, with calibrated confidence beside it.

5. **The planned rate of 40% right on both films is probably too high.** Published figures for similar tests run from 0 to about 45%. This does not raise the number of pairs, but below about 12% the brief's endpoint could not reach five points at all. The recommended one still could.

## 3. What was done

| Task | Result | Details |
|---|---|---|
| 1. Narrative | Sprint 3's verifier benefit is now stated as inconclusive. SLAKE statements are limited to the 550 questions used. The public repository and the audit before each push are recorded | Dated notes in `docs/sprint3/` and `docs/sprint4/`, README.md, CLAUDE.md |
| 2. Prior work | The seven named papers and nine closer ones compared; 384 supporting quotes checked by script | RELATED_WORK_NOVELTY_MATRIX.md |
| 3, 6. Pairs and data plan | Eligibility, matching, duplicates, partitions and locking, coded and tested on artificial films | MATCHED_PAIR_PROTOCOL.md |
| 4. Policies and controls | All nine implemented. True text-only controls are kept apart from the metadata predictor | CONTROL_POLICY_SPECIFICATION.md |
| 5. Endpoint | The brief's endpoint implemented as written, tested on nine invented readers, and an alternative with a check proposed | PROTOCOL_V3_DRAFT.md |
| 7. Sample size | Pairs, films, disk space and calibration for 3, 5 and 10 points | SAMPLE_SIZE_ANALYSIS.md |
| 8. Gate | HOLD, with conditions for lifting it and for stopping | FEASIBILITY_DECISION.md |

**Tests:** 291 pass, on artificial data only. As a check on the tests, 18 rules were broken on purpose, one at a time. Three breaks went unnoticed at first; tests were added, and all 18 are now caught.

## 4. Corrections and negative findings

- **The Sprint 4 VinDr-CXR builder was wrong.** It counted a finding that no reader had boxed as "absent". It never touched real data and has been removed. The new builder accepts only three explicit zeros.
- **The Sprint 4 rule to rebuild the evaluation pool was wrong.** Shortcuts are now looked for on development pairs only, and a shortcut in a locked pool is reported.
- **Two controls prove less than they seem to on matched pairs.** The question-only model gets exactly 50% by construction. Accuracy on the swapped film is one minus the ordinary accuracy.
- **Our first endpoint recommendation was incomplete.** It used calibrated confidence and had no check against random answers. This was found and corrected on the same day.
- **MIMIC-Ext does not meet the label requirement.** Software read its labels from reports. It can only be a separate validation, and only pleural effusion overlaps with the VinDr-CXR findings.
- **The closest published evidence contradicts itself.** arXiv:2606.17710 reversed its finding on confidence between versions 2 and 3 without saying so.
- **Open data would not solve the size problem.** The one open alternative found has 1,695 patients, too few for five points.
- **Registry wording:** two debug runs of 2026-12-23 say "official train", but their films were artificial. The dataset column says so. Later runs are labelled "artificial films".

## 5. To reproduce

No GPU and no restricted data needed:

```bash
.venv/Scripts/python.exe -m pytest
.venv/Scripts/python.exe scripts/pair_sample_size.py
.venv/Scripts/python.exe scripts/endpoint_check.py
.venv/Scripts/python.exe scripts/build_matched_pairs.py --dataset vindr_cxr --synthetic --labels-only
.venv/Scripts/python.exe scripts/build_matched_pairs.py --dataset vindr_cxr --synthetic
```

Aggregate results are in `results/sprint5/`. The steps for real data are in MATCHED_PAIR_PROTOCOL.md §7, for your own terminal only.

## 6. Decisions for you

1. **Accept the HOLD,** and set a date after which it becomes a STOP (31 March 2027 suggested).
2. **Primary endpoint:** the change in follow share with the net follow share as a check (recommended), or the brief's.
3. **Confidence for the primary analysis:** raw (recommended), or calibrated.
4. **Models:** the 4B as the one primary model (recommended), or both. Whether to add MedGemma 1.5 4B, which needs its licence accepted and an 8.6 GB download.
5. **70% coverage and five points:** neither has a clinical justification. Keep them as planning values, or replace them with a clinician's.
6. **Pushing:** the Sprint 5 commits and one small earlier commit are local only. Each push needs your authorization.

**Only you can arrange:** PhysioNet credentialing and the VinDr-CXR agreement; a radiologist; the two papers whose full text refused automated access; the polarity review sheet, open since Sprint 2; and a software licence, which the public repository still lacks.

## 7. Limits

- **The planning numbers are assumptions.** No pair of real films has been scored.
- **The invented readers show how the measures behave.** They say nothing about Qwen.
- **The literature review is not systematic.** Two papers could be read only as an abstract or excerpts, and ten only in the relevant parts.
- **Timing** comes from 34 artificial films on this laptop.
- **Nothing here supports a clinical claim.**
