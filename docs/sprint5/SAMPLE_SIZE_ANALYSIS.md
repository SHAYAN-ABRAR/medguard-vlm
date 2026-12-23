# Sample size (Sprint 5, task 7)

**Planning assumptions, not results.** No data were read. Reproduce with `scripts/endpoint_check.py` (noise and ceiling of the recommended endpoint) and `scripts/pair_sample_size.py` (everything else). They write `endpoint_check.json` and `sample_size.json` in `results/sprint5/`.

## 1. Answer

For the recommended endpoint (change in net follow share, PROTOCOL_V3_DRAFT.md §2) at 80% power. The same number is enough for the brief's endpoint if the model is right on both films for 40% of pairs:

| Smallest difference to detect | Evaluation pairs | Films used, all partitions | Films to download | VinDr-CXR disk space | Within the draft limits? |
|---|---|---|---|---|---|
| 3 points | 1,079 | 3,178 | 4,617 | 52.8 GB | **No** |
| **5 points** | **389** | **1,798** | **2,547** | **29.1 GB** | **Yes** |
| 10 points | 98 | 1,216 | 1,674 | 19.2 GB | Yes |

- **The old figure of 1,770 questions does not apply.** It was for comparing error rates on single questions.
- **The draft limit is 600 evaluation pairs:** 2,220 films used, 3,180 downloaded, 36.4 GB. It would detect about 4 points.
- **Free space:** 50 GB on G:, so three points does not fit there either.
- **Enough pairs are not enough.** The endpoint can move by five points only if the model reads some findings much better than others (§5).
- **Unknown:** whether the dataset holds enough pairs. Only its label file can say.

"Films used" includes 120 development pairs, 240 calibration pairs and 300 unmatched films. Half as many films again are downloaded for the pairs, because sex, age and scanner fields are known only once a film is on disk.

## 2. Evaluation pairs needed

Both tables show 80% / 90% power, two-sided 5% test, 70% coverage. The design effect allows for unknown links between pairs, such as one patient behind several films. The plan uses 1.15.

**The recommended endpoint: change in the net follow share**

| Change | Design effect 1.0 | 1.15 | 1.3 |
|---|---|---|---|
| 3 points | 939 / 1,257 | **1,079** / 1,445 | 1,220 / 1,633 |
| 5 points | 338 / 453 | **389** / 520 | 440 / 588 |
| 10 points | 85 / 114 | **98** / 130 | 110 / 147 |

**The brief's endpoint: gain in pairs right on both films**

| Right on both, all pairs | Gain | Design effect 1.0 | 1.15 | 1.3 |
|---|---|---|---|---|
| 10% | 3 points | 222 / 297 | 255 / 341 | 288 / 386 |
| 10% | 5 points | impossible | impossible | impossible |
| 10% | 10 points | impossible | impossible | impossible |
| 20% | 3 points | 513 / 687 | 590 / 790 | 667 / 893 |
| 20% | 5 points | 166 / 223 | 191 / 256 | 216 / 289 |
| 20% | 10 points | impossible | impossible | impossible |
| 30% | 3 points | 730 / 977 | 840 / 1,124 | 949 / 1,270 |
| 30% | 5 points | 252 / 337 | 289 / 387 | 327 / 438 |
| 30% | 10 points | 58 / 77 | 66 / 89 | 75 / 100 |
| 40% | 3 points | 872 / 1,167 | 1,003 / 1,342 | 1,134 / 1,517 |
| 40% | 5 points | 310 / 415 | 356 / 477 | 403 / 539 |
| 40% | 10 points | 77 / 103 | 88 / 118 | 100 / 133 |
| 50% | 3 points | 939 / 1,257 | 1,080 / 1,446 | 1,221 / 1,634 |
| 50% | 5 points | 341 / 457 | 392 / 525 | 444 / 594 |
| 50% | 10 points | 89 / 119 | 102 / 137 | 116 / 155 |
| 60% | 3 points | 932 / 1,247 | 1,072 / 1,434 | 1,211 / 1,621 |
| 60% | 5 points | 346 / 463 | 398 / 532 | 449 / 602 |
| 60% | 10 points | 95 / 127 | 109 / 146 | 123 / 164 |

- **389 pairs cover the brief's endpoint** for five points when 20 to 40% of pairs are right on both films. At 50 or 60% it needs 392 or 398, and below about 12% it cannot reach five points at all.
- **Two primary models instead of one** (each tested at 2.5%): 471 pairs.
- **Single findings are descriptive only.** With 100 pairs, a finding's sensitivity + specificity − 1 is known to about ±11 to 14 points, and the brief's endpoint within that finding to about ±6 to 7.

## 3. Which rate to expect

It follows from accuracy on single films and from how strongly the two answers of a pair go together:

| Accuracy per film | Correlation −0.2 | 0 | +0.2 |
|---|---|---|---|
| 60% | 31% | 36% | 41% |
| 65% | 38% | 42% | 47% |
| 70% | 45% | 49% | 53% |
| 75% | 53% | 56% | 60% |
| 80% | 61% | 64% | 67% |

A model that leans to one answer has a negative correlation.

**The 40% in the plan is a guess, and probably a high one.** Published figures for similar tests:

| Source | Right on both films |
|---|---|
| arXiv:2606.17710, four systems that use the chest X-ray | About 29 to 45%, by our arithmetic from its 48–60% follow shares and an accuracy of 60 to 75% |
| The same paper, systems that ignore the image | 0% |
| DualRead, SLAKE | About 34%, by our arithmetic |
| MediConfusion, pairs chosen to confuse | Mostly at or below 25%, which is guessing |
| Madarapu et al., search excerpts only | 5 to 9% |

A lower rate does not raise the number of pairs, but it lowers the ceiling of both endpoints (§5). The development pairs will give a first estimate. The plan should be recomputed from it **before** the evaluation pool is opened.

## 4. Calibration pairs

The frozen threshold aims at 70% coverage. How close it lands depends on the calibration set:

| Calibration pairs | True coverage, 95% range |
|---|---|
| 240 (draft) | 70 ± 4.1 points if the two films of a pair are independent, ± 5.8 if they are not |
| 323 | 70 ± 5 points in the worse case |

## 5. What five points would mean

- **For the recommended endpoint:** suppose the model tells three findings apart well (sensitivity + specificity − 1 of 80%) and three not at all. Five points then means that the three good findings' share of the right answers rises by about six points.
- **Its ceiling depends on how much the findings differ.** If selection kept the best-read findings first, the change would be at most:

  | Sensitivity + specificity − 1 of the six findings | Largest change |
  |---|---|
  | Three at 80%, three at 0% | 14 points |
  | 70, 60, 50, 40, 30 and 20% | 8 points |
  | Three at 60%, three at 30% | 6 points |
  | All alike | 0 |

  So five points is a large effect. The development and calibration pairs have to show that it is possible **before** the evaluation pool is opened.
- **For the brief's endpoint,** five points of gain means the kept pairs are right on both films 16.7 points more often than the rejected ones. Even a perfect ranking cannot gain more than 4.3, 8.6, 12.9, 17.1, 21.4 or 25.7 points when 10, 20, 30, 40, 50 or 60% of all pairs are right on both.
- **No clinical meaning.** Neither the five points nor the 70% coverage has a clinical justification. Both were chosen for planning. A clinician has to say what difference would matter.

## 6. Method and limits

- **The recommended endpoint was planned by simulation.** 200 invented readers with random habits each took 100 simulated studies of 400 pairs. The plan uses a standard error of 1.64 points, which 95% of them stay below. The noisiest reader had 2.25 points and would need about 730 pairs.
- **The brief's endpoint was planned by a formula, checked by simulation.** In 4,000 simulated studies, the planned number of pairs gave 82 to 84% power where 80% was intended. The formula adds the most that estimating the cut-off can cost.
- **The change in follow share** is now a secondary measure. It needs fewer pairs, for example 282 for five points when 40% are right on both. The full table is in `sample_size.json`.
- **Not covered:** the uncertainty of the fitted calibration, and a design effect above 1.3.
