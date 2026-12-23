# Sample size (Sprint 5, task 7)

**Planning assumptions, not results.** No data were read. Reproduce with `scripts/pair_sample_size.py`, which writes every number to `results/sprint5/sample_size.json`.

## 1. Answer

At 80% power, assuming the model is right on both films for 40% of pairs:

| Smallest difference to detect | Evaluation pairs | Films used, all partitions | Films to download | VinDr-CXR disk space | Within the draft limits? |
|---|---|---|---|---|---|
| 3 points | 1,003 | 3,026 | 4,389 | 50.2 GB | **No** |
| **5 points** | **356** | **1,732** | **2,448** | **28.0 GB** | **Yes** |
| 10 points | 88 | 1,196 | 1,644 | 18.8 GB | Yes |

- **The old figure of 1,770 questions does not apply.** It was for comparing error rates on single questions.
- **The draft limit is 600 evaluation pairs:** 2,220 films used, 3,180 downloaded, 36.4 GB. It would detect about 4 points.
- **Free space:** 50 GB on G:, so three points does not fit there either.
- **Unknown:** whether the dataset holds enough pairs. Only its label file can say.

"Films used" includes 120 development pairs, 240 calibration pairs and 300 unmatched films. Half as many films again are downloaded for the pairs, because sex, age and scanner fields are known only once a film is on disk.

## 2. Evaluation pairs needed

Both tables show 80% / 90% power, two-sided 5% test, 70% coverage. The design effect allows for unknown links between pairs, such as one patient behind several films. The plan uses 1.15.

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
| 40% | 3 points | 872 / 1,167 | **1,003** / 1,342 | 1,134 / 1,517 |
| 40% | 5 points | 310 / 415 | **356** / 477 | 403 / 539 |
| 40% | 10 points | 77 / 103 | **88** / 118 | 100 / 133 |
| 50% | 3 points | 939 / 1,257 | 1,080 / 1,446 | 1,221 / 1,634 |
| 50% | 5 points | 341 / 457 | 392 / 525 | 444 / 594 |
| 50% | 10 points | 89 / 119 | 102 / 137 | 116 / 155 |
| 60% | 3 points | 932 / 1,247 | 1,072 / 1,434 | 1,211 / 1,621 |
| 60% | 5 points | 346 / 463 | 398 / 532 | 449 / 602 |
| 60% | 10 points | 95 / 127 | 109 / 146 | 123 / 164 |

**The recommended endpoint: change in the follow share** (defined in PROTOCOL_V3_DRAFT.md §2)

| Right on both, all pairs | Change | Design effect 1.0 | 1.15 | 1.3 |
|---|---|---|---|---|
| 10% | 3 points | 599 / 801 | 688 / 921 | 778 / 1,041 |
| 10% | 5 points | 216 / 289 | 248 / 332 | 280 / 375 |
| 10% | 10 points | 54 / 73 | 62 / 83 | 70 / 94 |
| 20% | 3 points | 787 / 1,053 | 905 / 1,211 | 1,023 / 1,369 |
| 20% | 5 points | 284 / 379 | 326 / 436 | 368 / 493 |
| 20% | 10 points | 71 / 95 | 82 / 109 | 92 / 124 |
| 30% | 3 points | 779 / 1,043 | 896 / 1,199 | 1,013 / 1,356 |
| 30% | 5 points | 281 / 376 | 323 / 432 | 365 / 488 |
| 30% | 10 points | 71 / 94 | 81 / 108 | 92 / 122 |
| 40% | 3 points | 681 / 911 | 783 / 1,048 | 885 / 1,185 |
| 40% | 5 points | 245 / 328 | 282 / 378 | 319 / 427 |
| 40% | 10 points | 62 / 82 | 71 / 95 | 80 / 107 |
| 50% | 3 points | 545 / 730 | 627 / 839 | 709 / 949 |
| 50% | 5 points | 197 / 263 | 226 / 302 | 255 / 342 |
| 50% | 10 points | 50 / 66 | 57 / 76 | 64 / 86 |
| 60% | 3 points | 399 / 534 | 459 / 614 | 519 / 694 |
| 60% | 5 points | 144 / 193 | 166 / 221 | 187 / 250 |
| 60% | 10 points | 36 / 49 | 42 / 56 | 47 / 63 |

- **356 pairs cover the recommended endpoint** for five points at every rate in the table. They cover the brief's endpoint at 20 to 40%. At 50 or 60% it needs 392 or 398, and below about 12% it cannot reach five points at all.
- **Two primary models instead of one** (each tested at 2.5%): 431 pairs.
- **Single findings are descriptive only.** With 100 pairs the 95% interval is about ±6 to 7 points, and with 50 pairs ±8 to 9.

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

A lower rate does not raise the number of pairs, but it lowers the ceiling of the brief's endpoint (§5). The development pairs will give a first estimate. The plan should be recomputed from it **before** the evaluation pool is opened.

## 4. Calibration pairs

The frozen threshold aims at 70% coverage. How close it lands depends on the calibration set:

| Calibration pairs | True coverage, 95% range |
|---|---|
| 240 (draft) | 70 ± 4.1 points if the two films of a pair are independent, ± 5.8 if they are not |
| 323 | 70 ± 5 points in the worse case |

## 5. What five points would mean

- **A large effect inside the model.** For the brief's endpoint, five points of gain means the kept pairs are right on both films 16.7 points more often than the rejected ones. For the follow share, it means right answers that follow the finding are kept about 15 points more often than right answers that do not (for example 76% against 61%).
- **There is a ceiling.** Even a perfect ranking cannot gain more than 4.3, 8.6, 12.9, 17.1, 21.4 or 25.7 points when 10, 20, 30, 40, 50 or 60% of all pairs are right on both.
- **No clinical meaning.** Neither the five points nor the 70% coverage has a clinical justification. Both were chosen for planning. A clinician has to say what difference would matter.

## 6. Method and limits

- **Formulas, checked by simulation.** In 4,000 simulated studies, the planned number of pairs gave 82 to 84% power where 80% was intended. The follow-share formula asked for 389 pairs where simulation needed 400.
- **Kept on the careful side.** The formula for the brief's endpoint adds the most that estimating the cut-off can cost. The one for the follow share assumes confidence does not favour right answers, although it usually does.
- **Assumed:** 10% of pairs wrong on both films, for the follow share only.
- **Not covered:** the uncertainty of the fitted calibration, and a design effect above 1.3.
