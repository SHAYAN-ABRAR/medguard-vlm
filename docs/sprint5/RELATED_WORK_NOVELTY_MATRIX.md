# Related work and novelty matrix (Sprint 5, task 2)

**Date:** 2026-12-23. **Question checked:** when a medical vision-language model (VLM) answers only the questions it is confident about, do the answers it keeps depend on the image, or on shortcuts?

## 1. Conclusion

- **The exact question is still open in the medical papers we read.** None compares the answers that a confidence threshold keeps with those it rejects, by whether they depend on the image.
- **Every ingredient is already published for medical images:** the same question on films with opposite labels, scoring that needs both films right, confidence without the image, and error at fixed coverage. Combining them is not a new method.
- **The gap is narrow and could close at any time.** The authors of arXiv:2606.17710 already have public code, opposite-label swaps and confidence scores for chest X-rays. They have not combined them.
- **What could be defended if the study is run:** a careful answer to one evaluation question, using labels from radiologists who read the films, and pairs alike in sex, age, image format and other findings.
- **Recommendation: HOLD** ([FEASIBILITY_DECISION.md](FEASIBILITY_DECISION.md)). Repeat this search before any experiment. Stop if the comparison has been published by then.

## 2. The seven papers named in the brief

"Partly" is explained in the cell. "Second real image" means the same question asked about another real image.

| Paper | Image-free control | Second real image | Right on both images | Calibration | Abstention | External validation | Clinical annotation | Code |
|---|---|---|---|---|---|---|---|---|
| **DeCoCT**, MICCAI 2025, [10.1007/978-3-032-04978-0_19](https://doi.org/10.1007/978-3-032-04978-0_19) | No | No. It masks clinical words in the question | No | No | No | Partly: a separate model per dataset | Partly: experts checked question terms, not images | Link returns 404 |
| **Do Medical VLMs Actually See?** [2607.03647](https://arxiv.org/abs/2607.03647) | Yes: blank, shuffled, none | Yes: a look-alike with a different dataset answer, but no accuracy on it is reported | Partly: rewarded in training, not reported | No | No | Partly: public benchmarks that mostly also supplied training pairs | No | Release announced, no link printed |
| **Beyond Accuracy**, [2603.03437](https://arxiv.org/abs/2603.03437) | Yes: blank | Yes: random image; its own answer is ignored | No | No | No | Partly: four public benchmarks | Partly: authors hand-checked 50 errors per model | None |
| **Calibrated Triage**, now titled *Adapt or Calibrate?*, [2606.15910](https://arxiv.org/abs/2606.15910) v3 | Yes: black image | Partly: random natural photographs without labels | No | Yes | Yes: thresholds with a statistical guarantee | Partly: always recalibrated on the test benchmark | No | No address given |
| **Just How Sure Are You?** [2606.27023](https://arxiv.org/abs/2606.27023) | Partly: black image in training only | No | No | Yes | Partly: two worked examples | Yes: trained on one benchmark, tested on two others | No | Public, Apache-2.0 |
| **CARE-MVLM** (mammography), [10.64898/2026.09.23.26363835](https://doi.org/10.64898/2026.09.23.26363835) | **Abstract only** | Abstract only | Abstract only | Not mentioned in the abstract | Yes: its main aim | Three public datasets; not clear whether any was held out | Abstract only | Not checked |
| **PSF-Med**, [2602.21428](https://arxiv.org/abs/2602.21428) v2 | Yes: blank; reports unchanged answers, not accuracy | Yes: random other patient; records only whether the answer changes | No | No | No | Yes: USA, Spain, Vietnam | Partly: dataset labels, no reader study | Data need a login; code link returns 404 |

**What each one measures, and its main limits for our purpose**

| Paper | Data and models | Main measures | Limits that matter here |
|---|---|---|---|
| DeCoCT | VQA-RAD, SLAKE and re-split versions; one trained model | Accuracy | Its VQA-RAD re-split merges official training and test sets |
| Do Medical VLMs Actually See? | 400 questions, four benchmarks; Qwen2.5-VL-7B and three relatives | Accuracy under each image condition; drop on look-alike images | 100 questions per benchmark; no confidence score |
| Beyond Accuracy | 400 questions, four benchmarks; three Qwen2.5-VL-7B versions | Share of answers helped, harmed or changed by swapping the image | The swapped image may even be another body part; no limitations section |
| Calibrated Triage | SLAKE, GMAI-MMBench, PATH-VQA; five general models, nine confidence methods | Calibration error, certified coverage at 5, 10 and 20% error | Conclusions changed between versions 1 and 3; no medical models; correctness judged by a language model |
| Just How Sure Are You? | OmniMedVQA, PMC-VQA, MedXpertQA; two models | Calibration error, Brier score, AUROC | Multiple choice only; confidence ranks at chance on MedXpertQA |
| CARE-MVLM | 7,358 triplets from CBIS-DDSM, MIAS and VinDr-Mammo; Qwen2.5-VL-7B | Joint answer, evidence and abstention reliability | medRxiv refused automated access to the full text (HTTP 403) |
| PSF-Med | 26,850 questions, 92,856 rewordings on MIMIC-CXR, PadChest and VinDr-CXR | Answers that change with wording, a blank image or another patient's image | Changed answers are not checked against the new image's label |

## 3. Closer papers that the search turned up

| Paper | Image-free control | Second real image | Right on both images | Calibration | Abstention | External validation | Clinical annotation | Code |
|---|---|---|---|---|---|---|---|---|
| **VLMs for chest radiography do not always need the image**, [2606.17710](https://arxiv.org/abs/2606.17710) v3 | Yes: none, noise, cat photo | **Yes: chest X-rays with the opposite and the same label** | **Yes, in effect:** share of right answers that change with an opposite-label film, 48–60% | Yes | **No** | Yes: CheXpert | Partly: labels from reports; radiologist boxes; three readers | Public, MIT |
| **MediConfusion**, ICLR 2025, [2409.15477](https://arxiv.org/abs/2409.15477) | None found | **Yes: look-alike pairs with different answers** | **Yes: "set accuracy"**, plus the share of pairs given one answer twice | None found | None found | No | Yes: a radiologist filtered and corrected the questions | Public |
| **Paired image swaps** (Madarapu et al.), [medRxiv, Dec 2026](https://www.medrxiv.org/content/10.64898/2026.12.04.26369694v1). *Search excerpts only* | Yes: grey image | **Yes** | **Yes:** 1,536 pairs, 5.4–8.7% right on both | Not seen | Not seen | Not seen | Not seen | Not seen |
| **DualRead**, [2609.06419](https://arxiv.org/abs/2609.06419) | No | **Yes: different known answer** | Partly: can be derived (about 34%) | Yes | Partly: AURC, no policy | Yes: six other benchmarks | No | No address given |
| **BICR**, [2605.10893](https://arxiv.org/abs/2605.10893) v3 | Yes: black image, in training | Partly: random natural image without label | No | Yes | None found | Yes: trained on one source, tested on seven (one the same) | No | Link printed, not checked |
| **Counterfactual answer sensitivity (CAS)**, [2611.29592](https://arxiv.org/abs/2611.29592) | Yes: none, black | Partly: random image, label ignored | No | Partly | **Yes: error against coverage** | Partly: three benchmarks | No | Public, MIT |
| **Aggregate accuracy hides failure**, [2611.14975](https://arxiv.org/abs/2611.14975) | Yes: blank | **Yes: opposite label, same AP/PA view** | No: reports how often answers flip | Partly: pneumothorax only | No | Yes: SIIM-ACR | Partly: radiologist masks in the replication only | Not released |
| **VinDr-Ground-VQA**, ML4H 2026, [repository](https://github.com/Yifan-wang-maybe/VinDr-Ground-VQA) | Yes: text only | Partly: "no" films are entirely normal and not linked to "yes" films | No | No | No | Partly | Yes: VinDr-CXR radiologists | Public, MIT; its label archive is restricted data and was not downloaded |
| **Whitehead et al.**, ECCV 2022, [2204.13631](https://arxiv.org/abs/2204.13631). *Natural images* | Yes: question groups "answerable without the image" | No | No | Yes | **Yes** | Partly | No | Not checked |

## 4. How close each one comes

| Paper | Already shows | Does not report |
|---|---|---|
| 2606.17710 | Right answers that change when the radiologist's box is masked are **less** confident than those that do not (Qwen3-VL-32B: 82.3 against 93.5) | The same comparison for opposite-label films; anything about a threshold |
| Whitehead et al. | How many questions two confidence methods answer in each group, including "answerable without the image" | Anything medical; image swaps |
| BICR | Counts of answers that are wrong, above 0.8 probability and unchanged by a random image (4–14% of all answers) | How often kept answers depend on the image. It says it chose not to report the confidence gap between the two groups |
| Calibrated Triage v3 | Mean confidence is not clearly lower on answers that ignore the image | A split of its accepted answers by image dependence |
| CAS | Error against coverage, and confidence of 0.79 with no image against 0.87 with it | The share of image-dependent answers at a given coverage |
| DualRead | Stated confidence cannot tell a right answer from a wrong one on the partner image (0.516; 0.5 is chance) | Results for its chest X-ray set; what a threshold keeps |

## 5. The published evidence disagrees

So the outcome of the study cannot be assumed. Part of the disagreement may be built into how the question was asked.

- **2606.17710 reversed itself.** Versions 1 and 2 (June 2026) said image-dependent answers were *more* confident. Version 3 (October) says *less*, without mentioning the change. Version 1 appears to have averaged the probability of "yes" even for "no" answers (our inference).
- **VinDr-Ground-VQA points the other way.** The marked region matters more when the model's "yes" is stronger.
- **BICR found answers that ignore the image to be *more* accurate** than the rest on its mixed benchmark (Qwen3-VL-8B: 73.5% against 65.9%). A well-calibrated score should then keep them. On matched pairs such answers are right exactly half the time, so the two explanations separate.
- **Two of these results need not disagree (our inference, not in either paper).** 2606.17710 v3 counts answers that *change* when the marked region is hidden. VinDr-Ground-VQA measures *how far* the log-odds fall. We simulated a plain reader that uses the finding on every film, with some noise. It shows both patterns: 77% confidence for answers that change against 93% for those that do not, and a larger fall when its "yes" is stronger (correlation 0.42). The reason is simple: an answer close to the boundary is easier to tip. The image-only classifier in 2606.17710 never sees the question text, and it shows the same gap (68.7 against 91.2).
- **What follows:** lower confidence in answers that change under a mask does not by itself show that confidence prefers shortcuts. Pairs of different films avoid this link, but they can only judge findings, not single films (PROTOCOL_V3_DRAFT.md §3).

## 6. What this means for our claims

- **Not new:** opposite-label swaps, matched pairs, right-on-both scoring, the share of right answers that follow the label, blank-image controls, selective risk, Platt scaling.
- **Our "follow share" is the published "OFR"** of 2606.17710, computed on both films of a pair. Our "net follow share", the basis of the recommended endpoint, is its "SSP". Cite both as such.
- **Different from the closest papers:** labels come from three radiologists reading each film, not from reports; pairs are matched on more than the view; and kept answers are compared with all answers, at fixed coverage and at a threshold frozen beforehand.
- **Weak point:** two small general-purpose models. The closest papers test five to eight. A reviewer will ask for medical models.

## 7. How this review was done, and its limits

- **Read in full:** 13 papers or project pages. A script confirmed that all 384 supporting quotes occur in the sources.
- **Read in the relevant parts:** BICR, MediConfusion, 2611.14975, 2204.13631 and six others ([HalluPrism](https://arxiv.org/abs/2608.29193), [2612.18988](https://arxiv.org/abs/2612.18988), [2612.30638](https://arxiv.org/abs/2612.30638), [ModaLens](https://arxiv.org/abs/2609.15635), [2609.31450](https://arxiv.org/abs/2609.31450), [2611.11833](https://arxiv.org/abs/2611.11833)). "None found" means a text search found nothing.
- **Not read:** the full texts of CARE-MVLM and Madarapu et al. Someone with journal access should read both, because the second reports right-on-both scores.
- **Also read, less close:** [CLEAR](https://medreason-clear.github.io/) and [MedVIGIL](https://arxiv.org/abs/2605.07919).
- **Not a systematic review.** Sources were web search and arXiv. Most of the closest papers appeared or changed after August 2026, so others are likely to follow.
