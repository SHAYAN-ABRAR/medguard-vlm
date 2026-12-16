# PMC-VQA feasibility (Sprint 2, task 2)

**Status.** Downloaded for feasibility work under the researcher's provisional approval. **Not designated as an evaluation dataset**; that needs the researcher's approval of its suitability (see the last section). Aggregate numbers only. Images stay local and git-ignored.

## 1. Source, version and reuse conditions (checked before downloading)

| Item | Finding | Source |
|---|---|---|
| Official source | Hugging Face `RadGenome/PMC-VQA` (the paper's `xmcmic/PMC-VQA` redirects there); code at GitHub `xiaoman-zhang/PMC-VQA`; paper arXiv:2305.10415 (v6) | HF API, GitHub, arXiv |
| Revision used | `b56ae594f794867893143b337b4118a835794647`, last modified 2024-07-02; equals the pinned revision | HF API |
| Dataset licence | "Our final dataset, PMC-VQA, is under CC BY-SA licenses" (version not stated). The HF card has **no licence metadata field**, and a February 2024 request for a licence file is unanswered | HF dataset card |
| Underlying images | From articles in the PMC Open Access "Commercial Use Allowed" subset, which the authors say are "all under CC0 or CC BY licenses". This rests on the authors' statement; a 496 MB per-article licence list is published (not downloaded) | HF card, paper §7 |
| Code licence | MIT (GitHub) | GitHub LICENSE |
| Conclusion | Appropriate for **local research use without redistributing images**, which is what this project does | n/a |

## 2. Storage (measured before downloading)

The archive table of contents was read with HTTP range requests, about 34 MB in total (`scripts/inspect_remote_zip.py`).

| Archive | Files | Compressed | Extracted |
|---|---|---|---|
| `images.zip` (version 1, whole figures) | 149,075 JPEG | 18.95 GB | 20.29 GB |
| `images_2.zip` (version 2, "non-compound") | 164,360 JPEG | 2.21 GB | 2.24 GB |
| Tables (5 CSV files) | n/a | 0.12 GB | n/a |
| **Total kept on disk** (archives plus extracted) | n/a | n/a | **about 43.7 GB** |

**Disk.** G: had 104 GB free beforehand. D: (22 GB free) could not hold the data, so `data/raw/public/pmc_vqa` is a directory junction to `G:\MedGuardData\raw\public\pmc_vqa`; every tool sees the usual path.

**Chest-only download.** Possible in principle: the server honours range requests, so single images could be fetched. It is not useful in practice, because no metadata says which images are chest radiographs (§4). The full download was approved and made instead.

**Download record.** First attempt on 2026-12-16 timed out at 96% of `images.zip`; it was resumed. All 7 files verified (`_download_manifest.json`, per-file SHA-256).

## 3. Structure, groups and leakage (`docs/sprint2/pmc_vqa_inventory.json`)

| Split | Questions | Images | PMC articles | Yes/no questions |
|---|---|---|---|---|
| v1 train | 176,948 | 115,821 | 85,778 | 1,103 (0.6%) |
| v1 test | 50,000 | 33,254 | 24,667 | 290 |
| v1 test_clean (hand-checked) | 2,000 | 1,440 | 1,145 | 15 |
| v2 train | 152,603 | 135,339 | 62,503 | 155 |
| v2 test | 33,430 | 29,021 | 11,112 | 44 |

**Format.** Every question is **4-option multiple choice**. Answer letters are uneven (v1 test_clean: A 437, B 638, C 610, D 315).

**Groups.**
- Image level: `Figure_path`.
- Publication level: the PMC article ID, the file-name prefix before the first underscore.
- Many articles contribute several images, so grouping must be **by article**.

**Leakage between official splits.** 0 shared images and **0 shared articles**, both within v1 and v2 and between the v1 clean test set and v2 train.

**Version-2 issue.** A third party has reported that version-2 questions often refer to a different panel than the image they are attached to. There is no reply from the authors.

## 4. Modality and chest radiographs

PMC-VQA has **no modality, body-region or view metadata**. The keyword inventory below is a heuristic over the question and choices (and captions in v2); it is **not reliable metadata**.

| v1 test_clean | Count | Share |
|---|---|---|
| No modality keyword | 1,088 | 54% |
| CT | 342 | 17% |
| MRI | 169 | 8% |
| Microscopy or pathology | 137 | 7% |
| Other X-ray | 107 | 5% |
| Ultrasound, endoscopy or photo, PET or nuclear, angiography | 132 | 7% |
| **Chest X-ray** | **25** | **1.3%** |

v1 train: 1,992 chest-X-ray-keyword questions of 176,948 (1.1%). Reliable chest identification would need an image classifier or caption mining, validated by hand. Neither was done.

## 5. Reference-answer provenance

Per paper §4.1 (arXiv v6):
1. **Generation.** ChatGPT wrote 5 multiple-choice question–answer pairs per figure caption, "answerable with the information provided in the caption". That gave 1,497,808 pairs after format checks.
2. **Text-only filter.** Questions that a text-only LLaMA-7B answered correctly 3 times out of 5 were dropped, leaving 848,433.
3. **Image-relevance filter.** A classifier trained on 2,192 hand-labelled pairs (81.77% accuracy) kept 226,946 questions on 149,075 images.
4. **Hand checking.** Only `test_clean` (2,000 items) was checked by hand. Who checked it is **not stated**. The authors estimate that "over 80%" of test items would survive checking.

**Consequence.** Reference answers are an LLM's reading of figure captions, filtered by other models. They are not clinician labels of the image, which is much weaker than VQA-RAD for "independently labelled claims".

## 6. Duplicates and overlap with VQA-RAD and SLAKE

Validator run on 2026-12-16 over the **version-1** images: 70 minutes, no check failed. Full output: `docs/sprint2/DATASET_VALIDATION_PMC_VQA.md`.

| Version 1: 228,948 questions, 149,075 images | Result |
|---|---|
| Missing or unreadable images | 0 (every image fully decoded) |
| Byte-identical files (SHA-256) | 11 pairs under different file names. At least one pair spans two different articles. None crosses train and test |
| Near duplicates (pHash, at most 4 of 64 bits) | 606 candidate pairs, **151 of them across train and test**. Not visually reviewed |
| Same file name or same bytes in two splits | 0 (test_clean counts as test) |
| Malformed answer labels | 24 (14 train, 10 test, 0 test_clean); kept and flagged, not repaired |

| Cross-dataset | Byte-identical images | pHash candidates (at most 4 bits) |
|---|---|---|
| PMC-VQA v1 and VQA-RAD (314 images) | 0 | 2 |
| PMC-VQA v1 and SLAKE (642 images) | 0 | 0 |
| SLAKE and VQA-RAD | 0 | 1 |

**How to read these.**
- **Article-disjoint splits do not rule out image-level leakage.** The 151 cross-split candidates may be the same figure published in two articles. They may also be false matches, because plots and charts on white backgrounds hash alike. They need visual review before PMC-VQA splits carry any held-out claim.
- **The cross-dataset counts are a lower bound.** They compare whole version-1 figures, which are often compound, with single images. A VQA-RAD or SLAKE image that appears as one panel of a PMC figure would not be caught.
- **The 3 cross-dataset candidates are counted, not named.** The cross-dataset check reports counts only and keeps no hash cache. Reviewing them needs a small validator change and another 70-minute pass.
- **Not checked: version 2** (`images_2.zip`, 164,360 single-panel images). The adapter reads version 1 only, so version 2 had no integrity, duplicate or overlap check. Its single panels would be the better test for panel-level overlap with VQA-RAD and SLAKE.

## 7. Pretraining contamination

PMC-VQA itself, or the same PubMed Central figure pool, is in the training data of:
- MedVInT, PMC-CLIP and Lingshu (PMC-VQA itself);
- CheXagent (its CheXinstruct data includes PMC-VQA);
- LLaVA-Med and BiomedCLIP (PMC-15M);
- MedGemma (41,853 PMC pairs).

Qwen3-VL's training data is undisclosed. See DATA_CONTAMINATION_REGISTER.md.

## 8. Suitability (for the researcher's decision)

| Criterion | Assessment |
|---|---|
| Fit with the current error type (model asserts an abnormality on a closed question) | **Poor.** About 0.6% of questions are yes/no, and fewer still are abnormality questions |
| Independent reference labels | **Weak.** LLM-generated from captions; only 2,000 hand-checked, by unstated reviewers |
| Chest radiographs | **About 1%**, with no reliable way to select them |
| Group structure and leakage | **Good, with one open item.** Article-level grouping is possible, and the official splits are article-disjoint. 151 near-duplicate candidates across train and test are unreviewed (§6) |
| Size | **Large**; enough claims for the sample sizes in PROTOCOL_V2_TECHNICAL_NOTES.md, if a suitable claim type is defined |
| Contamination | **High** for PMC-trained models and encoders, so not usable with BiomedCLIP as an independent verifier |

**Recommendation.**
- **Not as the evaluation dataset** for the abnormality-claim study.
- Possible **development** use, if the claim type is redefined as "the model chose option X" with multiple-choice answers as claims, and with the label-provenance caveat stated.
- The researcher decides.
