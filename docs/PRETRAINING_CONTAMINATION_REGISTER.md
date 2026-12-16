# Pretraining and split contamination register

Version 2026-12-16. Maintained with `configs/models/*.yaml` (the `training_data` fields) and `docs/handoff/DATASET_VALIDATION_REPORT.md`.

**Why this exists.** A model that saw an evaluation image or question during training can look better than it is. This applies to the model being checked, to any verifier, and to any method fitted on one split and tested on another that shares images. This register lists what is known and what is not. "Not disclosed" means unknown, not clean.

**Where the information comes from.** Model training data was recorded from model cards and technical reports during the model survey of 2026-12-13/14. Re-check each entry against the primary source before it is cited in a manuscript.

## 1. Models: overlap of training data with this project's datasets

Project datasets: VQA-RAD, SLAKE, PMC-VQA (public); MIMIC-CXR(-JPG), Chest ImaGenome, ReXVal, VinDr-CXR, MedVH (credentialed).

| Model | Role here | Training data disclosed | Reported overlap with project datasets | Consequence |
|---|---|---|---|---|
| Qwen/Qwen3-VL-2B-Instruct | Pilot model (run) | No | Unknown. VQA-RAD (public since 2018) and SLAKE could be in web-scale pretraining | Pilot error rates may be optimistic. All pilot methods score the same model outputs, so contamination shifts them together, but it can change the base error rate and the signal the methods use |
| google/medgemma-1.5-4b-it | Candidate (blocked: gated) | Yes | MIMIC-CXR, Chest ImaGenome, SLAKE, VQA-RAD (RL, 1,391 examples), PMC-OA | Any VQA-RAD or SLAKE result is contamination-affected. Its technical report used Google's own VQA-RAD re-split for this reason |
| google/medgemma-4b-it | Candidate (blocked: gated) | Yes | MIMIC-CXR, Chest ImaGenome, SLAKE, VQA-RAD, PMC-OA | As above |
| StanfordAIMI/CheXOne | Candidate (needs decision) | Yes | MIMIC-CXR, VQA-RAD, SLAKE, PMC-VQA (plus CheXpert Plus, ReXVQA, ROCO) | Contaminated on all three public datasets; unusable for them as an unbiased evaluation |
| StanfordAIMI/CheXagent-2-3b | Not selected | Yes (card) | VQA-RAD, SLAKE, PMC-VQA, ReXVal, VinDr-CXR, MIMIC-CXR, and more | Contaminated on almost every project dataset |
| radvlm | Blocked (PhysioNet weights) | Yes | MIMIC-CXR, VinDr-CXR, Chest ImaGenome (plus CheXpert, MS-CXR, PadChest-GR) | Contaminated on the credentialed chest datasets |
| Qwen/Qwen3-VL-4B-Instruct, Qwen2.5-VL-3B, LLaVA-Med v1.5, MedGemma-2-E4B | Candidates or not selected | Not recorded | Unknown | Treat as unknown until checked |

## 2. Verifier candidates (baseline B3)

| Verifier | Reported training data | Overlap |
|---|---|---|
| torchxrayvision | NIH ChestX-ray14, CheXpert, MIMIC-CXR, PadChest, RSNA, others | MIMIC-CXR |
| BioViL-T | PubMed, MIMIC-III notes, MIMIC-CXR | MIMIC-CXR |
| CheXzero | MIMIC-CXR images and report impressions | MIMIC-CXR |
| CheXficient | MIMIC-CXR, CheXpert, ReXGradient-160K, NIH-14, VinDr-CXR | MIMIC-CXR, VinDr-CXR |
| MedSigLIP-448 | Not recorded; shares MedGemma's image encoder | Not independent of MedGemma |

**Consequence.** A verifier trained on MIMIC-CXR must not be evaluated on MIMIC-CXR images unless its training split is known and excluded.

## 3. Split contamination inside the public datasets (measured)

From `docs/handoff/DATASET_VALIDATION_REPORT.md` (exact image hash overlap between official splits):

| Dataset | Finding | Consequence |
|---|---|---|
| VQA-RAD | 202 of 314 distinct images occur in both the official train and test splits (by SHA-256 and by case group). In the chest-only subset, 72 of 104 do | Anything fitted on the train split (calibrators, fusion weights, thresholds) has seen most test images. A future test-split evaluation must be image-disjoint from all fitting data, or report the overlap as a limitation |
| SLAKE | 298 of 642 distinct images occur in more than one official split | SLAKE is used here only as a pipeline test, but the same caution applies if that ever changes |
| PMC-VQA | No image overlap between splits by file name (images not downloaded, so no hash check) | Hash-level check pending the image download |
| SLAKE vs VQA-RAD | 0 identical images; 1 near-duplicate pair (pHash distance at most 4 bits) | Negligible |

**How the pilot handled this.** It used only VQA-RAD's official train split. Its calibration and evaluation halves are split by case group, so no image appears in both halves (`docs/PILOT_PROTOCOL.md` §3.4). The official test split was not used.

## 4. Open items

- Record training data for Qwen3-VL-4B, LLaVA-Med v1.5 and MedGemma-2 before selecting any of them.
- Check whether Qwen3-VL's technical report lists medical VQA data.
- After any PMC-VQA image download, run the hash-level split and cross-dataset checks.
