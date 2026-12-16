# Model feasibility v2 (Sprint 2, task 4)

**Sources.**
- **Licence, gating, revision, file sizes:** the Hugging Face Hub API, read on 2026-12-16 (metadata only; nothing downloaded).
- **Training data:** model cards and papers, as cited in `literature/RELATED_WORK.md` and the PMC-VQA provenance check. "Not checked" means not verified this sprint.

**VRAM figures are estimates.** Weights need about 2 bytes per parameter in bf16, 1 in int8 and ~0.55 in NF4, plus 1–1.5 GB for activations at these image sizes. They are not measurements.

**Hardware:** RTX 5060 Laptop, 8 GB, sm_120. bitsandbytes 0.51 int8 and NF4 matmuls were verified on this GPU by `check_environment.py --gpu-test`.

## Vision-language models

| Model (revision) | Licence / access | Weights | Fits 8 GB? (estimate) | Known training data, contamination | Notes |
|---|---|---|---|---|---|
| **Qwen/Qwen3-VL-2B-Instruct** (`89644892…`), baseline | Apache-2.0, ungated | ~4.3 GB | bf16: yes, **measured** 4.2–4.3 GB (5.7 GB with 15 sampled answers) | Not disclosed; VQA-RAD and SLAKE contamination cannot be ruled out | Kept as the lightweight baseline |
| Qwen/Qwen3-VL-4B-Instruct (`ebb281ec70b05090aa6165b016eac8ec08e71b17`) | Apache-2.0, ungated | 8.88 GB | bf16: no; int8: likely (~5.5–6 GB); NF4: yes (~3.5–4 GB) | Not checked (assumed undisclosed, as for 2B) | Same family and processor: no code changes. **Download exceeds the 5 GB threshold, so it needs approval** |
| Qwen/Qwen3-VL-8B-Instruct (`0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`) | Apache-2.0, ungated | 17.53 GB | NF4 only, borderline (~6–6.5 GB) | Not checked | Large download; tight memory |
| OpenGVLab/InternVL3_5-4B (`481f6e32467eab4e922ccd7fd6cf420441a62331`) | Apache-2.0, ungated | 9.47 GB | int8 or NF4 | Not checked | Loading path and `trust_remote_code` needs not checked |
| lingshu-medical-mllm/Lingshu-7B (`b98aecd41dfd9d7545a6b8e2f4743ae8471bd7a9`) | MIT, ungated | 16.58 GB | NF4 only, borderline | Trained on PMC-OA captions and **PMC-VQA**; evaluates on the PMC-VQA v2 test set. VQA-RAD and SLAKE not checked | Contaminated for PMC-VQA by design |
| google/medgemma-4b-it (`290cda5e…`) and medgemma-1.5-4b-it (`91850547…`) | HAI-DEF terms, gated (BLOCKED_PENDING_AUTHORIZATION) | 8.60 GB each | int8 or NF4 | **VQA-RAD, SLAKE**, MIMIC-CXR, Chest ImaGenome; 41,853 PMC image–caption pairs | **Must not be used for independent evaluation on VQA-RAD or SLAKE** without handling the overlap |

## Independent encoders and classifiers

| Model (revision) | Licence / access | Size | Training data, contamination | Fit for this project |
|---|---|---|---|---|
| microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224 (`9f341de24bfb00180f1b847274256e9b65a3a32e`) | MIT, ungated | 0.78 GB | PMC-15M figure–caption pairs, the **same PubMed Central source as PMC-VQA** (likely image overlap). VQA-RAD/MedPix overlap unknown | Best general-purpose candidate. Needs the `open_clip_torch` package (not installed). Image–text similarity is not a calibrated probability, and CLIP models handle negation poorly |
| google/medsiglip-448 (`9cea28a1…`) | HAI-DEF terms, gated | 3.51 GB | Not recorded | Shares MedGemma's image encoder, so not independent of MedGemma |
| torchxrayvision 1.5.7 (PyPI) | Code Apache-2.0 per the project; PyPI licence field empty | Small | NIH ChestX-ray14, CheXpert, MIMIC-CXR, PadChest, RSNA and others | **Chest X-ray only** (18 pathology labels). Covers ~1% of PMC-VQA and the chest subset of VQA-RAD |

## Recommendation (needs approval where marked)

1. **Stronger VLM: Qwen3-VL-4B-Instruct, int8 first, NF4 as fallback.**
   - The same family means the pipeline runs unchanged, and the comparison with 2B isolates scale.
   - Quantization changes log-probabilities, so calibrate per configuration.
   - **Needs your approval for the 8.9 GB download.**
   - A medical-specific model is not assumed to be better.
2. **Independent encoder: BiomedCLIP.** It needs `open_clip_torch` and 0.78 GB, both under the approval thresholds. Integrating it is the next engineering step.
   - Its PMC training data rules it out as an independent verifier *on PMC-VQA*.
   - For VQA-RAD the overlap is unknown and must be recorded as such.
3. **Chest-only classifier:** torchxrayvision, if the evaluation moves to chest radiographs.

**Not done this sprint:**
- No new model was downloaded or loaded; the only measured VRAM is Qwen3-VL-2B's.
- InternVL3.5 and Qwen3-VL-4B/8B training-data disclosures were not checked.
