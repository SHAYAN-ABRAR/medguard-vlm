# BiomedCLIP integration (Sprint 3, task 5)

BiomedCLIP is used here as an **independent image-text compatibility signal**, not as a diagnostic classifier. Its similarity margins are not calibrated probabilities of disease. Every result is exploratory development data.

## 1. What was verified

| Item | Finding | Source |
|---|---|---|
| Official identifier | `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` | Hugging Face API |
| Revision | `9f341de24bfb00180f1b847274256e9b65a3a32e` (last modified 2025-01-14); the runner refuses any other cached revision | HF API; `src/visual_verification/encoders.py` |
| Text-tower files | open_clip also fetches `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract` (config and vocabulary only) at `d673b8835373c6fa116d6d8006b33d48734e305d`, MIT | HF cache `refs/main`; HF API |
| Licence | MIT | HF licence tag; `LICENSE.md` |
| Intended use | "solely for (I) future research on visual-language processing and (II) reproducibility"; **any deployed use is out of scope**; English only | Model card |
| Training data | PMC-15M: 15 million figure–caption pairs from PubMed Central articles | Model card |
| Reference | Zhang et al., "A Multimodal Biomedical Foundation Model Trained from Fifteen Million Image–Text Pairs", *NEJM AI* (doi 10.1056/AIoa2400640) | Model card citation |
| Architecture | ViT-B/16 image encoder at 224 px (196 patches); BiomedBERT text encoder, 256-token context; 512-d joint space; 195.9 M parameters | `open_clip_config.json`; loaded model |
| Preprocessing | Resize the short side to 224 (bicubic), **center-crop 224×224**, OpenAI-CLIP mean/std normalisation | `open_clip` transform for this checkpoint |
| Weights file | A 784 MB PyTorch pickle (`open_clip_pytorch_model.bin`). open_clip 4.3.0 loads it with `torch.load(weights_only=True)`, PyTorch's restricted unpickler | `open_clip/factory.py` |
| Package | `open_clip_torch` 4.3.0 (adds `timm`, `ftfy`, `tiktoken`, `wcwidth`; torch untouched) | `requirements-lock.txt` |
| Hardware | Runs in fp32 on the RTX 5060 (CUDA 13.0 build). About 0.75 GB of weights on the GPU and 0.9 GB peak per call. Load takes about 9 s from the local cache | Smoke run |

## 2. Contamination

| Dataset | Risk | Basis |
|---|---|---|
| PMC-VQA | **Not independent.** Same PubMed Central figure pool as PMC-15M | Both built from PMC Open Access figures |
| VQA-RAD | Unknown. Its images come from MedPix; whether the same images appear in PMC figures was not checked at panel level | Sprint 2: 0 identical and 2 near-duplicate candidates between VQA-RAD and PMC-VQA whole figures |
| SLAKE | Unknown. Its images come from the Medical Segmentation Decathlon, NIH ChestX-ray8 and CHAOS | Sprint 2: 0 identical and 0 near-duplicate candidates between SLAKE and PMC-VQA whole figures |

"Unknown" means not checked, not clean.

## 3. Implementation

- **Code.** `src/visual_verification/encoders.py`:
  - `BiomedCLIP` loads the model offline and checks the pinned revision.
  - `prompt_pairs` builds the texts.
  - `encoder_check` returns an `Evidence` record: score, positive and negative similarities, margins, latency and peak GPU memory.
  - Text embeddings are cached, so each image costs one image encoding.
- **Prompts.** `configs/sprint3/biomedclip_prompts.yaml`, fixed before any score was computed:
  - **Context** comes from metadata, e.g. "X-ray of the chest" or "CT scan of the abdomen". VQA-RAD states no modality, so its context is "radiology image of the chest/head/abdomen".
  - **Finding** is the term the polarity rule matched. A small table turns adjectives into nouns ("enlarged" → "enlargement"). Normality questions ("Is the lung healthy?") and generic terms use "abnormality".
  - **Three families:**
    - *negation:* "{context} showing {finding}" vs "{context} showing no {finding}";
    - *normal reference:* "{context} showing {finding}" vs "a normal {context}";
    - *bare*, as in CheXzero: "{finding}" vs "no {finding}".
  - **Primary score:** the mean margin over the three families. A prompt ensemble avoids choosing a family on results.
  - **Synonyms** (e.g. cardiomegaly → "enlarged heart", "enlarged cardiac silhouette") are used only for sensitivity analysis.
  - **Terminology** was chosen by the implementer from common radiology usage. It is **not clinically reviewed**; no clinically reviewed vocabulary was available.
- **Tests.** `tests/test_encoders.py` covers prompt construction on the real config, and positive–negative margin pairing with a fake encoder.

## 4. Known limitations of the design

- CLIP-style models handle negation poorly, which is why the normal-reference and bare families sit alongside the negation family.
- Center-cropping removes the edges of non-square images.
- VQA-RAD prompts lack the modality.
- Finding terms lose their organ ("Is the heart enlarged?" → "enlargement").
- Normality questions get only a generic "abnormality" prompt.

## 5. Results (exploratory development data)

**Can the margin tell reference-abnormal from reference-normal questions at all?** AUROC over all usable questions:

| Prompt scoring | VQA-RAD dev (262) | SLAKE dev_a (284) | Pooled exploration (546) | SLAKE dev_b (266) |
|---|---|---|---|---|
| **Ensemble, primary** | 0.617 [0.519, 0.717] | 0.667 [0.590, 0.741] | 0.613 [0.548, 0.682] | 0.645 [0.567, 0.729] |
| Negation family | 0.647 [0.553, 0.738] | 0.642 [0.565, 0.711] | 0.620 [0.558, 0.685] | 0.613 [0.530, 0.694] |
| Normal-reference family | 0.690 [0.594, 0.771] | 0.652 [0.576, 0.726] | 0.628 [0.568, 0.694] | 0.667 [0.581, 0.753] |
| Bare family | **0.425** [0.339, 0.521] | 0.626 [0.529, 0.714] | 0.542 [0.477, 0.601] | 0.613 [0.504, 0.725] |

**By modality** (ensemble, all questions):

| Modality | SLAKE dev_a | SLAKE dev_b |
|---|---|---|
| X-ray | 0.554 (n = 173) | 0.468 (n = 167) |
| CT | 0.729 (47) | 0.898 (46) |
| MRI | 0.907 (64) | 0.835 (53) |

VQA-RAD, where the modality is not stated, gives 0.616 (262). The weakness on X-rays and the better results on CT and MRI appear in **both** SLAKE partitions, but the CT and MRI strata are small. X-rays are the largest group and the most relevant modality here.

**Raw similarities.** Pooled mean cosine similarities are 0.27–0.36. Positive and negative texts differ by only −0.012 to +0.005 on average, and a typical margin is about ±0.02. Raw similarity is not a probability of disease, and nothing here should be read as one.

**Prompt sensitivity.**
- The negation and normal-reference families rank questions alike (Spearman 0.81–0.86). The bare family ranks differently (0.26–0.49).
- The bare family's results swing with the dataset: below chance on VQA-RAD (0.425), and 0.61–0.63 on SLAKE.
- The ensemble protects against choosing a family on these results. It is not the best family anywhere.

**Synonym sensitivity.**
- Swapping in a synonym moves the margin by about half its typical size: the mean within-question SD is 0.012, against a mean absolute margin of 0.024.
- On the generic "abnormality" questions the synonyms beat the base term:

  | Term | Pooled exploration (280 questions) | SLAKE dev_b (212) |
  |---|---|---|
  | "abnormality" (base term) | 0.586 | 0.636 |
  | "abnormal finding" | 0.613 | 0.693 |
  | "disease" | 0.637 | 0.724 |
  | "pathology" | 0.682 | 0.727 |

- On tiny strata of 10–17 questions, synonyms swing widely. For example, "pleural effusion" gives 0.23, "fluid in the pleural space" 0.54 and "effusion" 0.39.
- Prompt wording is therefore a large, uncontrolled source of variation. Choosing synonyms on these results would be tuning on development data, so none were chosen.

**Agreement with the primary VLM** (all questions):

| | Exploration | Replication |
|---|---|---|
| Spearman between the margin and 2B log-odds | 0.19 | 0.35 |
| Same sign | 52% | 67% |

A positive margin is not calibrated, so sign agreement is only indicative.

**As evidence for the 2B's claims**, BiomedCLIP adds nothing beyond the 2B's own confidence. See INDEPENDENT_EVIDENCE_RESULTS.md (E2 and E3) and EVIDENCE_COMPLEMENTARITY_ANALYSIS.md. Two things look better on small subsets: the high-confidence claims (CONFIDENT_UNSUPPORTED_CLAIMS.md) and CT/MRI. Both are hypotheses, not findings.
