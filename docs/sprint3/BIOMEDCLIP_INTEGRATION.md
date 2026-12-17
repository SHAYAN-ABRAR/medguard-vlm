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
