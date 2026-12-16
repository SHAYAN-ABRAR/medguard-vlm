# Model compatibility report

Generated 2026-12-16T04:08:30+00:00 by `scripts/check_models.py` --smoke. GPU: NVIDIA GeForce RTX 5060 Laptop GPU (8.55 GB, compute capability 12.0); transformers 5.27.1; Hugging Face token configured: False.

## Configured models

| Model | Role | License | Gated | Status | Pinned revision cached | transformers OK | VRAM est. (GB) | Fits 8 GB | Smoke test |
|---|---|---|---|---|---|---|---|---|---|
| `google/medgemma-1.5-4b-it` | medical_vlm | Health AI Developer Foundations (HAI-DEF) terms of use | auto | **BLOCKED_PENDING_AUTHORIZATION** | False | True | 5.0 | True | not run |
| `Qwen/Qwen3-VL-2B-Instruct` | general_vlm | Apache-2.0 | False | **AVAILABLE_UNGATED** | True | True | 4.3 | True | ok: 'yes', 1.07s, 4153.0 MB, deterministic=True |

## Measured inference cost (completed local runs)

| Run | Model | Calls | Mean generate latency (s) | Mean end-to-end latency (s) | Max peak GPU MB |
|---|---|---|---|---|---|
| `20261216T035336Z_pilot_fp_abnormality_claims__slake_pipeline_test_14a356` | qwen3_vl_2b_instruct | 70 | 0.356 | 0.381 | 4326.8 |
| `20261216T035443Z_pilot_fp_abnormality_claims__vqa_rad_41d492` | qwen3_vl_2b_instruct | 1255 | 0.245 | 0.264 | 4326.8 |

## Other candidates considered (not loaded)

**candidates**

- `google/medgemma-4b-it` (BLOCKED_PENDING_AUTHORIZATION; HAI-DEF terms of use): Comparator for SLAKE-style questions (v1.5 is less optimized for SLAKE format).
- `Qwen/Qwen3-VL-4B-Instruct` (AVAILABLE_UNGATED; Apache-2.0): Step-up general model if 2B is too weak; quantization alters log-probs.
- `Qwen/Qwen2.5-VL-3B-Instruct` (NOT_SELECTED; Qwen Research License (non-commercial)): Rejected: research-only license and no bf16 headroom on 8 GB.
- `StanfordAIMI/CheXOne` (AVAILABLE_UNGATED; CC BY-NC 4.0): Ungated chest-X-ray model on modern transformers; non-commercial; heavily contaminated w.r.t. VQA-RAD/SLAKE/PMC-VQA. Requires researcher decision.
- `StanfordAIMI/CheXagent-2-3b` (NOT_SELECTED; Ambiguous: HF tag MIT vs GitHub CC BY-NC-ND 4.0 (research only)): trust_remote_code; card pins python 3.10 / torch 2.7.1 / transformers 4.40 -> separate venv; trained on VQA-RAD, SLAKE, PMC-VQA, ReXVal, VinDr-CXR, MIMIC-CXR and more.
- `microsoft/llava-med-v1.5-mistral-7b` (NOT_SELECTED; Research use only (Microsoft Research license for code; data CC BY-NC 4.0); HF tag Apache-2.0): Custom llava_mistral class; repo pins transformers 4.36.2, scikit-learn 1.2.2, sentencepiece 0.1.99, bitsandbytes 0.41 (no py3.12/Windows wheels); NF4 only on 8 GB.
- `radvlm` (BLOCKED_PENDING_AUTHORIZATION; PhysioNet Credentialed Health Data License 1.5.0 (weights on PhysioNet)): LLaVA-OneVision-7B based; trained on MIMIC-CXR, CheXpert, VinDr-CXR, Chest ImaGenome, MS-CXR, PadChest-GR.
- `google/medgemma-2-E4B-it` (NOT_SELECTED; HAI-DEF terms of use): Released 2026-12-03; ~8B incl. per-layer embeddings - likely exceeds 8 GB even at NF4 (UNVERIFIED).

**verifiers**

- `torchxrayvision` (code Apache-2.0; weights CC-BY-4.0): Pathology classifier (no text tower); maps extracted findings to label scores.
- `microsoft/BiomedVLP-BioViL-T` (MIT (research use)): Needs hi-ml-multimodal 0.2.2 (archived repo, unpinned deps); text model needs trust_remote_code. Phrase grounding + image-text similarity.
- `chexzero` (MIT (weights on Google Drive)): Pins torch 1.10.2 / transformers 4.19 / numpy 1.19.5 (cannot run on sm_120 without re-pinning).
- `StanfordAIMI/CheXficient` (MIT): 2026 CLIP-style model; trust_remote_code; Windows support unverified.
- `google/medsiglip-448` (HAI-DEF terms of use (gated)): Shares MedGemma's image encoder - not an independent verifier for MedGemma.

**extractors**

- `radgraph` (MIT (checkpoints); original RadGraph dataset on PhysioNet is credentialed): Entity/relation extraction from report text; extraction quality must be evaluated separately from hallucination detection.

## Notes

- transformers 5.x: `dtype=` replaces `torch_dtype=`; quantisation via `BitsAndBytesConfig` only; `use_kernels=False` is set so no precompiled hub kernels are downloaded or executed at load time.
- All inference is local (`HF_HUB_OFFLINE=1` during runs). Gated models stay BLOCKED_PENDING_AUTHORIZATION until the researcher accepts their terms and logs in locally.
