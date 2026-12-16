# Verification operations (Sprint 2, task 3)

Code: `src/visual_verification/operations.py`. Tests: `tests/test_verification_operations.py`.

## The interface

Every operation returns one `Evidence` record with these fields:

| Field | Meaning |
|---|---|
| `operation`, `evidence_type` | Name, and what the score is (`vlm_logodds`, `semantic_entropy`, `region`, later `encoder_similarity`) |
| `model_id` | Model that produced it |
| `score` | Higher = more support for the claim. Scales differ by type; **no score is a calibrated probability** |
| `status` | `ok`, `failed` (the exception text is kept in `detail`) or `not_applicable` (e.g. no region to crop) |
| `calls`, `input_tokens`, `visual_tokens`, `output_tokens` | Measured per call. Visual tokens are counted from the image placeholder tokens in the prompt |
| `latency_s` / `wall_s` | Generate-only time / end-to-end time including image preprocessing |
| `peak_gpu_mb` | Peak CUDA memory during the call |
| `applicable_claim_types` | Currently only `closed_abnormality`: the model answered a yes/no question with the abnormal option |

## Operations

| Candidate (task 3) | Status | Notes |
|---|---|---|
| Original image inference | Implemented, run | `vlm_look` with look L1 |
| Resolution-based rechecking | Implemented, run | `vlm_look` with L2 (1,024 px) and L3 (512 px) |
| Anatomically informed cropping | **Partly.** A VLM-proposed region, not anatomy-based | The VLM is asked for the region relevant to the question (JSON box, 0–1000 relative coordinates, checked on images); the crop keeps the box plus a 15% margin. No anatomical model (segmentation or localization) is integrated, so this is *question-informed*, not *anatomically informed* |
| Region masking | Implemented, run | The same box filled black, then the L1 question is asked again (a persistence check in the spirit of CoEV). Masked images are out of distribution for the model |
| Independent medical image-text encoder | Interface only | No encoder installed yet. BiomedCLIP is the candidate (MIT, 0.78 GB) but needs the `open_clip_torch` package; see MODEL_FEASIBILITY_V2.md |
| Independent abnormality classifier | Not implemented | torchxrayvision (chest X-ray only) is the candidate |
| Semantic entropy | Implemented, run | 15 answers sampled in one batched call; polarity clusters; per-budget entropy and claim agreement in `detail` |
| Alternative VLM inference | Interface ready | `vlm_look` with another model object. No second VLM is downloaded: the candidates exceed the 5 GB approval threshold |

## What the development run showed

164 development claims (VQA-RAD calibration partition):
- **Region proposal** parsed on 164 of 164 claims, but the boxes are not specific:
  - median box area is 25% of the image;
  - 53 of 164 boxes cover more than half the image, and 6 cover less than 2%;
  - asked for "the liver" on a pelvic CT slice where no liver is visible, the model still returned a confident box (a coordinate-check image).

  **The region is the evaluated model's own guess and can be hallucinated.**
- **Cropping** almost never changes the answer: 2.4% of claims flip.
- **Masking** changes it often (34.1% flip), but the masked score does not separate supported from unsupported claims (AUROC 0.506). A flip after masking is not evidence of hallucination here. The distribution-shift warning applies.
- **No operation failed** (0 `failed` records), so failure handling is tested only with the mock model.

## Not assumed

- Cropping and masking are not assumed to help, and they did not in this run.
- The VLM-proposed region is not independent evidence: it comes from the model under test.
- Every claim in this document comes from one small development run (164 claims, one 2B model).
