# Computational cost analysis (Sprint 3, task 10)

All costs were measured on the RTX 5060 Laptop GPU (8 GB) with 16 GB of RAM, often only about 1 GB free.
- **Scope:** exploration pools (546 questions; 364 claims of the primary model).
- **Warm** excludes each run's first call, which is reported separately as **cold**.
- **Budget:** warm GPU seconds are a *candidate* budget unit, not a locked protocol decision.
- **Calls vs compute:** equal call counts are not treated as equal compute; §3 shows how far they diverge.

## 1. Per operation

| Operation | Calls | Failures | Cold first call | Warm GPU, mean (median) | End-to-end wall, mean | Input tokens (visual) | Output tokens | Peak GPU |
|---|---|---|---|---|---|---|---|---|
| 2B L1 (768 px cap) | 546 | 0 | 1.46 s | 0.244 s (0.243) | 0.264 s | 425 (399) | 2 | 4,229 MB |
| 2B L2 (1024 px) | 364 | 0 | 0.39 s | 0.454 s (0.475) | 0.484 s | 980 (942) | 2 | 4,327 MB |
| 2B L3 (512 px) | 364 | 0 | 0.20 s | 0.197 s (0.198) | 0.213 s | 269 (236) | 2 | 4,156 MB |
| 2B semantic entropy (15 samples, one batched call) | 364 | 0 | 0.97 s | 1.215 s (1.366) | 1.237 s | 454 (427) | 30 | 5,728 MB |
| 4B L1, int8 | 546 | 0 | 2.24 s | 0.590 s (0.582) | 0.605 s | 425 (399) | 2 | 4,896 MB |
| 4B L1, NF4 | 546 | 0 | 1.23 s | 0.352 s (0.386) | 0.365 s | 425 (399) | 2 | 3,038 MB |
| BiomedCLIP | 546 | 0 | 0.90 s | 0.026 s (0.018) | 0.026 s | 196 image patches; text embeddings cached | 0 | 875 MB |

## 2. Per model: loading, memory, switching

| Model | Load time (cold process) | GPU after load | Peak GPU | Peak process RAM (working set) | 812 questions, end to end |
|---|---|---|---|---|---|
| Qwen3-VL-2B, bf16 | 10.1 s | 4,059 MB | 5,728 MB (semantic-entropy batch) | 2,064 MB | 22.2 min, including L2, L3 and semantic entropy on 555 claims |
| Qwen3-VL-4B, int8 | 26.2 s | 4,616 MB | 4,897 MB | 2,396 MB | 8.1 min (L1 only) |
| Qwen3-VL-4B, NF4 | 16.5 s | 2,775 MB | 3,038 MB | 2,399 MB | 5.1 min (L1 only) |
| BiomedCLIP, fp32 | 10.1 s | 750 MB | 875 MB | 2,242 MB | 25 s |

**Co-residence and switching.**
- **4B int8 + 2B:** about 4.2 + 4.9 GB, which exceeds 8 GB. Every 2B→4B switch therefore costs about 26 s of reloading.
  - Spread over a batch of 364 claims that is about 0.07 s per claim.
  - For a single interactive claim it dominates everything.
- **4B NF4 + 2B:** about 4.2 + 3.0 GB. They might share the GPU for L1-only use, but this **was not tested**.
- **BiomedCLIP + 2B:** about 5.1 GB; fits.

**Caveat on load times.** They include Windows paging (the page file grew to 22 GB during the sprint), so they are not controlled measurements.

## 3. Per configuration, per claim

Every configuration first needs the 2B's L1 to produce the claim. The middle columns therefore *include* that call. E1 and E2 are listed as "alone", but in practice they cost E0 plus their own call.

| Config | Model calls per claim | Warm GPU s per claim (4B int8) | (4B NF4) | Pooled exploration AUROC | Error rate at 70% kept |
|---|---|---|---|---|---|
| E0 | 1 | 0.244 | | 0.680 | 0.267 |
| E1 (2B claim + 4B) | 2 | 0.834 | 0.596 | 0.795 | 0.212 |
| E2 (2B claim + BiomedCLIP) | 2 | 0.270 | | 0.562 | 0.290 |
| E3 | 2 | 0.270 | | 0.702 | 0.258 |
| E4 | 2 | 0.835 | 0.597 | **0.810** | **0.195** |
| E5 | 3 | 0.861 | 0.623 | 0.806 | 0.199 |
| E6 (15 samples) | 2 | 1.459 | | 0.580 | 0.263 |
| E7 | 2 | 0.699 | | 0.728 | 0.231 |

**Reading.**
- **Calls are a poor proxy for compute.** Five configurations make two calls per claim, yet they cost 0.27 s (E2, E3), 0.70 s (E7), 0.83 s (E4 int8) and 1.46 s (E6).
- **Semantic entropy is the most expensive option and the least useful.**
- **BiomedCLIP is nearly free (+0.026 s) but adds nothing.**
- **The 4B buys the only consistent gain**, at +0.35 s (NF4) or +0.59 s (int8) per claim, plus switching costs when the two models cannot share the GPU.
- **On SLAKE, a same-model L2 recheck** (+0.45 s) achieved incremental value similar to the 4B's, but on VQA-RAD it made things worse (EVIDENCE_COMPLEMENTARITY_ANALYSIS.md §4).
- **Budget-matched comparisons** were not run beyond this table. A matched-budget experiment needs the budget unit fixed first (protocol v2 decision).
