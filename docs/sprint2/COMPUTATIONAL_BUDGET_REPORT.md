# Computational budget report (Sprint 2, task 8)

Measured on the development run `20261216T052430Z_sprint2_verification_ops__vqa_rad_dev_eb8da9` (VQA-RAD calibration partition; Qwen3-VL-2B-Instruct bf16; RTX 5060 Laptop 8 GB).

**Mean per call.** "Warm" excludes each operation's first call; "cold" is the first call after the model loaded. Aggregates are in `results/sprint2/<run>/analysis.json`.

| Operation | Calls | Visual tokens | Prompt tokens (incl. visual) | Generated tokens | Generate time (s) | Wall time (s) | Peak GPU (MB) |
|---|---|---|---|---|---|---|---|
| L1 (768 px cap) | 262 | 389 | 416 | 2 | 0.233 | **0.254** | 4,228 |
| L2 (1,024 px) | 164 | 842 | 880 | 2 | 0.408 | 0.446 | 4,327 |
| L3 (512 px) | 164 | 211 | 244 | 2 | 0.196 | 0.211 | 4,155 |
| Region proposal (JSON box) | 164 | 379 | 439 | 43 | 3.158 | **3.179** | 4,233 |
| Crop look | 164 | 242 | 269 | 2 | 0.212 | 0.226 | 4,227 |
| Mask look | 164 | 379 | 406 | 2 | 0.234 | 0.256 | 4,227 |
| Semantic entropy, 15 samples (one batched call) | 164 | 379 | 406 | 30 | 1.093 | **1.115** | **5,713** |

- **Model loading:** 9.95 s in this run; 11.52 s in the pilot.
- **Cold start:** the first call after loading took 1.63 s, versus 0.25 s warm (CUDA warm-up). Later operations' first calls were already warm. Report cold start separately, and never mix it into a per-claim mean.
- **Preprocessing** (wall minus generate time) is about 0.02 s per look.

## Consequences

1. **Calls are not compute.**
   - One region-proposal call costs as much as 12 L1 calls (3.2 s vs 0.25 s), because it generates 43 tokens.
   - One batched 15-sample call costs about 4.4 L1 calls, and raises peak memory by 1.5 GB.
   - In the pilot, at equal calls, the fixed second look used 32% more prompt tokens and 24% more latency than adaptive rechecking.
2. **Visual tokens dominate prompt length:** 389 of 416 tokens for L1. Resolution therefore sets cost: 1,024 px costs 2.2× the visual tokens of 768 px.
3. **Batched sampling** makes semantic entropy relatively cheap in latency, but not in memory or generated tokens.

## Matched-budget framework

- **Recording.** Every `Evidence` record carries calls, input, visual and output tokens, generate and wall time, and peak memory, so any unit can be summed per claim.
- **Matching check.** `evaluation/protocol_tools.budget_matched(cost_a, cost_b, tolerance=0.05)` decides whether two methods are compared at a matched budget, in a stated unit.
- **Example.** The pilot's B and C were matched in calls but **not** in latency (0.664 vs 0.534 s per claim).
- **Recommendation for protocol v2.** Make warm GPU wall time per claim the primary budget unit, and report calls, visual tokens and generated tokens beside it. Measure cold start and model loading once per run.

**Not measured:** CPU-only time, energy use, and multi-claim batching across questions. Every run so far processes one claim at a time.
