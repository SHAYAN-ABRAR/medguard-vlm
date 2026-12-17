# Stronger VLM feasibility: Qwen3-VL-4B-Instruct (Sprint 3, task 4)

Exploratory development data only. A larger model was **not assumed** to be more accurate; it was measured against Qwen3-VL-2B on the same questions.

## 1. Model

| Item | Finding |
|---|---|
| Identifier | `Qwen/Qwen3-VL-4B-Instruct` |
| Revision | `ebb281ec70b05090aa6165b016eac8ec08e71b17` (last modified 2025-10-15) |
| Licence | Apache-2.0 (Hugging Face licence tag); not gated |
| Size | 14 files, 8.89 GB; weights 8.88 GB (bf16 safetensors) |
| Storage | `G:\MedGuardData\hf_cache`, through a directory junction from the default Hugging Face cache. C: had 27 GB free, then 16 GB after Windows grew its page file |
| Download | 23 min; the first attempt failed with a CDN error and the retry succeeded |
| Training data | Not disclosed. The model card cites only the Qwen3, Qwen2.5-VL, Qwen2-VL and Qwen-VL technical reports. **Contamination with VQA-RAD and SLAKE is unknown** |
| Independence | Same family as the primary 2B model (Qwen3-VL), so not fully independent: their claim-level log-odds correlate (Spearman 0.34) |
| Loader | transformers 5.27.1 (SDPA attention, `use_kernels=False`, offline); bitsandbytes 0.51.0 |

## 2. Quantization

bf16 was not attempted: 8.88 GB of weights exceed the 8 GB of VRAM.

| Measure | NF4 (double quantization, bf16 compute) | int8 (LLM.int8) |
|---|---|---|
| Load time, cold process (from G:) | 16.5–20.3 s | 26.2–26.8 s |
| GPU memory after load | 2,775 MB | 4,616 MB |
| Peak GPU memory (L1 calls) | 3,038 MB | 4,897 MB |
| Peak process RAM (working set) | 2,399 MB | 2,400 MB |
| Warm L1 latency, mean (median), 546 questions | 0.352 s (0.386) | 0.590 s (0.582) |
| Cold first call | 1.23 s | 2.24 s |
| Failures | 0 of 892 calls | 0 of 892 calls |
| Same process, 40 questions twice | 40/40 identical answers; max change in log-odds 0.0 | 40/40; 0.0 |
| Separate processes (feasibility vs main run) | n/a | max change in log-odds 0.0 |
| NF4 vs int8 on the same 40 questions | 95% answer agreement; Spearman 0.90 between log-odds | |
| Token-level confidence | yes/no probability mass at the first token: median 1.0, 5th percentile 1.0. 0 unparsed answers. Log-odds sign disagreed with the generated answer on 3 of 546 questions (2B: 5) | same |

**Precision used.** int8 is primary and NF4 is a sensitivity analysis, because the pre-declared selection rule was ambiguous (see EXPERIMENT_LOG.md, "Deviation"). **NF4 changes no conclusion below.**

## 3. Paired comparison with Qwen3-VL-2B (same questions, int8)

All usable questions, scored against the reference answer:

| | VQA-RAD dev (262) | SLAKE dev_a (284) | Pooled exploration (546) | SLAKE dev_b replication (266) |
|---|---|---|---|---|
| Accuracy, 2B | 0.618 [0.543, 0.688] | 0.718 [0.667, 0.767] | 0.670 [0.626, 0.714] | 0.718 [0.668, 0.767] |
| Accuracy, 4B | 0.710 [0.642, 0.779] | 0.747 [0.688, 0.802] | 0.729 [0.684, 0.772] | 0.741 [0.682, 0.799] |
| Δ accuracy (4B − 2B) | 0.092 [−0.000, 0.188] | 0.028 [−0.041, 0.104] | 0.059 [0.000, 0.115] | 0.023 [−0.054, 0.097] |
| Abnormality AUROC, 2B | 0.703 [0.619, 0.783] | 0.745 [0.676, 0.801] | 0.727 [0.683, 0.776] | 0.757 [0.698, 0.816] |
| Abnormality AUROC, 4B | 0.768 [0.689, 0.842] | 0.797 [0.738, 0.854] | 0.802 [0.754, 0.846] | 0.804 [0.739, 0.863] |
| Δ AUROC | 0.065 [−0.016, 0.147] | 0.052 [−0.024, 0.129] | **0.075 [0.019, 0.128]** | 0.046 [−0.040, 0.126] |

The two models **generate different claims**: they agree on whether to claim for only 61% of pooled questions. Model-specific and shared-claim results are therefore kept apart:

| | VQA-RAD dev | SLAKE dev_a | Pooled exploration | SLAKE dev_b |
|---|---|---|---|---|
| 2B claims (unsupported) | 164 (81) | 200 (35) | 364 (116; 32%) | 191 (34) |
| 4B claims (unsupported) | 68 (21) | 176 (19) | 244 (40; 16%) | 159 (15) |
| Error AUROC, each model on **its own** claims (not paired) | 2B 0.605; 4B 0.736 | 2B 0.697; 4B 0.768 | 2B 0.693 [0.637, 0.748]; 4B 0.779 [0.689, 0.865] | 2B 0.727; 4B 0.656 [0.497, 0.807] |
| **Shared** claims (both models claim): error AUROC, paired | 62: 2B 0.519, 4B 0.731, Δ 0.212 [0.021, 0.429] | 135: 2B 0.550, 4B 0.848, Δ 0.298 [0.193, 0.419] | 197: 2B 0.607, 4B 0.813, **Δ 0.206 [0.104, 0.331]** | 122: 2B 0.631, 4B 0.771, Δ 0.140 [0.021, 0.276] |

With NF4, the pooled exploration results are: accuracy 0.725, abnormality AUROC 0.810, 232 claims (35 unsupported), shared-claim Δ AUROC 0.150 [0.049, 0.270].

## 4. Reading

- **Baseline discrimination.** The 4B separates abnormal from normal references better than the 2B, but only modestly. The pooled improvement is +0.075 [0.019, 0.128] in AUROC. Each dataset's own interval includes 0, and the replication's does too.
- **Claim behaviour.** The 4B asserts far fewer abnormalities (244 against 364 claims on the same 546 questions), and fewer of its claims are unsupported (16% against 32%).
- **As a verifier of the 2B's claims**, the 4B is the strongest signal measured; see INDEPENDENT_EVIDENCE_RESULTS.md.
- **Open question.** Is "2B plus the 4B as verifier" any better than simply using the 4B? The claim sets differ, so this needs a defined common comparison. It was not run.
- **Cost.** One 4B call costs 2.4× (int8) or 1.4× (NF4) a 2B call. An int8 4B cannot share the 8 GB GPU with the 2B; see COMPUTATIONAL_COST_ANALYSIS.md.
