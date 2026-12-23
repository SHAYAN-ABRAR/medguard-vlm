# Scientific decision gate (Sprint 3, task 11)

> **Correction, 2026-12-22 (Sprint 4); wording revised 2026-12-23 (Sprint 5).** The 4B's added value as a verifier, reported below, becomes **inconclusive** once the no-image features (question type, body region, image size) are in the baseline. Its log-loss reduction falls from 0.090 to 0.020 [−0.006, 0.046] on exploration, and from 0.094 to 0.025 [−0.002, 0.048] on SLAKE dev_b. Both intervals include 0, so a small benefit is neither shown nor ruled out. The 550 SLAKE questions used in this project (closed yes/no abnormality questions, 9% of the 5,972 English training and validation questions) can largely be answered from those features alone, so they were not a sound replication set for visual reliability. That is a statement about this subset, not about SLAKE as a whole. See `docs/sprint4/SCIENTIFIC_DECISION_GATE.md` §3. The original text is kept unchanged.

**Criterion.** Fixed in EXPERIMENT_LOG.md §1 before any Sprint 3 result existed. A source shows *credible exploratory incremental value* only if both hold:
1. On the pooled exploration set (VQA-RAD dev + SLAKE dev_a), adding it to E0 lowers cross-fitted log-loss with a 95% interval above 0.
2. On SLAKE dev_b, the point estimate of that reduction is also above 0.

SLAKE dev_b was analysed once, with the analysis code committed beforehand (`884cb4e`).

## 1. Result

| Source | (1) Pooled exploration: log-loss reduction [95% CI] | (2) SLAKE dev_b: reduction [95% CI] | Verdict |
|---|---|---|---|
| **Qwen3-VL-4B confidence, int8 (primary)** | **0.090 [0.048, 0.131]** | **0.094 [0.044, 0.141]** | **Meets the gate** |
| Qwen3-VL-4B confidence, NF4 (sensitivity) | 0.091 [0.042, 0.133] | 0.088 [0.032, 0.141] | Meets |
| BiomedCLIP margin | 0.004 [−0.020, 0.025] | −0.001 [−0.003, 0.001] | Does not meet |
| Semantic entropy (baseline) | 0.001 [−0.008, 0.010] | −0.010 [−0.021, 0.002] | Does not meet |
| 2B L2 recheck (same model; shown for completeness) | 0.020 [−0.011, 0.049] | 0.096 [0.047, 0.141] | Does not meet (1). Large on SLAKE, harmful on VQA-RAD |

## 2. The five questions

1. **Does a stronger VLM improve baseline discrimination?** Modestly.
   - Pooled abnormality AUROC is 0.802 against 0.727 (+0.075 [0.019, 0.128]); accuracy is 0.729 against 0.670 (+0.059 [0.000, 0.115]).
   - The intervals for each dataset alone, and for the replication, include 0.
   - The 4B makes far fewer claims (244 vs 364) and half as many of them are unsupported (16% vs 32%).
2. **Does BiomedCLIP provide complementary information?** Not detectably.
   - Alone it is weak: raw AUROC 0.53–0.62 for unsupported claims.
   - It adds no incremental value, is near chance on X-rays, and is sensitive to prompt wording and synonyms.
3. **Does an alternative VLM improve detection?** Yes, in exploration and in the one replication.
   - E4 vs E0, AUROC: +0.130 [0.081, 0.181] pooled; +0.152 [0.090, 0.216] on replication.
   - Error rate among the 70% of claims kept: 0.195 vs 0.267 pooled; 0.050 vs 0.125 on replication.
4. **Do confidently unsupported claims become easier to identify?** Not established.
   - There are only 12–13 such claims, nearly all from VQA-RAD; each SLAKE partition holds one.
   - Both independent sources tend to rank them below confidently supported claims (pooled AUROC: 4B 0.71, BiomedCLIP 0.76), but the intervals are wide.
   - Semantic entropy cannot see them at all.
5. **Is the accuracy–cost trade-off reasonable?** For the 4B, plausibly.
   - E4 costs 0.60 s (NF4) to 0.84 s (int8) per claim against 0.24 s for E0, i.e. 2.4–3.4×.
   - Model switching adds cost if the two models cannot share the GPU.
   - Semantic entropy costs more (1.46 s) and adds nothing; BiomedCLIP is nearly free and adds nothing.

## 3. What this result means, and what it does not

**It means:** in exploratory development data, a second, stronger VLM's confidence about the same question tells us something about whether the primary model's abnormality claim is supported, beyond the primary model's own confidence. This replicated once on a held-back development partition.

**It does not mean:**
- **Independent evidence in a strong sense.** Both models are Qwen3-VL with undisclosed training data, and much of the gain may simply be that the 4B is a better model.
- **That verification beats simply using the 4B.** This was not compared; the two models' claim sets differ.
- **That it holds against clinical truth.** The labels are dataset reference answers. VQA-RAD dev was already analysed in Sprint 2, and dev_b comes from the same distribution as dev_a.
- **Novelty.** Checking one model's output with another, stronger model is a well-known idea (ensembles, cross-model verification). No novelty is claimed.
- **Clinical usefulness.**

## 4. Recommendation

- **Reconsider the proposed methodology before writing protocol v2.** Sprints 2 and 3 do not support adaptively acquiring diverse, mostly weak or same-model signals:
  - same-model rechecks are inconsistent across datasets;
  - semantic entropy is redundant with L1 confidence;
  - BiomedCLIP adds nothing;
  - acquisition policies built on these signals did not help (Sprint 2).

  The only consistent gain is cross-model checking by a stronger model.
- **If the work continues, ask a narrower question.** Does checking a primary model's abnormality claims with a second VLM reduce unsupported claims at matched compute, compared with simply using the stronger model alone? Pose it per question, so both strategies are scored on the same questions. It needs:
  - a pre-specified common endpoint, for example unsupported abnormality assertions per 100 questions at a fixed number of asserted abnormalities;
  - a fixed budget unit;
  - fresh evaluation data.
- **Get fresh labels of better quality.** The strongest candidate is VinDr-CXR, where radiologists read the images, once credentialing allows. Public options needing Phase C approval:
  - SLAKE's official test split, minus images shared or near-duplicated with development images;
  - VQA-RAD's test split, minus the 202 images it shares with the train split.
- **Stop tuning on the current development pools.** VQA-RAD dev, SLAKE dev_a and SLAKE dev_b have now served for exploration and one replication. Any further analysis on them must be labelled as such.

## 5. Overfitting risk

- **Many comparisons, one pre-declared test.** 8 configurations × 4 analyses, 4 incremental tests × 4 pools, plus strata, prompt families, synonyms and subgroups. Only the gate criterion was pre-declared; everything else is descriptive.
- **Reused data.** VQA-RAD dev has been analysed in Sprints 2 and 3. SLAKE dev_a was explored. SLAKE dev_b was used once.
- **Decisions taken after seeing data.** Only the tie-break on 4B precision, resolved by running both; the conclusions are identical.
