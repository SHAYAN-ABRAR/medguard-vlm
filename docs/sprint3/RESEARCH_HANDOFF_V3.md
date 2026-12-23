# Research handoff v3: Sprint 3 (independent evidence, stronger baselines, scientific feasibility)

> **Correction, 2026-12-22 (Sprint 4); wording revised 2026-12-23 (Sprint 5).** The 4B's added value as a verifier, reported below, becomes **inconclusive** once the no-image features (question type, body region, image size) are in the baseline. Its log-loss reduction falls from 0.090 to 0.020 [−0.006, 0.046] on exploration, and from 0.094 to 0.025 [−0.002, 0.048] on SLAKE dev_b. Both intervals include 0, so a small benefit is neither shown nor ruled out. The 550 SLAKE questions used in this project (closed yes/no abnormality questions, 9% of the 5,972 English training and validation questions) can largely be answered from those features alone, so they were not a sound replication set for visual reliability. That is a statement about this subset, not about SLAKE as a whole. See `docs/sprint4/SCIENTIFIC_DECISION_GATE.md` §3. The original text is kept unchanged.

**Date:** 2026-12-18. **From:** Claude Code. **To:** Shayan Abrar.

All of this is **exploratory development work**:
- No confirmatory experiment was run, and protocol V2 was not finalised.
- The spent pilot evaluation half and every official test split were left untouched, and no restricted data was accessed.
- No novelty or clinical-readiness claim is made.

## Summary

- **Security audit: the GitHub repository is public**, though it was created private. Nothing secret or restricted is in it, but the push is withheld until you decide (decision 1). My earlier reports called it "private"; that was wrong and has been corrected.
- **The decision gate was fixed before any result. One source met it: Qwen3-VL-4B's confidence.** Adding it to the 2B's confidence lowered cross-fitted log-loss by 0.090 [0.048, 0.131] on pooled exploration data. The one replication on held-back SLAKE data gave 0.094 [0.044, 0.141], and NF4 instead of int8 gave the same answer.
  - E4 (2B + 4B) vs E0 (2B alone): AUROC for detecting unsupported claims 0.810 vs 0.680, error rate among 70% of claims kept 0.195 vs 0.267.
  - On replication: 0.859 vs 0.706 and 0.050 vs 0.125.
  - **Caveat:** both models are Qwen3-VL, and much of the gain may simply be that the 4B is a better model. "Check the 2B with the 4B" was not compared with "just use the 4B".
- **BiomedCLIP added nothing.**
  - It is weak on its own: AUROC 0.61–0.67 for abnormal vs normal references, and near chance on X-rays.
  - It gives no incremental value beyond the 2B's confidence.
  - Its scores are sensitive to prompt wording and synonyms.
- **Semantic entropy added nothing and cost the most** (1.46 s per claim). It is largely the L1 confidence again (Spearman 0.81–0.87).
- **Sprint 2's negative finding on same-model rechecks is dataset-dependent.** It holds on VQA-RAD. On SLAKE, a higher-resolution second look by the 2B added about as much as the 4B.
- **Confidently unsupported claims are rare:** 13 in VQA-RAD dev and 1 in each SLAKE partition. Neither independent source identified them reliably.
- **Recommendation: reconsider the methodology before protocol V2**; see SCIENTIFIC_DECISION_GATE.md §4.

## Completed implementation

| Component | Where |
|---|---|
| Security and data-licensing audit | REPOSITORY_SECURITY_AUDIT.md |
| Qwen3-VL-4B download, int8/NF4 loading, feasibility measurements | STRONGER_VLM_FEASIBILITY.md; weights on G: through a cache junction |
| BiomedCLIP integration: revision-pinned, offline, prompt ensemble, synonyms | `src/visual_verification/encoders.py`, `configs/sprint3/biomedclip_prompts.yaml`, BIOMEDCLIP_INTEGRATION.md |
| SLAKE development pool: train+validation, near-duplicate image groups, dev_a/dev_b, locked by SHA-256 | `scripts/build_slake_dev_pool.py`, DATASET_READINESS_REPORT.md |
| Evidence runner for 2B, 4B and BiomedCLIP; refuses spent or test data; records cold load, RAM, VRAM and failures | `scripts/run_sprint3_evidence.py` |
| Analysis: E0–E7, complementarity, confidently unsupported claims, BiomedCLIP sensitivity, costs, reproducibility, quantization | `scripts/analyze_sprint3.py`; `results/sprint3/*/analysis.json` and `tables.md` |
| Fusion fix: standardization inside folds (opt-in, so Sprint 2 stays reproducible) | `evaluation/evidence_diversity.py` |
| Tests | 221 passing, including new tests for prompts, grouping, scaling and an end-to-end synthetic analysis |
| PhysioNet metadata-only acquisition plan | DATASET_READINESS_REPORT.md §5 |

## Experimental findings

INDEPENDENT_EVIDENCE_RESULTS.md, EVIDENCE_COMPLEMENTARITY_ANALYSIS.md, CONFIDENT_UNSUPPORTED_CLAIMS.md and STRONGER_VLM_FEASIBILITY.md carry the full tables.
- **Data:** 812 development questions.
- **Claims (2B):** 555, of which 364 are in exploration and 191 in replication.
- **Runs:** 0 failed operations in any run.
- **Reproducibility:** L1 matched Sprint 2 exactly (262/262 questions; all 164 semantic-entropy sample sets identical).
- **Determinism:** both 4B precisions gave identical results when repeated.

## Negative findings

- BiomedCLIP gives no incremental value. On replication, the claims only BiomedCLIP rejects were unsupported *less* often than average.
- Semantic entropy is redundant and expensive, and blind to confident errors by construction.
- The resolution recheck harms on VQA-RAD.
- The 4B's own-claim discrimination on SLAKE dev_b (0.656) was below the 2B's (0.727).
- Combining all sources (E5) performed about the same as the 2B + 4B pair (E4): pooled AUROC 0.806 vs 0.810, replication 0.866 vs 0.859, log-loss within 0.004.

## Statistical uncertainty

- Intervals are 95% cluster bootstraps around fixed cross-fitted predictions, so they are somewhat optimistic.
- Error counts are small: 116 unsupported claims in exploration, 34 in replication, and 12–15 in the confident subgroups.
- AUROC of pooled cross-fitted predictions understates single scores. Raw-score AUROCs are reported alongside (FAILURE_LOG.md #8).
- Development data is reused, and many comparisons are descriptive. Only the gate was pre-declared (SCIENTIFIC_DECISION_GATE.md §5).

## Computational limitations

- **GPU (8 GB).** The 4B needs int8 (4.9 GB peak) or NF4 (3.0 GB peak). int8 cannot share the GPU with the 2B (switching costs about 26 s per reload). NF4 sharing the GPU with the 2B was not tested.
- **RAM.** Every process peaks at 2.0–2.4 GB, with about 1 GB of RAM free. The page file on C: grew to 22 GB, leaving 16 GB free on C:.
- **Per claim, warm.** E0 0.24 s; E4 0.60–0.84 s; semantic entropy 1.46 s; BiomedCLIP 0.03 s. Configurations with the same number of calls differ more than 5× in compute (two calls: 0.27 s to 1.46 s).

## Data contamination risks

- **Qwen3-VL 2B and 4B:** training data undisclosed, so overlap with VQA-RAD and SLAKE is unknown.
- **BiomedCLIP:** trained on PMC-15M, which shares its source with PMC-VQA. Overlap with VQA-RAD (MedPix images) and SLAKE images is unknown.
- **Reference answers:** VQA-RAD's are by clinicians and SLAKE's by the dataset authors. Neither is an adjudication of these claims, and "unsupported" means disagreement with the reference, not established hallucination.
- **Future held-out sets** must exclude images shared with development data: 202 VQA-RAD images; SLAKE test images identical or near-identical to development images.

## Outstanding failures and open items

- The repository visibility issue (FAILURE_LOG.md #1).
- Not done: "4B alone vs 2B + 4B"; budget-matched experiments; NF4 sharing the GPU with the 2B; clinical review of the confidently unsupported cases; correcting the PhysioNet YAML discrepancies.

## Deliverables

All in `docs/sprint3/`:
- RESEARCH_HANDOFF_V3.md (this file)
- REPOSITORY_SECURITY_AUDIT.md
- STRONGER_VLM_FEASIBILITY.md
- BIOMEDCLIP_INTEGRATION.md
- INDEPENDENT_EVIDENCE_RESULTS.md
- EVIDENCE_COMPLEMENTARITY_ANALYSIS.md
- CONFIDENT_UNSUPPORTED_CLAIMS.md
- COMPUTATIONAL_COST_ANALYSIS.md
- DATASET_READINESS_REPORT.md
- SCIENTIFIC_DECISION_GATE.md
- EXPERIMENT_LOG.md
- FAILURE_LOG.md
- `slake_dev_pool_summary.json`

Machine-readable metrics are in `results/sprint3/`.

## Decisions requiring your approval

1. **Repository visibility, then the push.** *Resolved 2026-12-18:* the researcher instructed "push it". The repository stays public, and the Sprint 2 and 3 commits were pushed.
2. **Direction after the gate.** One of:
   - (a) reconsider or pivot the methodology;
   - (b) narrow it to cross-model verification: test "2B + 4B verifier vs 4B alone" at matched compute, scored per question, on fresh data;
   - (c) stop this line of work.
3. **If (b):**
   - fix the common endpoint and the budget unit (warm GPU seconds is the candidate);
   - choose NF4 or int8 for the 4B;
   - approve fresh evaluation data. Official test splits need Phase C approval, after removing images that overlap development data.
4. **Clinician review** of the 13 confidently unsupported VQA-RAD claims (CC0 data). It would separate reference disagreement from real hallucination.
5. **PhysioNet, after credentialing:**
   - sign each dataset's agreement;
   - approve the order ReXVal → MIMIC-Ext-MIMIC-CXR-VQA (+ about 500 JPGs) → VinDr-CXR test split. The last is probably above 2 GB, so it needs your approval.
6. **BiomedCLIP:** drop it, or keep it only as a CT/MRI hypothesis to test on fresh data.
7. **Polarity review sheet** (pending since Sprint 2): `docs/pilot/polarity_review_sheet.csv`.
