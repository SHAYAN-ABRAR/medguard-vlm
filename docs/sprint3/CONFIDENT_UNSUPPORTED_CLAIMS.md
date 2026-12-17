# Confidently unsupported claims (Sprint 3, task 8)

**Exploratory subgroup analysis.** Hypothesis-generating only.

## 1. Definition (fixed before results)

A claim by Qwen3-VL-2B counts as **confidently unsupported** when all three hold:
1. The reference answer does not assert the claimed abnormality.
2. Its L1 log-odds are in the top third among the pool's claims.
3. All 15 semantic-entropy samples (T = 1.0) repeat the abnormal answer.

**Comparison group:** "confidently supported" claims meet (2) and (3), and the reference agrees with them.

**What "unsupported" means here.** It is a disagreement with the dataset's reference answer. It is **not** a clinically established hallucination:
- VQA-RAD answers were written by clinicians; SLAKE answers were annotated by the dataset authors.
- Neither was adjudicated against these model claims, and nobody re-read the images.
- Some of these cases may be reference errors, ambiguous questions or polarity-rule mistakes.
- No claim here is described as medically false.

## 2. How many there are

| Pool | Claims | Unsupported | Top-third confidence | Top third and unanimous | **Confidently unsupported** | Confidently supported | Unsupported with unanimous samples, any confidence |
|---|---|---|---|---|---|---|---|
| VQA-RAD dev | 164 | 81 | 55 | 33 | **13** | 20 | 19 |
| SLAKE dev_a | 200 | 35 | 67 | 65 | **1** | 64 | 13 |
| Pooled exploration* | 364 | 116 | 122 | 113 | **12** | 101 | 32 |
| SLAKE dev_b (replication) | 191 | 34 | 64 | 64 | **1** | 63 | 12 |

\* The pooled analysis uses the pooled top-third threshold, so its counts are not the sums of the rows above.

Confidently unsupported claims are **rare and almost all from VQA-RAD**. Across both datasets, 44 unsupported claims drew 15 unanimous samples at some confidence level (19 + 13 + 12). Semantic entropy is zero for all of them by construction, so it cannot flag them. Its AUROC among high-confidence claims was 0.39 on VQA-RAD.

## 3. Can independent sources tell them apart?

Within "top third and unanimous" claims:

| | VQA-RAD dev (13 vs 20) | Pooled exploration (12 vs 101) |
|---|---|---|
| 4B also claims no abnormality: confidently unsupported vs supported | 54% vs 35% | 33% vs 17% |
| BiomedCLIP margin below the median claim: confidently unsupported vs supported | 69% vs 25% | 75% vs 50% |
| AUROC, 4B log-odds | 0.615 [0.388, 0.825] | 0.709 [0.570, 0.823] |
| AUROC, BiomedCLIP margin | 0.739 [0.511, 0.921] | 0.764 [0.573, 0.894] |

The SLAKE partitions each hold 1 such claim, so nothing is estimable there. The replication cannot test this subgroup.

## 4. Reading

- Both independent sources rank the few confidently unsupported claims lower than confidently supported ones more often than chance would. The intervals are wide and rest on 12–13 cases.
- BiomedCLIP looks relatively better here than overall, where it adds nothing to E0. That contrast is exactly what chance in a small, post-hoc-interesting subgroup would produce, so it is **not** evidence that BiomedCLIP catches confident errors.
- A real test needs more confidently unsupported claims, with references adjudicated by a clinician. One option is the 13 VQA-RAD cases plus more from a larger development pool (decision 4 in RESEARCH_HANDOFF_V3.md).
