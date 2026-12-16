# Protocol v2: technical notes (preparation only; no confirmatory run)

These notes describe the statistical infrastructure for a future pre-registered protocol v2 (code: `evaluation/protocol_tools.py`, tests: `tests/test_protocol_tools.py`). The researcher chooses the design and the margins and freezes them **before** any confirmatory data is touched.

## 1. Data partitions

| Requirement | Implementation |
|---|---|
| **Locked calibration and evaluation partitions** | `lock(content, path)` writes the assignment with a SHA-256 of its canonical JSON. It refuses to overwrite an existing lock, so a change needs a new versioned file. `load_locked(path, expected_sha256)` refuses a file whose content no longer matches |
| **Group-aware splitting** | `src/datasets/splits.grouped_partition` (existing). Group key by dataset: **case group** for VQA-RAD (no patient IDs); **PMC article** for PMC-VQA, the Figure_path prefix (official splits are article-disjoint: 0 shared articles); patient or study for MIMIC after authorization |
| **Development data** | Must never overlap a locked evaluation partition. The pilot's evaluation half is spent and stays out of v2 |
| **Official test splits** | Remain untouched until Phase C approval. VQA-RAD test shares 202 of 314 images with train, so a VQA-RAD test evaluation would need image-disjoint fitting data |

## 2. Comparisons

- **Paired cluster bootstrap.** `paired_cluster_bootstrap(metric, groups, n_rep, seed)` resamples groups. The metric must recompute both methods on the same resampled claims, refitting any calibrator inside it, as the pilot did.
- **Risk–coverage curves and fixed coverage.** These exist in `evaluation/selective.py`; ties are handled as fractional expected risk.
- **Fixed budget.**
  - Compare two methods only if `budget_matched(cost_a, cost_b, tolerance)` holds in the pre-registered unit.
  - Recommended primary unit: **warm GPU wall-clock seconds per claim**, with calls, visual tokens and generated tokens as secondary units.
  - The pilot showed that equal calls is not equal compute.
- **Non-inferiority.**
  - `non_inferiority(ci95_high, protocol)` reads the margin from a protocol dict that must state `locked_before_data: true`. It refuses otherwise, so a margin cannot be chosen after the results are in.
  - The verdict is "non-inferior" only when the upper 95% bound of risk(new) − risk(reference) is below the margin.
- **Sensitivity analyses** to pre-register:
  - polarity-review exclusions;
  - organ or chest-only subgroups;
  - policy-aware calibration;
  - alternative budget units;
  - unparsed-answer handling;
  - quantized vs bf16 models.

  Each is reported separately from the primary result.

## 3. Sample size, from development data

**Basis.** The standard error of the paired difference in unsupported-among-kept at 70% kept was measured on development data:
- comparison: L1 vs mean(L1, L2) log-odds;
- claims: 164 dev claims in 84 case groups;
- bootstrap: 2,000 cluster-bootstrap replicates.

**SE = 0.021**, the same scale as the pilot's evaluation half (95% half-width about 0.04 at 182 claims).

Assuming SE scales as 1/√n with similar group sizes (`required_n`):

| Target | Claims needed |
|---|---|
| 95% CI half-width 0.04 | 179 |
| 95% CI half-width 0.03 | 318 |
| 95% CI half-width 0.02 | 716 |
| Non-inferiority, margin 0.05, 80% power, true difference 0 | 234 |
| Non-inferiority, margin 0.03, 80% power | 650 |
| Non-inferiority, margin 0.02, 80% power | 1,462 |

Claims are not questions. In VQA-RAD about 60% of usable questions became claims, so 700 claims need roughly 1,200 usable yes/no questions. That is more than VQA-RAD's whole train split provides (563).

## 4. Decisions for the researcher before freezing v2

1. Primary endpoint and coverage (pilot: unsupported among kept at 70% kept).
2. Primary budget unit, and its tolerance for "matched".
3. Superiority or non-inferiority. If non-inferiority, set the margin before data, e.g. 0.03 (~650 claims) or 0.05 (~234 claims).
4. The data source and its locked partitions (see PMC_VQA_FEASIBILITY.md: PMC-VQA has almost no yes/no abnormality questions).
5. Which arms are confirmatory and which are exploratory.
6. Multiplicity handling if more than one primary comparison is kept.

Nothing confirmatory has been run. No margin has been chosen.
