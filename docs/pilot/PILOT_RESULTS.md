# Pilot results: unsupported abnormality claims (protocol v1.0.1)

> **EXPLORATORY PILOT.** Not confirmatory. One small model, one dataset, one
> narrow error type. No novelty claim is made, and these results do not
> support one.

| Item | Value |
|---|---|
| Run | `20261216T035443Z_pilot_fp_abnormality_claims__vqa_rad_41d492` (status: completed, 0 failed items) |
| Protocol | [docs/PILOT_PROTOCOL.md](../PILOT_PROTOCOL.md), v1.0.1, frozen 2026-12-16, before any pilot inference |
| Config | [configs/experiments/pilot_fp_abnormality_claims.yaml](../../configs/experiments/pilot_fp_abnormality_claims.yaml), sha256 `4c9e5909…` |
| Question pool | `data/manifests/pilot_fp_question_pool_vqa_rad.jsonl`, sha256 `95ec56c5…`; polarity rules 2026-12-16.2 |
| Model | Qwen3-VL-2B-Instruct @ `89644892e4d8…` (bf16, SDPA, greedy, local, offline) |
| Evaluation | 2,000 case-group bootstrap replicates; calibrators refitted per replicate; 0 replicates skipped |
| Outputs | `results/pilot/<run>/` (summary.json, metrics.csv, differences.csv, risk_coverage.csv, reliability.csv); figures in `figures/pilot/<run>/` |

## 1. Question and answer in one paragraph

The pilot asked whether **adaptive rechecking** keeps fewer unsupported abnormality
claims than **calibrated confidence** (1 call) or a **fixed second look** (2 calls).
All three keep the same fraction of claims, and the two recheck methods spend the
same number of model calls. **They did not differ detectably.** At the primary
operating point (70% of claims kept), adaptive rechecking kept 46.3% unsupported
claims and the fixed second look 45.5%. The difference was +0.008, 95% CI
[−0.037, +0.048]. Choosing which claims to recheck by uncertainty did no better
than choosing them at random (+0.005 [−0.032, +0.031]). Every pre-specified
comparison is **inconclusive** under the pre-specified rule: the 95% interval
includes 0 for every comparison.

## 2. What was measured

* **Error type.** The model says an abnormality is present when the dataset's
  independent reference answer says it is not. Operationally: closed yes/no
  VQA-RAD questions whose wording fixes which answer means "abnormal" (rule-based,
  text only; audit in `docs/pilot/polarity_audit_vqa_rad_train.csv`).
* **Claims.** A claim exists when the first look (L1) answers the abnormal option.
  It is unsupported when the reference answer is the normal option.
* **Held-out set.** Official VQA-RAD **train** split only. It was partitioned by
  MedPix case group into a calibration half and a pilot-evaluation half; no case
  group straddles the two. The official test split was not touched.
* **Same fraction kept.** Every method ranks claims by its score and keeps the
  top 50%, 70% (primary) or 90%. Ties are resolved fractionally (exact expected
  risk under random tie-breaking).
* **Same budget.** B, C and R all use exactly 2.00 model calls per claim. C rechecks
  the most uncertain half of the claims with both extra looks (3 calls), and the
  other half gets 1 call.

| Stage | Calibration | Pilot evaluation |
|---|---|---|
| Usable questions (closed yes/no, polarity resolved) | 262 (112 case groups) | 301 (116 case groups) |
| L1 answered the normal option (no claim) | 98 | 119 |
| **Claims** | **164** (84 case groups) | **182** (92 case groups) |
| Unsupported claims | 81 (49.4%) | 90 (49.5%) |
| L1 text answer disagreed with its own logits | 4 | 2 |

The model claimed an abnormality on 182 of 301 held-out questions. Of the 122
questions whose reference answer is abnormal, it claimed 92 (75%). Of the 179
whose reference answer is normal, it claimed 90 (50%).

## 3. Results

Values are point estimate [95% percentile interval]. Risk = fraction of kept
claims that are unsupported (lower is better). AUROC: supported vs unsupported.

#### All organs (pre-specified primary population): 182 held-out claims, 92 case groups

| Method | Calls per claim | Risk @ 0.5 | **Risk @ 0.7 (primary)** | Risk @ 0.9 | AURC | AUROC | ECE | Brier |
|---|---|---|---|---|---|---|---|---|
| B0 keep all (reference) | 1.00 | 0.495 [0.391, 0.597] | 0.495 [0.391, 0.597] | 0.495 [0.391, 0.597] | 0.495 [0.391, 0.597] | 0.500 [0.500, 0.500] | 0.001 [0.003, 0.170] | 0.250 [0.243, 0.272] |
| A calibrated confidence | 1.00 | 0.451 [0.316, 0.587] | 0.474 [0.363, 0.598] | 0.475 [0.372, 0.588] | 0.369 [0.263, 0.498] | 0.604 [0.493, 0.695] | 0.094 [0.041, 0.204] | 0.237 [0.221, 0.270] |
| B fixed second look | 2.00 | 0.429 [0.291, 0.580] | 0.455 [0.346, 0.589] | 0.481 [0.380, 0.595] | 0.352 [0.247, 0.537] | 0.633 [0.444, 0.730] | 0.069 [0.037, 0.205] | 0.233 [0.216, 0.267] |
| C adaptive recheck | 2.00 | 0.429 [0.295, 0.581] | 0.463 [0.345, 0.589] | 0.475 [0.375, 0.591] | 0.362 [0.258, 0.496] | 0.622 [0.509, 0.721] | 0.068 [0.041, 0.202] | 0.235 [0.217, 0.269] |
| R random recheck (control) | 2.00 | 0.438 [0.304, 0.574] | 0.458 [0.353, 0.581] | 0.478 [0.380, 0.590] | 0.357 [0.257, 0.490] | 0.622 [0.503, 0.713] | 0.084 [0.045, 0.194] | 0.234 [0.217, 0.267] |
| F full recheck (reference) | 3.00 | 0.429 [0.289, 0.571] | 0.447 [0.330, 0.572] | 0.488 [0.383, 0.596] | 0.343 [0.242, 0.484] | 0.641 [0.511, 0.739] | 0.069 [0.039, 0.201] | 0.231 [0.213, 0.265] |
| C' policy-aware calibration (sensitivity) | 2.00 | 0.429 [0.289, 0.592] | 0.451 [0.339, 0.587] | 0.475 [0.376, 0.590] | 0.356 [0.257, 0.532] | 0.638 [0.456, 0.724] | 0.062 [0.040, 0.209] | 0.232 [0.215, 0.275] |

| Paired comparison (first minus second) | Risk @ 0.7 | 95% CI | AURC | 95% CI | Verdict |
|---|---|---|---|---|---|
| **C adaptive − B fixed second look (primary)** | **+0.008** | **[−0.037, +0.048]** | +0.010 | [−0.026, +0.033] | inconclusive |
| C adaptive − A calibrated confidence | −0.011 | [−0.057, +0.016] | −0.008 | [−0.025, +0.010] | inconclusive |
| B fixed second look − A calibrated confidence | −0.019 | [−0.059, +0.026] | −0.018 | [−0.040, +0.023] | inconclusive |
| C adaptive − R random allocation | +0.005 | [−0.032, +0.031] | +0.004 | [−0.020, +0.019] | inconclusive |
| F full recheck − C adaptive | −0.016 | [−0.056, +0.011] | −0.018 | [−0.041, +0.005] | inconclusive |
| C' policy-aware − B fixed second look | −0.005 | [−0.075, +0.078] | +0.005 | [−0.051, +0.127] | inconclusive |

#### Chest subgroup (secondary): 82 held-out claims, 39 case groups

The calibrators are the all-organ ones. The chest subgroup's base rate (62%
unsupported) is higher than the calibration base rate (49%), so calibration
is worse here by construction.

| Method | Risk @ 0.7 | AURC | AUROC |
|---|---|---|---|
| B0 keep all | 0.622 [0.475, 0.762] | 0.622 [0.475, 0.762] | 0.500 |
| A calibrated confidence | 0.617 [0.442, 0.779] | 0.455 [0.289, 0.657] | 0.640 [0.478, 0.781] |
| B fixed second look | 0.610 [0.418, 0.776] | 0.441 [0.274, 0.673] | 0.666 [0.385, 0.804] |
| C adaptive recheck | 0.592 [0.425, 0.773] | 0.450 [0.284, 0.659] | 0.657 [0.483, 0.798] |
| R random recheck | 0.595 [0.423, 0.758] | 0.445 [0.280, 0.660] | 0.662 [0.485, 0.794] |
| F full recheck | 0.592 [0.411, 0.757] | 0.430 [0.268, 0.660] | 0.686 [0.485, 0.815] |

All six chest comparisons are inconclusive; for C − B at 0.7: −0.017 [−0.054, +0.060].

#### Inference cost per claim (all organs; RTX 5060 Laptop GPU, 8 GB)

| Method | Model calls | Prompt tokens | Generated tokens | Generate latency (s) | End-to-end latency (s) | Peak GPU memory (MB) |
|---|---|---|---|---|---|---|
| A calibrated confidence | 1.00 | 417 | 2.0 | 0.215 | 0.233 | 4231 |
| B fixed second look | 2.00 | 1317 | 4.0 | 0.616 | 0.664 | 4327 |
| C adaptive recheck | 2.00 | 998 | 4.0 | 0.495 | 0.534 | 4327 |
| R random recheck | 2.00 | 992 | 4.0 | 0.493 | 0.531 | 4327 |
| F full recheck | 3.00 | 1566 | 6.0 | 0.770 | 0.830 | 4327 |

**Equal calls do not mean equal compute.** B's second look is L2, a 1,024 px image
(1,024 visual tokens) applied to every claim. C spends its extra calls on L2 plus L3
(512 px) for half the claims. B therefore used 32% more prompt tokens and 24% more
end-to-end latency than C at the same call budget. The pre-specified budget unit
was calls.

Figures: `figures/pilot/<run>/risk_coverage.png`, `differences.png`, `reliability.png`.

## 4. Interpretation

1. **Primary question: no detectable advantage for adaptive rechecking.** At 70%
   coverage and 2 calls per claim, C was 0.8 points worse than B (point estimate). The
   interval rules out a C advantage larger than about 3.7 points in this setting,
   but it cannot distinguish small differences either way.
2. **Uncertainty-guided allocation was no better than random allocation.** C − R ≈ 0
   at every coverage. With these looks and this model, choosing *which* claims to
   recheck by first-look entropy added nothing measurable.
3. **The underlying signal is weak.** Calibrated first-look confidence separates
   supported from unsupported claims only modestly (AUROC 0.60, interval includes
   0.5). Selection at 70% coverage lowers the unsupported fraction from 49.5% to
   roughly 45–47% for every method.
4. **The extra looks are largely redundant with the first.** Look-to-look
   correlation of the abnormality log-odds was 0.78–0.84. L2 and L3 reversed the
   claim on 32% and 30% of held-out claims, and those reversals carried little
   information about correctness.
5. **Rechecking everything (F, 3 calls) had the best point estimates** (AURC 0.343,
   AUROC 0.641), but F − C is inconclusive as well.

## 5. Limitations (read before citing any number)

* **Exploratory, single-run, small.** n = 182 held-out claims in 92 case groups.
  The 95% interval half-width for the primary difference is about 0.04.
* **Narrow proxy for hallucination.** "Abnormality claims" are answers to closed
  yes/no questions, not statements in free-text reports. The reference answers
  are VQA-RAD's clinician-written answers. Nobody adjudicated the model's claims
  against the image.
* **Polarity is rule-based** (question text only, audited by the agent, not yet
  by the researcher). Misclassified polarity would mislabel claims.
* **One model** (Qwen3-VL-2B, general-domain), **three hand-chosen looks**, greedy
  decoding. The results say nothing about stronger or medical models, or about
  looks that change the visual evidence (crops, localisation).
* **No patient identifiers in VQA-RAD.** Grouping uses MedPix case links, the
  finest available unit. Patient-level separation cannot be verified.
* **Pretraining contamination is possible.** VQA-RAD is public and widely
  used; whether Qwen3-VL saw it is unknown.
* **ECE intervals are unreliable.** ECE is non-negative and biased upward under
  resampling. For B0 the percentile interval even excludes the point estimate.
  Treat ECE intervals as descriptive only.
* **Budget unit.** Budgets are matched in calls, not tokens or latency (see the cost table).
* **The pilot-evaluation half has now been used.** Any method or look changed in
  response to these results must be evaluated on data not yet seen. Otherwise
  this half becomes a tuning set.

## 6. What this result allows and does not allow

* It **does not** support a novelty claim for adaptive rechecking, as configured here.
* It **does not** show that adaptive rechecking cannot work. It shows no detectable
  benefit with this model, these looks and this sample size.
* It **does** show that the end-to-end pipeline produces held-out,
  budget-matched, coverage-matched comparisons with uncertainty estimates.
  Changing the model, the looks or the data is a configuration change.

Decisions this raises for the researcher are listed in
[docs/handoff/RESEARCH_HANDOFF.md](../handoff/RESEARCH_HANDOFF.md#decisions-needing-approval).

## 7. Reproduce

```bash
.venv/Scripts/python.exe scripts/build_pilot_claims.py            # question pool + polarity audit (deterministic)
.venv/Scripts/python.exe scripts/run_baseline.py --pool vqa_rad    # ~6 min on an 8 GB laptop GPU
.venv/Scripts/python.exe scripts/evaluate.py --run <experiment_id> # ~3 min (2,000 bootstrap replicates)
.venv/Scripts/python.exe scripts/generate_figures.py --run <experiment_id>
```
