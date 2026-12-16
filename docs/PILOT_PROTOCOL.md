# Pilot protocol: unsupported abnormality claims (calibrated confidence vs. fixed second look vs. adaptive rechecking)

| Field | Value |
|---|---|
| Protocol version | 1.0.1 (1.0 + configuration-parsing fix, before any pilot run) |
| Frozen | 2026-12-16, before any model output on pilot data was produced |
| Machine-readable form | `configs/experiments/pilot_fp_abnormality_claims.yaml` |
| Status | **Exploratory pilot. Not confirmatory. No novelty claim.** |
| Principal researcher | Shayan Abrar |

The researcher's instruction (2026-12-16) defines this pilot: one error type (a model reports an abnormality the image does not support); independently labeled claims on a held-out set; compare calibrated confidence, a fixed second look and adaptive rechecking; measure the error rate among kept claims at the same fraction of claims kept and the same inference budget; no novelty claim until the comparison has been run.

This document fixes every analysis choice before the comparison is run. A change after the first pilot run will be recorded in the amendment log (section 14) with a new protocol version, and the earlier results will be kept and reported.

## 1. Question

**Primary.** On held-out claims, at 70% coverage (70% of claims kept), with the same budget of two inference calls per claim on average, is the error rate among kept claims lower with **adaptive rechecking** than with a **fixed second look**?

**Secondary.**
- (a) Compare each with **calibrated single-look confidence** (one call per claim).
- (b) Check whether adaptive rechecking beats a **random allocation** of the same rechecks, which isolates the value of choosing *which* claims to recheck.
- (c) Measure how much of the gain from rechecking **every** claim three times (three calls per claim) adaptive rechecking recovers.
- (d) Repeat the analysis at 50% and 90% coverage.
- (e) Repeat the analysis in the chest subgroup.

## 2. Error type

An **unsupported abnormality claim** occurs when the model asserts an abnormality and the reference answer does not support it.

The model asserts an abnormality when it answers a closed yes/no question with the answer that asserts an abnormal finding. The reference fails to support it when the reference answer is the normal answer. Examples:
- "yes" to *Is there a pneumothorax?* when the reference says "no".
- "no" to *Is the heart size normal?* when the reference says "yes".

Other error types are out of scope. They include missed findings (false negatives), wrong laterality or attributes of a presupposed lesion, technique questions, and device questions.

## 3. Data

### 3.1 Source and split

- The pilot uses **VQA-RAD** (Lau et al., 2018; CC0 1.0), official **TRAIN** split only. The official TEST split is never read by pilot code: a guard raises an error if a test item is present.
- Labels are the clinician-generated reference answers distributed with VQA-RAD. They are independent of the evaluated model. They are **not** per-claim radiologist adjudications, and this pilot adds no new annotation.
- Questions qualify if they are closed questions whose reference answer canonicalises to *yes* or *no*. All three organ groups are included (chest, abdomen, head) to give an adequate sample. The chest subgroup is a pre-specified, descriptive secondary analysis.

### 3.2 Question polarity rules

- `src/claim_extraction/abnormality_polarity.py`, rules version **2026-12-16.2**.
- The rules decide which answer asserts an abnormality using **only the question text**. They never see the reference answer or a model output. A unit test enforces that the classifier takes a single text argument.
- The rules were developed by reading question texts from the official train split, without answers and before any model run.
- Excluded categories: technique, modality, plane or contrast questions; devices and surgery; general-knowledge and history questions; identity or attribute questions about a lesion the question presupposes; counts and extent; normal-anatomy relations; unhandled negation; conflicting cues; visibility questions. Unclassified questions are dropped.
- Every decision is listed for researcher review in `docs/pilot/polarity_audit_vqa_rad_train.csv`, which contains question texts only.

### 3.3 Question pool

Counts below were computed before any model run, from `docs/pilot/question_pool_summary.json`.

| | Count |
|---|---|
| Train questions | 1,797 |
| Closed yes/no | 943 |
| Polarity "yes means abnormal" | 487 |
| Polarity "no means abnormal" | 76 |
| Excluded | 340 |
| Unclassified | 40 |
| **Usable** | **563** |

### 3.4 Partitions

- Questions are partitioned by **case group**: MedPix case URLs joined by union-find, so no image appears in two partitions. Assignment uses a seeded hash (seed 20261214), with fractions 0.5 for calibration and 0.5 for pilot_eval. A check confirms that zero case groups straddle the two partitions.
- **calibration:** 262 questions, 112 case groups. 124 chest, 79 abdomen, 59 head. The reference asserts the abnormality in 102 of them.
- **pilot_eval (held out):** 301 questions, 116 case groups. 143 chest, 77 abdomen, 81 head. The reference asserts the abnormality in 122 of them.
- Calibrators are fitted only on the calibration partition. All reported metrics come from pilot_eval.

Pool file: `data/manifests/pilot_fp_question_pool_vqa_rad.jsonl`. Its SHA-256 is recorded in `question_pool_summary.json` and in every run record.

## 4. Model

- **Qwen3-VL-2B-Instruct**, Hugging Face revision `89644892e4d85e24eaac8bacfd4f463576704203`, Apache-2.0, not gated.
- bf16 with SDPA attention, local inference only, Hugging Face Hub offline. Greedy decoding, `max_new_tokens` = 8.
- It is the only strong ungated candidate that runs unquantized within 8 GB of VRAM and exposes logits. The medical candidate, MedGemma 1.5 4B, is gated and is blocked pending authorization.
- **Contamination caveat:** Qwen3-VL's training data is not disclosed, so prior exposure to VQA-RAD cannot be ruled out. This affects absolute accuracy more than the paired comparison between methods, which all use the same model.

## 5. Looks

A *look* is one greedy forward pass of the same model with a pre-specified prompt and input resolution. Looks differ only in wording and resolution. Each look yields a generated answer and first-step log-probabilities for *yes* and *no*, each aggregated (log-sum-exp) over the first-token ids of their surface forms (`yes`, `Yes`, `YES`, and versions with a leading space).

| Look | Prompt | Image |
|---|---|---|
| L1 | `{question}` / `Answer with one word: yes or no.` | longest side capped at 768 px, never upsampled |
| L2 | `Look carefully at the image before answering.` / `Question: {question}` / `Reply with only 'yes' or 'no'.` | longest side exactly 1024 px (upsampled if needed) |
| L3 | `You are reviewing a radiology image.` / `{question}` / `Respond with yes or no only.` | longest side exactly 512 px |

Measured on this model, one visual token covers 32×32 px. A square image therefore gives 576 tokens at 768 px, 1,024 tokens at 1024 px and 256 tokens at 512 px. In the pool, 96 of 229 images have a longest side of 768 px or less, so for them L1 sees the native resolution.

**Scope note.** A look re-queries the same model. This pilot therefore measures the value of re-asking one model, not the value of an independent verifier. An independent visual verifier is baseline B3 in the project plan and is not part of this pilot.

## 6. Claims and per-look scores

- **Claim.** A usable question becomes a claim when L1's generated answer, canonicalised, equals the polarity's abnormal answer. L2 and L3 run for every claim and only for claims.
  - If L1's answer is not yes/no, no claim is produced; these cases are counted.
  - Disagreements between L1's text and the sign of its log-odds are counted.
- **Per-look score.** z = log p(abnormal answer) − log p(normal answer) at the first generated step. This is the log-odds that the model asserts the abnormality, restricted to yes/no.
- **Label.** *supported* when the reference equals the abnormal answer. Otherwise the claim is *unsupported*, which counts as the error.

## 7. Methods

Each method outputs an estimated probability that a claim is supported. Claims are kept in descending order of that probability.

| Id | Master-plan mapping | Calls per claim | Score |
|---|---|---|---|
| B0_unfiltered | B0 (unverified VLM) | 1 | Constant (the calibration base rate), so no selection happens |
| A_calibrated_confidence | B1 (token probability, calibrated) | 1 | P1(z1) |
| B_fixed_second_look | none | 2 | P2(mean(z1, z2)) for every claim |
| C_adaptive_recheck | none | n + 2⌊n/2⌋ calls in total, at most 2 per claim | See below |
| R_random_recheck (control) | none | same as C | As C, but the rechecked claims are chosen at random. Metrics are averaged over 1,000 allocations |
| F_full_recheck (reference) | none | 3 | P3(mean(z1, z2, z3)) for every claim |

**How C_adaptive_recheck scores claims.**
1. Every claim gets L1 and s1 = P1(z1).
2. The ⌊n/2⌋ claims with the highest binary entropy of s1 are rechecked with L2 and L3. Ties are broken by the SHA-256 of the item id.
3. Rechecked claims are scored P3(mean(z1, z2, z3)). The others keep s1.

**Calibrators.**
- P0, P1, P2 and P3 are Platt scaling maps (Platt, 1999), fitted with Newton–Raphson on smoothed targets t+ = (N+ + 1)/(N+ + 2) and t− = 1/(N− + 2). They are fitted on **calibration-partition claims only**. Averaging logits pools the looks by the geometric mean of their odds.
- Platt maps are monotone. For A, B and F, calibration therefore changes probability quality (ECE, Brier) but not the ranking, and so not selective risk.
- For C and R, calibration also affects the ranking, because the method merges scores from two maps.

**Budget matching.** Selection is relative to the pool of evaluated claims: exactly ⌊n/2⌋ claims are rechecked. C's budget is therefore exactly n + 2⌊n/2⌋ calls, never more than B's 2n. A deployed version would use a fixed entropy threshold and so match the budget only approximately. This is a known difference and is reported.

**Offline evaluation.** Looks are deterministic (greedy decoding), so all needed looks are run once and each method is evaluated from the looks it would have requested. Costs (calls, prompt and generated tokens, measured latency, peak GPU memory) are summed over those looks only.

**Pre-specified sensitivity analysis: C_adaptive_recheck_policy_aware.** Identical to C, except that P1 and P3 are refitted on the calibration claims that the policy keeps and rechecks, respectively.

## 8. Outcomes

- **Primary:** selective risk at 70% coverage, meaning the expected fraction of unsupported claims among the 0.7·n claims with the highest scores.
  - If 0.7·n is not an integer, the boundary claim is included fractionally.
  - Tied scores contribute their expected error under random tie-breaking.
- **Secondary:**
  - selective risk at 50% and 90% coverage
  - AURC (mean selective risk over coverages k/n)
  - AUROC (supported vs. unsupported)
  - ECE (10 equal-width bins)
  - Brier score
- **Cost:**
  - calls per claim
  - prompt and generated tokens per claim
  - measured latency per claim, both for the generate call and end-to-end
  - peak GPU memory
- **Diagnostics:**
  - claim counts and L1 parse failures
  - how often L2 and L3 flip L1's answer
  - pairwise sign agreement and Pearson correlation of z between looks

## 9. Statistical analysis

- **Cluster bootstrap** over case groups, 2,000 replicates, seed 20261216.
  - Calibration and pilot_eval case groups are resampled independently, with replacement.
  - The calibrators are **refitted** in every replicate, so the intervals include calibration-fit variability.
  - The adaptive allocation is recomputed within each replicate.
  - The random control uses 100 allocations per replicate.
- Intervals are 95% percentile intervals for every metric and for these **paired differences**:
  - C − B (primary)
  - C − A
  - B − A
  - C − R
  - F − C
  - C(policy-aware) − B (sensitivity)
- **Decision rule.** The pilot is exploratory. A difference is described as favouring one method only when its 95% CI excludes 0; otherwise it is reported as *inconclusive*. No p-values are computed and no multiplicity adjustment is made. Every pre-specified comparison is reported, whatever its direction.
- **Chest subgroup.** Pilot_eval claims on chest images are scored with calibrators fitted on all calibration claims. The subgroup is descriptive only.
- **Expected precision.** This is a rough a-priori expectation, not a power calculation. Around 100–170 held-out claims are expected, depending on how often the model asserts abnormalities. At that size, differences in selective risk smaller than roughly 5–10 percentage points will probably not be distinguishable from zero. **An inconclusive result is the most likely outcome and will be reported as such.**

## 10. Interpretation

- A favourable primary result would justify, at most, a confirmatory study:
  - pre-registered
  - on independent data, for example credentialed chest X-ray data once access is authorized
  - with an independent verifier as an additional arm

  It would **not** support a novelty claim.
- An unfavourable or inconclusive result is reported in full and kept in the experiment registry.
- The pilot cannot speak to clinical use. The model is a general-domain 2B VLM, the labels are dataset reference answers, and the claims are question-derived, not free-text report findings.

## 11. Pipeline test (not part of the pilot)

The SLAKE pipeline test (Liu et al., 2021) is a plumbing check that exercises the same code end to end on 24 questions:
- SLAKE pinned to revision `a9083ce6c34ac3ffb17671a605962924d8a8f9e9` at https://huggingface.co/datasets/BoKelvin/SLAKE
- English, X-ray, official train split
- usable polarity

It runs with `phase=debug`, and its outputs are stamped *PIPELINE TEST – NOT EVIDENCE*. Partitions alternate by id and do not enforce image grouping. **No SLAKE number is a result.**

## 12. Governance

- Public data only: VQA-RAD is CC0 and SLAKE is CC BY 4.0.
- Inference is local, with no hosted APIs, and telemetry is disabled.
- Model outputs per item are stored under `experiments/runs/` and are git-ignored. Reports contain aggregate numbers only.
- No restricted dataset is touched.

## 13. Reproduction

```bash
.venv/Scripts/python.exe scripts/build_pilot_claims.py      # pools, partitions, polarity audit
.venv/Scripts/python.exe scripts/run_baseline.py --pool slake_pipeline_test
.venv/Scripts/python.exe scripts/run_baseline.py --pool vqa_rad
.venv/Scripts/python.exe scripts/evaluate.py --run <experiment_id>
.venv/Scripts/python.exe scripts/generate_figures.py --run <experiment_id>
```

## 14. Amendment log

| Version | Date | Change | Reason | Runs affected |
|---|---|---|---|---|
| 1.0 | 2026-12-16 | Initial frozen version | none | none |
| 1.0.1 | 2026-12-16 | Quoted `"yes"` in `model.candidate_answers` and `data.question_filter.reference_answer_in` of the YAML config. Unquoted `yes` is parsed by YAML 1.1 as boolean `true`. A type check now stops the runner before loading the model | Found by the SLAKE pipeline test: all 24 items failed with `AttributeError` (run `20261216T035247Z_..._slake_pipeline_test_6ae35a`, kept in the registry as `partial`) | None: no VQA-RAD pilot run had started; the analysis design is unchanged |

## References

- Lau JJ, Gayen S, Ben Abacha A, Demner-Fushman D. A dataset of clinically generated visual questions and answers about radiology images. *Sci Data* 2018;5:180251. doi:10.1038/sdata.2018.251
- Liu B, Zhan L-M, Xu L, Ma L, Yang Y, Wu X-M. SLAKE: A semantically-labeled knowledge-enhanced dataset for medical visual question answering. *Proc IEEE ISBI* 2021:1650–1654. doi:10.1109/ISBI48211.2021.9434010
- Platt JC. Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In: *Advances in Large Margin Classifiers*. MIT Press; 1999.
- Geifman Y, El-Yaniv R. Selective classification for deep neural networks. *NeurIPS* 2017.
- Guo C, Pleiss G, Sun Y, Weinberger KQ. On calibration of modern neural networks. *ICML* 2017.
- Related work, not reproduced here: Wienholt P, et al. Hallucination filtering in radiology vision-language models using discrete semantic entropy. *Eur Radiol* 2026;36(7):6107–6118. doi:10.1007/s00330-026-12384-z. This is the closest published selective-filtering approach. It uses sampling-based semantic entropy, which is baseline B2 in the project plan.
