# Research handoff v4: Sprint 4 (direct-model comparison and cascade feasibility)

> **Clarification, 2026-12-23 (Sprint 5).** "SLAKE" in this document means the 550 closed yes/no abnormality questions used here, 9% of the 5,972 English training and validation questions. The no-image result holds for that subset. It does not show that SLAKE as a whole is visually uninformative. Likewise, the 4B's added value as a Sprint 3 verifier became inconclusive under the no-image control; it was not disproved. The text and numbers below are unchanged.

**Date:** 2026-12-22. **From:** Claude Code. **To:** Shayan Abrar.

**Exploratory.** Every question was reused from earlier sprints. No official test data and no restricted data were read, no confirmatory experiment was run, and Protocol V2 is a draft.

## 1. The answer: **STOP/PIVOT**

**Can adaptive escalation from the 2B to the 4B beat using the 4B directly? No, not here.** The decision rule was committed before any result (`d3430c1`).

| Policy, both datasets pooled (812 questions) | GPU time per question | Errors among the 70% answered |
|---|---|---|
| **4B alone, calibrated** | 0.357 s | **16.4%** |
| Coin flip between the models | 0.304 s | 18.0% |
| Escalate a random 30% | 0.304 s | 19.4% |
| **Cascade: escalate the least confident 30%** | 0.304 s | **20.2%** |
| 2B alone, calibrated | 0.197 s | 21.1% |

- **Against the 4B alone:** 3.8 [0.7, 6.7] points more errors, for 15% less compute.
- **Against random escalation:** no distinguishable difference (+0.8 [−0.6, 2.1]).
- **It matches the 4B only from 60% escalation**, where it costs more than the 4B itself.
- **Six other settings give the same verdict.**

## 2. The finding that matters more

**SLAKE's answers can largely be predicted without the image.** Knowing only the question type, body region and image size gives 8.2% errors there. The calibrated 4B makes 13.8% and the 2B 18.7%. VQA-RAD does need the image (39.0% blind, 20.6% with the 4B), but only 262 of its questions are available.

**This corrects Sprint 3.** The 4B's reported value as a verifier mostly disappears once question type is accounted for: from 0.090 to 0.020 [−0.006, 0.046] on exploration, and from 0.094 to 0.025 [−0.002, 0.048] on replication. Three Sprint 3 documents now carry a dated correction.

## 3. What was done

| Task | Result | Details |
|---|---|---|
| 1. Repository security | Files and full history are clean. **The repository is public, so the push waited for your decision** (now made, §6) | §5 |
| 2, 4. Direct comparison and reliability | All 8 methods scored on the same questions, plus a no-image control | DIRECT_MODEL_COMPARISON.md |
| 3. Hardware | Both models fit on the GPU together. Break-even is 45% escalation at best, 38% with one model swap per 1,000 questions | HARDWARE_FEASIBILITY.md |
| 5. Frontier | The cascade never offers a cheaper route to the 4B's reliability | RELIABILITY_COST_FRONTIER.md |
| Errors | Pooled, escalation spoils as many answers as it corrects | ERROR_ANALYSIS.md |
| 6. Fresh data | Adapter, balanced question builder, patient partitions, image lists, size estimates and DICOM reading, all tested on artificial data | DATA_ACQUISITION_PLAN.md |
| 7. Protocol V2 | Draft with two designs, sample sizes and open decisions. No margin was chosen | PROTOCOL_V2_DRAFT.md |
| 8. Decision gate | STOP/PIVOT | SCIENTIFIC_DECISION_GATE.md |

Aggregate results are in `results/sprint4/` and figures in `figures/sprint4/`.

**To reproduce:**

```bash
.venv/Scripts/python.exe scripts/benchmark_sprint4.py --mode resident --timing-only   # GPU; also: load, switch, batch
.venv/Scripts/python.exe scripts/analyze_sprint4.py                                   # about 3 minutes, CPU
.venv/Scripts/python.exe scripts/recheck_sprint3_gate.py
.venv/Scripts/python.exe scripts/generate_sprint4_figures.py
```

## 4. Other negative findings

- **A second 2B look at 1024 px does not help.** It costs more than a 4B call.
- **Learned routing looked good, then did not.** Its lead came from inputs the other policies lacked.
- **The cascade makes slow answers slower:** 0.74 s against 0.49 s at the 95th percentile.
- **Verification flatters the 4B.** It cuts unsupported claims from 27% to 9%, but discards 30% of the correct claims.
- **The idea is not new.** Two medical-imaging papers from October 2026 already study it.

## 5. Repository security

- **Checked:** all 8 commits then in the history, every tracked file, and the largest objects.
- **Found:** no credentials, personal data, model weights, restricted data or medical images. The only token-like string is a fake one in a privacy test.
- **Dataset licences:** tracked dataset text is VQA-RAD questions (CC0). SLAKE and PMC-VQA appear only as identifiers and counts.
- **No software licence file exists.** For a public repository that means others may read the code but have no permission to reuse it.
- **Visibility: PUBLIC.** The brief asks for a push when the work is done, and also says to push nothing until you confirm the repository should be private. Both cannot be followed while it is public, so the Sprint 4 commits were held locally until you decided (§6).

## 6. Decisions for you

1. **Repository:** make it private and push, or push while it stays public. *Resolved 2026-12-23:* the researcher chose to push while it stays public, and the two Sprint 4 commits were pushed.
2. **Direction:** accept the stop, and choose Design B (recommended), Design A, or neither.
3. **If Design B:** the margin or smallest gap that matters, the coverage (70% proposed), and the VinDr-CXR download (above 2 GB).
4. **PhysioNet, after credentialing:** sign the agreements. The steps are in DATA_ACQUISITION_PLAN.md §4.
5. **Polarity review sheet**, still open from Sprint 2.

## 7. Limits

- Small and reused data; labels are dataset reference answers; patients are unknown in both datasets.
- Intervals do not include refitting, so they are somewhat optimistic.
- One laptop, one model family with undisclosed training data, and one uncertainty signal.
- The no-image control and two of the sensitivity checks were added after the main result was seen. They are marked as such.
