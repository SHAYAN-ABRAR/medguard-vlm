# Polarity-rule audit

Rules version `2026-12-16.2` (`src/claim_extraction/abnormality_polarity.py`). The rules read only the question text and decide which answer asserts an abnormality. Questions where neither answer clearly does are excluded or left unclassified, and are not used.

## What the rules produced (VQA-RAD train split; unique normalized questions)

| Rule outcome | Unique questions | Used in pilot |
|---|---|---|
| `yes_is_abnormal` (finding lexicon, e.g. "is there a pneumothorax") | 413 | yes |
| `no_is_abnormal` (normality, explicit negation, e.g. "are the lungs clear") | 62 | yes |
| excluded: presupposed attribute 89, technique 64, normality without a finding 59, visibility 55, general knowledge 36, identity question 30, modality or view 22, device or surgery 8, normal anatomy or trauma history 5, visibility with normality 3 | 314 | no |
| unclassified: no rule matched | 37 | no |

Source: `docs/pilot/polarity_audit_vqa_rad_train.csv` (826 rows; CC0 question text).

## Agent audit (2026-12-16)

The agent covered 181 of the 475 used question patterns (38%):

| Checked | Patterns | Clear misclassification |
|---|---|---|
| All `no_is_abnormal` | 62 | 0 |
| `yes_is_abnormal` with location, laterality, comparison or attribute wording ("left", "enlarged", "larger than", "in the right lobe") | 67 | 0 |
| `yes_is_abnormal` containing negation or normality words ("normal", "free", "no") | 7 | 0. "Free air" and "larger than normal" are correctly abnormal |
| A seeded random sample (seed 20261216) of the remaining `yes_is_abnormal` | 45 | 0 |

**Debatable items, recorded but not changed:**
- **"is there evidence of calcification":** calcification can be physiological (pineal gland, choroid plexus).
- **"is the air under the left hemidiaphragm pathologic":** this presupposes air, which can be a normal gastric bubble.
- **Location-specific questions** (e.g. "is there a fracture of the left humerus"): "no" means normal *at that location*, not normal overall.

The unclassified questions (e.g. "is there fluid in the anterior abdominal wall") were left out conservatively. Leaving them out shrinks the sample but cannot mislabel claims.

**Limit.** 294 used patterns were not examined individually, and the agent is not a radiologist. This audit does not replace your review.

## Researcher review interface

`docs/pilot/polarity_review_sheet.csv` holds 162 questions:
- all 62 `no_is_abnormal`;
- a seeded sample of 60 `yes_is_abnormal`, 25 excluded and 15 unclassified.

The rows are shuffled so strata are not grouped together. Only CC0 VQA-RAD question text and rule fields are included; no images, answers, partitions or model outputs.

1. Open the sheet in a spreadsheet. In `reviewer_polarity`, enter `yes_is_abnormal`, `no_is_abnormal` or `exclude`. Notes are optional.
2. Run `.venv/Scripts/python.exe scripts/polarity_review.py summarize`. It reports:
   - disagreement per stratum, with Wilson 95% intervals;
   - the IDs of used questions you disagree with.
3. If any used question is disagreed with, the pilot is **not** changed. A re-analysis excluding those questions can be run and reported separately as a sensitivity analysis.

Tests: `tests/test_polarity_review.py` (deterministic export; agreement counting; invalid verdicts refused).
