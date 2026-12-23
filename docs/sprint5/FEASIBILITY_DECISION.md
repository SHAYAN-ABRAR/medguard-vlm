# Feasibility decision (Sprint 5, task 8)

**Date:** 2026-12-23. **For:** the principal researcher's decision.

## Recommendation: **HOLD**

The question is still open and worth asking, and the tools to ask it are ready. The study cannot start yet: there is no access to the data, nobody knows how many usable pairs exist, and no radiologist is on board. **Do not request an experimental sprint until the conditions in §2 are met.**

This is not a STOP, because nothing found so far rules the study out. It is not a GO, because two of the five conditions are unmet, and only you can meet them.

## 1. The gate

| Condition from the brief | State | Evidence |
|---|---|---|
| A defensible contribution next to the closest prior work | **Partly met** | No medical paper we read compares what a confidence threshold keeps with what it rejects, by dependence on the image. All the ingredients are published, so this is an evaluation result and not a new method. **The design answers a narrower question than the brief asks:** whether confidence prefers findings the model can read, not whether it prefers films it has read (PROTOCOL_V3_DRAFT.md §3). Two small models are a weak point (RELATED_WORK_NOVELTY_MATRIX.md) |
| Enough fresh data | **Not met** | VinDr-CXR and MIMIC are BLOCKED_PENDING_AUTHORIZATION. The number of films with unanimous labels is unknown |
| Sound labels and matching | **Drafted, not reviewed** | Rules are written, coded and tested on artificial films. No radiologist has seen them (MATCHED_PAIR_PROTOCOL.md) |
| Feasible size and cost | **Met on paper** for five points, with a condition | 389 evaluation pairs, 29 GB of films, one to two hours of GPU time for both models. Three points does not fit: 1,079 pairs and 53 GB. **The condition:** the model has to read some findings much better than others, or the endpoint cannot move by five points (SAMPLE_SIZE_ANALYSIS.md §5) |
| Access to clinical review | **Not met** | No radiologist or clinician is named |

## 2. What lifts the hold

All of these:

1. **PhysioNet credentialing** and the signed VinDr-CXR agreement.
2. **A named radiologist** who reviews the six findings, the question wording and the eligibility rules.
3. **The count from the label file alone** shows at least 389 evaluation pairs. This takes minutes and no large download.
4. **Your decision on the question and the primary endpoint** (PROTOCOL_V3_DRAFT.md §9). The endpoint in the brief cannot answer the research question by itself, and the recommended one answers it for findings, not for single films.
5. **A fresh literature search** finds that the comparison is still unpublished.

Then the next sprint would be small: download the approved films, lock the pools, run calibration and development. The evaluation pool stays closed until Phase C approval.

## 3. What turns it into a STOP

- **Someone publishes the comparison.** The authors of arXiv:2606.17710 already have the code and the data for it.
- **Fewer than 98 evaluation pairs exist.** That is the number needed for a ten-point difference. Between 98 and 389, only a large difference could be found, and you would have to decide whether that is worth doing.
- **No access or no radiologist by a date you set.** We suggest 31 March 2027, because the field is moving quickly.

## 4. If PhysioNet access does not come

One open alternative was found by reading public pages. Nothing was downloaded, and **we do not recommend switching to it now**.

| | NIH ChestX-ray14 with Google's expert labels |
|---|---|
| Labels | Explicit yes or no from panels of three radiologists, for pneumothorax, nodule or mass, airspace opacity and fracture |
| Films | 4,374: 2,412 from the training/validation part and 1,962 from the test part |
| Patients | 1,695, by a published audit |
| Access | NIH asks only for attribution when the images are used. The label file must be requested through a Google form, and we found no separate licence for it |
| **Too small for the five-point plan** | That plan uses 1,798 films from different patients, more than both parts together hold. It might carry a ten-point study, or a rehearsal on real films |
| Contamination | Cannot be excluded. The images have been public since 2017 |

A larger set exists for one finding only: the RSNA pneumonia challenge has 30,000 NIH films, of which only 4,527 were read by three readers. Its terms were not checked.

**Sources:** [Google's dataset page](https://docs.cloud.google.com/healthcare-api/docs/resources/public-datasets/nih-chest), [Google's announcement](https://research.google/blog/developing-deep-learning-models-for-chest-x-rays-with-adjudicated-image-labels/), [the audit](https://www.mdpi.com/2813-8759/3/2/35), [the RSNA paper](https://doi.org/10.1148/ryai.2019180041).

## 5. What can be done during the hold

- Apply for PhysioNet credentialing, and approach a radiologist.
- Read the two papers whose full text refused automated access: CARE-MVLM and Madarapu et al.
- Decide the points in PROTOCOL_V3_DRAFT.md §9.
- Finish the polarity review sheet, open since Sprint 2.

**What should not be done:** more analysis of VQA-RAD or SLAKE. Both are used up.
