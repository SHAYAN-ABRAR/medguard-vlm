# Dataset readiness report (Sprint 3, task 9)

Aggregate information only. No restricted data was accessed.

## 1. Summary

| Dataset | Sprint 3 designation | Ready for | Not to be used for |
|---|---|---|---|
| VQA-RAD | Development: the pilot's calibration partition only | Exploratory development | Method development on the spent pilot evaluation half; the official test split before Phase C |
| SLAKE | **Development** (approved 2026-12-17): `slake_dev_a` (exploration) and `slake_dev_b` (one internal replication) | Exploratory development | Later presentation of either partition as independent confirmatory evaluation |
| PMC-VQA | Preserved locally; not the primary evaluation dataset | Nothing further without a specific scientific reason | Primary evaluation of the current research question |
| PhysioNet datasets | **BLOCKED_PENDING_AUTHORIZATION** | Metadata-only planning (§5) | Any download or processing before credentialing and each dataset's agreement |

## 2. VQA-RAD

- **Development data.** The pilot's calibration partition: 262 closed questions from the official train split; 164 claims by the primary model.
- **Guards.** `scripts/run_sprint3_evidence.py` refuses the spent `pilot_eval` partition and any official test item. The official test split is untouched.
- **Future held-out evaluation.** 202 of VQA-RAD's 314 images occur in both the official train and test splits (72 of 104 chest images), identified by SHA-256 and by case group. Every development and calibration fit has used train-split images, so a held-out evaluation must **exclude test questions on those 202 images**, or report the overlap as a limitation. Sprint 2 also found two unreviewed near-duplicate candidate pairs between VQA-RAD images and PMC-VQA figures.
- **Labels.** Written by clinicians (Lau et al. 2018). They are independent of the evaluated models, but they are not adjudications of model claims.

## 3. SLAKE

| Check | Result |
|---|---|
| Licence | CC BY 4.0, declared on the authors' Hugging Face card (`BoKelvin/SLAKE`, verified 2026-12-14). The official page states no licence. Images derive from the Medical Segmentation Decathlon, NIH ChestX-ray8 and CHAOS, whose terms were not reviewed separately. Attribution required. Images and questions stay local; the repository holds identifiers and aggregates only |
| Contamination | Qwen3-VL's training data are undisclosed: unknown. MedGemma and CheXOne trained on SLAKE and are not used. BiomedCLIP's PMC-15M overlap with SLAKE images is unknown. Sprint 2 found 0 identical and 0 near-duplicate images between SLAKE and PMC-VQA |
| Language and splits | English questions from the official **train and validation** splits only; the official test split is never read (`assert_no_official_test`) |
| Polarity coverage | The frozen pilot rules (2026-12-16.2) classify 549 of 555 closed "Abnormality" questions. The 6 misses are double negatives ("Is the X unhealthy?"). Organ-presence and knowledge questions are correctly left unclassified. **No rule change** |
| Grouping | No patient identifiers. 546 images were grouped by union-find over near-duplicate pairs (pHash ≤ 4 of 64 bits, the validator's threshold) into 437 groups: 39 groups have 2 or more images, the largest 10. This is a proxy for patient-level grouping, not a guarantee |
| Partitions | 550 usable questions, seed 20261217. `dev_a`: 284 questions, 166 groups, 172 images. `dev_b`: 266 questions, 152 groups, 155 images. **0 groups straddle partitions** |
| Composition | `dev_a`: 173 X-ray, 64 MRI, 47 CT; 210 of 284 reference-abnormal (74%). `dev_b`: 167 X-ray, 53 MRI, 46 CT; 198 of 266 reference-abnormal |
| Lock | `data/manifests/sprint3_question_pool_slake_dev.jsonl`, SHA-256 `d499816266a2ca295dbd361f2fa2764b92499222b4e2c2deb9a847dc71a26c16`. The builder refuses to overwrite it. Summary: `docs/sprint3/slake_dev_pool_summary.json` |
| Future held-out evaluation | The official test split shares 168 images with train or validation (142 with train, 26 with validation), and 197 near-duplicate candidate pairs cross splits. Any future SLAKE held-out set must exclude test images identical or near-identical to any development image |
| Labels | Annotated by the dataset's authors; not adjudications of model claims |

## 4. PMC-VQA

Not used in Sprint 3, as decided. The downloaded files stay on G: (about 43.7 GB with archives), unchanged. No further processing was run. Reasons it is unsuitable for the current question are in `docs/sprint2/PMC_VQA_FEASIBILITY.md`.

## 5. PhysioNet: metadata-only acquisition plan

**Status (researcher, 2026-12-17).**
- CITI "Data or Specimens Only Research" and "Conflicts of Interest" are completed, and the PhysioNet training status is valid.
- The credentialing application is submitted and awaiting approval. Restricted access is **not authorized**.
- Every dataset below stays **BLOCKED_PENDING_AUTHORIZATION**. Nothing was downloaded and nothing was attempted behind access control.

**Sources.**
- A research agent compiled these facts from public landing pages and the public PhysioNet API.
- I re-checked versions, publication dates and sizes against the per-project API (`/api/v1/project/published/<slug>/<version>/`) on 2026-12-17; all matched.
- Label-provenance details are as the landing pages state them, read by the agent. I did not re-read them.

**Terms common to all six:**
- PhysioNet Credentialed Health Data License 1.5.0 and the Credentialed Health Data Use Agreement 1.5.0.
- CITI "Data or Specimens Only Research" training.
- Each dataset is accessed under its own agreement.

| Dataset | Size (API: uncompressed / zip) | Labels relevant to "is abnormality X present?" | Source of the labels | Patient IDs |
|---|---|---|---|---|
| MIMIC-CXR-JPG 2.1.0 (2024-03-12) | 612.4 GB / 608.9 GB | CheXpert and NegBio labels from the reports (14 findings, coded 1/0/−1/blank). A labelled test file is described as "human annotations derived from a single radiologist" on the test **reports** | Report text | subject_id, study_id, dicom_id |
| Chest ImaGenome 1.0.0 (2021-07-13) | 6.4 GB / 1.55 GB | Silver: NLP scene graphs over 29 anatomical objects. Gold: 500 patients; MD annotators validated against **report sentences** and checked boxes on 1,000 images | Report text | MIMIC patient, study and image IDs |
| ReXVal 1.0.0 (2023-06-20) | 0.46 MB / 0.1 MB | 6 radiologists counted errors, including "false prediction of finding", in 4 candidate reports for each of 50 MIMIC-CXR test studies | Radiologists, **text only**; no image labels | study_id |
| VinDr-CXR 1.0.0 (2021-06-22) | 206.0 GB / 151.6 GB | 22 local labels with boxes plus 6 global labels, including "No finding". Training images had 3 radiologists each; test labels are a 5-radiologist consensus | **Radiologists reading the images** | Removed; no patient-level split possible |
| MedVH 1.0.1 (2025-12-10) | 1.48 GB / 1.47 GB | Hallucination benchmark. Its "Abnormality Detection" yes/no items come from Medical-Diff-VQA, which extracted them from reports with rules. Other tasks sample VQA-RAD, SLAKE and PMC-VQA | Inherited rule-based extraction; no radiologist check stated | MedVH-internal only |
| MIMIC-Ext-MIMIC-CXR-VQA 1.0.0 (2024-07-19) | 351 MB / 28.4 MB (no images) | 48 templates, including "Is there ${attribute}?". Test set: 13,793 pairs on 500 images, built on Chest ImaGenome **gold** labels; train and validation use silver labels | Report text, through Chest ImaGenome | subject, study and image IDs |

**Recommended minimal acquisition order** (after credentialing and each dataset's agreement):
1. **ReXVal** (0.1 MB). Radiologists' error taxonomy for false findings. It has no image labels.
2. **MIMIC-Ext-MIMIC-CXR-VQA** (28 MB), plus only its ~500 test-image JPGs from MIMIC-CXR-JPG (their size is not stated).
   - These are ready-made yes/no presence questions, the closest match to the current claim type.
   - The labels are grounded in reports, not in reading the images.
3. **VinDr-CXR** annotations and test split: 3,000 images with a 5-radiologist consensus.
   - This is the **only** listed source of presence/absence labels from radiologists reading the images, so it is the strongest independent reference for "the image does not support the claim".
   - It is probably above the 2 GB approval threshold (UNVERIFIED).
4. **Chest ImaGenome** only if boxes are needed.
5. **MedVH** last. It may contain VQA-RAD **test** items, a split this project protects (UNVERIFIED).

**Discrepancies with `configs/datasets/*.yaml`.** To be corrected once the files can be inspected. The sizes in all five YAML files match the API.
- `mimic_cxr_jpg.yaml`:
  - Its "patient-level" split is not stated on the page (UNVERIFIED).
  - It omits that the test labels are one radiologist reading reports.
- `chest_imagenome.yaml`:
  - `images_to_avoid.csv` covers 1,000 patients.
  - The parents are MIMIC-CXR (DICOM), so whether the boxes line up with the JPGs is UNVERIFIED.
  - Pages disagree on the gold annotators ("all M.D.s" versus "four radiologists").
- `medvh.yaml`:
  - `depends_on` is empty, although the page lists Medical-Diff-VQA and lung-segment-mimic-cxr as parents.
  - Not every task has a baseline counterpart.
- MIMIC-Ext-MIMIC-CXR-VQA has no YAML file yet.
