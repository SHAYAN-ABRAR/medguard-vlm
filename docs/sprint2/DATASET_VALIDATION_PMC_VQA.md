# Dataset Validation Report

Generated: 2026-12-16T13:11:20+00:00 by `python scripts/validate_datasets.py`.

Aggregate, non-identifying results only. Status legend: PASS, WARN (needs attention / documented limitation), FAIL (violates an integrity requirement), NOT_APPLICABLE, LIMITATION.
Example identifiers are shown only for public datasets.

## Per-dataset checks

### pmc_vqa — all samples (228948)

| Check | Status | Count | Detail | Examples |
|---|---|---|---|---|
| schema_validity | PASS | 0 | all samples valid |  |
| duplicate_sample_ids | PASS | 0 | 228948 unique IDs over 228948 samples | 0 item(s) |
| missing_image_files | PASS | 0 | 149075 distinct referenced images | 0 item(s) |
| corrupted_images | PASS | 0 | 149075 images fully decoded | 0 item(s) |
| exact_duplicate_images_sha256 | WARN | 11 | 11 groups / 22 files with identical bytes under different paths | 11 item(s): images/PMC3590970_f5.jpg/images/PMC3590972_f5.jpg, images/PMC4042138_F5.jpg/images/PMC4042138_F6.jpg, images/PMC4121386_F0001.jpg/images/PMC4121386_F0002.jpg, images/PMC4149022_f3e.jpg/images/PMC4149022_f3f.jpg, images/PMC4521399_fig1-2324709614553670.jpg/images/PMC4521399_fig2-2324709614553670.jpg (+6 more) |
| near_duplicate_images_phash | WARN | 606 | pHash Hamming <= 4/64 among 149075 images: 606 candidate pairs (151 span different split sets). Candidates require visual review; pHash is not proof. | 606 item(s): images/PMC1175842_F1.jpg~images/PMC3458011_pone-0046171-g005.jpg(d=4), images/PMC1450288_F1.jpg~images/PMC1450288_F2.jpg(d=4), images/PMC1550268_ppat-0020085-g004.jpg~images/PMC2294141_F6.jpg(d=4), images/PMC1550268_ppat-0020085-g004.jpg~images/PMC3763371_fig5.jpg(d=4), images/PMC1550268_ppat-0020085-g004.jpg~images/PMC7877541_F2.jpg(d=4) (+601 more) |
| split_overlap_by_image | PASS | 0 | 0 of 149075 distinct image values occur in >1 split | 0 item(s) |
| split_overlap_by_sha256 | PASS | 0 | 0 of 149064 distinct sha256 values occur in >1 split | 0 item(s) |
| patient_level_separation | LIMITATION |  | No patient identifiers distributed: patient-level separation cannot be verified; image/case-level grouping is the finest available unit. |  |
| split_overlap_by_study_id | NOT_APPLICABLE |  | no 'study_id' values available |  |
| annotation_validity | WARN | 24 | malformed multiple-choice answer label (kept, flagged) x24 |  |
| unreferenced_image_files | PASS | 0 | 149075 image files on disk; 0 not referenced by any sample | 0 item(s) |
| modality_consistency | PASS | 0 | 0 images with >1 modality; 228948/228948 samples without a source-stated modality | 0 item(s) |
| image_report_consistency | NOT_APPLICABLE |  | no report-type samples |  |

### vqa_rad — all samples (2248)

| Check | Status | Count | Detail | Examples |
|---|---|---|---|---|
| schema_validity | PASS | 0 | all samples valid |  |
| duplicate_sample_ids | PASS | 0 | 2248 unique IDs over 2248 samples | 0 item(s) |
| missing_image_files | PASS | 0 | 314 distinct referenced images | 0 item(s) |
| corrupted_images | PASS | 0 | 314 images fully decoded | 0 item(s) |
| exact_duplicate_images_sha256 | PASS | 0 | 0 groups / 0 files with identical bytes under different paths | 0 item(s) |
| near_duplicate_images_phash | PASS | 0 | pHash Hamming <= 4/64 among 314 images: 0 candidate pairs (0 span different split sets). Candidates require visual review; pHash is not proof. | 0 item(s) |
| split_overlap_by_image | WARN | 202 | 202 of 314 distinct image values occur in >1 split (test & train: 202) | 202 item(s): VQA_RAD Image Folder/synpic100176.jpg, VQA_RAD Image Folder/synpic100228.jpg, VQA_RAD Image Folder/synpic12210.jpg, VQA_RAD Image Folder/synpic13385.jpg, VQA_RAD Image Folder/synpic16170.jpg (+197 more) |
| split_overlap_by_sha256 | WARN | 202 | 202 of 314 distinct sha256 values occur in >1 split (test & train: 202) | 202 item(s): 000d879d8dc544d03e66c6f752ee7d0e3468fdaa4f1939ff9269033814ac8904, 02bae8283da9071a59efb112719e5f29ea4097b841e3373cbc357a22fb83be12, 05328253434fab8d5308db67d74ea9f6e837ab1c4b276ffa3373d11ffc20ee00, 054d0510d10ad5e8b9d87ce2b628e493261ac7847cf447e8bb5bf61fb4c9b1cd, 055716008e2abd9e04cac48465b81702a7ad65f5e1fc6fbc667499d70f60d2c9 (+197 more) |
| patient_level_separation | LIMITATION |  | No patient identifiers distributed: patient-level separation cannot be verified; image/case-level grouping is the finest available unit. |  |
| split_overlap_by_study_id | NOT_APPLICABLE |  | no 'study_id' values available |  |
| split_overlap_by_case_group | WARN | 202 | 202 of 313 distinct case_group values occur in >1 split (test & train: 202) | 202 item(s): casegroup:synpic100176.jpg, casegroup:synpic100228.jpg, casegroup:synpic12210.jpg, casegroup:synpic13385.jpg, casegroup:synpic16170.jpg (+197 more) |
| annotation_validity | WARN | 2 | answer_type label with stray whitespace (normalized) x2 |  |
| unreferenced_image_files | WARN | 1 | 315 image files on disk; 1 not referenced by any sample | 1 item(s): VQA_RAD Image Folder/synpic35356.jpg |
| modality_consistency | WARN | 0 | 0 images with >1 modality; cxr_status (QA records): conflicting=24, corroborated=232, not_chest=1454, uncorroborated=538; 3 chest image(s) with conflicting modality evidence; 2016/2248 samples without a source-stated modality | 0 item(s) |
| image_report_consistency | NOT_APPLICABLE |  | no report-type samples |  |

### vqa_rad — chest X-ray VQA subset 'cxr_vqa' (770)

| Check | Status | Count | Detail | Examples |
|---|---|---|---|---|
| split_overlap_by_image | WARN | 72 | 72 of 104 distinct image values occur in >1 split (test & train: 72) | 72 item(s): VQA_RAD Image Folder/synpic100176.jpg, VQA_RAD Image Folder/synpic100228.jpg, VQA_RAD Image Folder/synpic12210.jpg, VQA_RAD Image Folder/synpic13385.jpg, VQA_RAD Image Folder/synpic16170.jpg (+67 more) |
| split_overlap_by_sha256 | WARN | 72 | 72 of 104 distinct sha256 values occur in >1 split (test & train: 72) | 72 item(s): 054d0510d10ad5e8b9d87ce2b628e493261ac7847cf447e8bb5bf61fb4c9b1cd, 055716008e2abd9e04cac48465b81702a7ad65f5e1fc6fbc667499d70f60d2c9, 06f2e4de4a010883d312d9f92ae5597640cb7bac590e78c691b325566cc4e0f6, 09b82d2339d23b231fceb32fb2770170ce589890c76bcbdf47c611122329a931, 0f4fe796a5aaecff7b0bdb5408cf7cc6b3702ca8865131d9a3c09bb55a9ce064 (+67 more) |
| near_duplicate_images_phash | PASS | 0 | pHash Hamming <= 4/64 among 104 images: 0 candidate pairs (0 span different split sets). Candidates require visual review; pHash is not proof. | 0 item(s) |
| modality_consistency | PASS | 0 | 0 images with >1 modality; cxr_status (QA records): corroborated=232, uncorroborated=538; 0 chest image(s) with conflicting modality evidence; 538/770 samples without a source-stated modality | 0 item(s) |
| split_overlap_by_case_group | WARN | 72 | 72 of 104 distinct case_group values occur in >1 split (test & train: 72) | 72 item(s): casegroup:synpic100176.jpg, casegroup:synpic100228.jpg, casegroup:synpic12210.jpg, casegroup:synpic13385.jpg, casegroup:synpic16170.jpg (+67 more) |

### slake — all samples (14670)

| Check | Status | Count | Detail | Examples |
|---|---|---|---|---|
| schema_validity | PASS | 0 | all samples valid |  |
| duplicate_sample_ids | PASS | 0 | 14670 unique IDs over 14670 samples | 0 item(s) |
| missing_image_files | PASS | 0 | 642 distinct referenced images | 0 item(s) |
| corrupted_images | PASS | 0 | 642 images fully decoded | 0 item(s) |
| exact_duplicate_images_sha256 | PASS | 0 | 0 groups / 0 files with identical bytes under different paths | 0 item(s) |
| near_duplicate_images_phash | WARN | 300 | pHash Hamming <= 4/64 among 642 images: 300 candidate pairs (197 span different split sets). Candidates require visual review; pHash is not proof. | 300 item(s): imgs/xmlab109/source.jpg~imgs/xmlab282/source.jpg(d=4), imgs/xmlab231/source.jpg~imgs/xmlab232/source.jpg(d=4), imgs/xmlab254/source.jpg~imgs/xmlab255/source.jpg(d=4), imgs/xmlab256/source.jpg~imgs/xmlab257/source.jpg(d=4), imgs/xmlab265/source.jpg~imgs/xmlab266/source.jpg(d=2) (+295 more) |
| split_overlap_by_image | WARN | 298 | 298 of 642 distinct image values occur in >1 split (test & train: 142, train & validation: 130, test & validation: 26) | 298 item(s): imgs/xmlab0/source.jpg, imgs/xmlab1/source.jpg, imgs/xmlab10/source.jpg, imgs/xmlab102/source.jpg, imgs/xmlab103/source.jpg (+293 more) |
| split_overlap_by_sha256 | WARN | 298 | 298 of 642 distinct sha256 values occur in >1 split (test & train: 142, train & validation: 130, test & validation: 26) | 298 item(s): 0114fd864c3e6b7515271c0df65f0aa968e3f338372d9a7006b91675975bafc2, 04517c8981daa5c31b4ace2ffb77e89d037b3fb30812f122cbf4806eb1453d68, 0604bbf798b6f8ef0c435b7f6080b4e4e99c21a532fec8028751293d397662f2, 0676ff4088d42590d68e79df9dfd3029d452568f0676ade79d10685e9a879a29, 07c391bc46d203a0a9b56dcacdd53126b217a49764f43386c43fe742bf47d6da (+293 more) |
| patient_level_separation | LIMITATION |  | No patient identifiers distributed: patient-level separation cannot be verified; image/case-level grouping is the finest available unit. |  |
| split_overlap_by_study_id | NOT_APPLICABLE |  | no 'study_id' values available |  |
| annotation_validity | WARN | 1 | empty reference answer x1 |  |
| unreferenced_image_files | PASS | 0 | 642 image files on disk; 0 not referenced by any sample | 0 item(s) |
| modality_consistency | PASS | 0 | 0 images with >1 modality; 0/14670 samples without a source-stated modality | 0 item(s) |
| image_report_consistency | NOT_APPLICABLE |  | no report-type samples |  |

### slake — chest X-ray VQA subset 'cxr_vqa_en' (2122)

| Check | Status | Count | Detail | Examples |
|---|---|---|---|---|
| split_overlap_by_image | PASS | 0 | 0 of 179 distinct image values occur in >1 split | 0 item(s) |
| split_overlap_by_sha256 | PASS | 0 | 0 of 179 distinct sha256 values occur in >1 split | 0 item(s) |
| near_duplicate_images_phash | PASS | 0 | pHash Hamming <= 4/64 among 179 images: 0 candidate pairs (0 span different split sets). Candidates require visual review; pHash is not proof. | 0 item(s) |
| modality_consistency | PASS | 0 | 0 images with >1 modality; 0/2122 samples without a source-stated modality | 0 item(s) |

## Cross-dataset overlap

### Pairwise overlap

| Check | Status | Count | Detail | Examples |
|---|---|---|---|---|
| cross_dataset_overlap:pmc_vqa|slake | PASS | 0 | 0 identical images (SHA-256); 0 pHash pairs <= 4 bits |  |
| cross_dataset_overlap:pmc_vqa|vqa_rad | WARN | 0 | 0 identical images (SHA-256); 2 pHash pairs <= 4 bits |  |
| cross_dataset_overlap:slake|vqa_rad | WARN | 0 | 0 identical images (SHA-256); 1 pHash pairs <= 4 bits |  |

## Restricted datasets

Not validated on real data: access is BLOCKED_PENDING_AUTHORIZATION. Adapters and validators were exercised on synthetic fixtures only (see TEST_REPORT.md).
