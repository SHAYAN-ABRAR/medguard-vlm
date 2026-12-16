# Dataset Validation Report

Generated: 2026-12-16T04:13:26+00:00 by `python scripts/validate_datasets.py --synthetic`.

Aggregate, non-identifying results only. Status legend: PASS, WARN (needs attention / documented limitation), FAIL (violates an integrity requirement), NOT_APPLICABLE, LIMITATION.
Example identifiers are shown only for public datasets.

## Per-dataset checks

### synthetic_chest_imagenome — all samples (4)

| Check | Status | Count | Detail | Examples |
|---|---|---|---|---|
| schema_validity | FAIL | 1 | bounding_boxes[0]: non-positive width/height x1 |  |
| duplicate_sample_ids | PASS | 0 | 4 unique IDs over 4 samples | 0 item(s) |
| missing_image_files | NOT_APPLICABLE |  | no local image paths in samples |  |
| corrupted_images | NOT_APPLICABLE |  | no local image files referenced |  |
| exact_duplicate_images_sha256 | NOT_APPLICABLE |  | no local image files hashed |  |
| near_duplicate_images_phash | NOT_APPLICABLE |  | fewer than 2 hashable images |  |
| split_overlap_by_image | PASS | 0 | 0 of 4 distinct image values occur in >1 split | 0 item(s) |
| split_overlap_by_sha256 | NOT_APPLICABLE |  | no 'sha256' values available |  |
| split_overlap_by_patient_id | FAIL | 1 | 1 of 3 distinct patient_id values occur in >1 split (test & train: 1) | 1 item(s): 99000002 |
| split_overlap_by_study_id | PASS | 0 | 0 of 4 distinct study_id values occur in >1 split | 0 item(s) |
| annotation_validity | WARN | 1 | box: non-positive width/height x1 |  |
| unreferenced_image_files | NOT_APPLICABLE |  | no image references |  |
| modality_consistency | PASS | 0 | 0 images with >1 modality; 0/4 samples without a source-stated modality | 0 item(s) |
| image_report_consistency | NOT_APPLICABLE |  | no report-type samples |  |

### synthetic_medvh — all samples (4)

| Check | Status | Count | Detail | Examples |
|---|---|---|---|---|
| schema_validity | PASS | 0 | all samples valid |  |
| duplicate_sample_ids | PASS | 0 | 4 unique IDs over 4 samples | 0 item(s) |
| missing_image_files | FAIL | 1 | 4 distinct referenced images | 1 item(s): MedVH/multi_choices/baseline_cli/syn_mv_012.jpg |
| corrupted_images | PASS | 0 | 3 images fully decoded | 0 item(s) |
| exact_duplicate_images_sha256 | PASS | 0 | 0 groups / 0 files with identical bytes under different paths | 0 item(s) |
| near_duplicate_images_phash | PASS | 0 | pHash Hamming <= 4/64 among 3 images: 0 candidate pairs (0 span different split sets). Candidates require visual review; pHash is not proof. | 0 item(s) |
| split_overlap_by_image | PASS | 0 | 0 of 4 distinct image values occur in >1 split | 0 item(s) |
| split_overlap_by_sha256 | PASS | 0 | 0 of 3 distinct sha256 values occur in >1 split | 0 item(s) |
| patient_level_separation | LIMITATION |  | No patient identifiers distributed: patient-level separation cannot be verified; image/case-level grouping is the finest available unit. |  |
| split_overlap_by_study_id | NOT_APPLICABLE |  | no 'study_id' values available |  |
| annotation_validity | PASS | 0 | no annotation problems found |  |
| unreferenced_image_files | WARN | 1 | 4 image files on disk; 1 not referenced by any sample | 1 item(s): MedVH/multi_choices/wrongful_image/syn_mv_003.jpg |
| modality_consistency | PASS | 0 | 0 images with >1 modality; 4/4 samples without a source-stated modality | 0 item(s) |
| image_report_consistency | NOT_APPLICABLE |  | no report-type samples |  |

### synthetic_mimic_cxr_jpg — all samples (5)

| Check | Status | Count | Detail | Examples |
|---|---|---|---|---|
| schema_validity | PASS | 0 | all samples valid |  |
| duplicate_sample_ids | PASS | 0 | 5 unique IDs over 5 samples | 0 item(s) |
| missing_image_files | FAIL | 1 | 5 distinct referenced images | 1 item(s): files/p99/p99000003/s99100004/syn-d0005.jpg |
| corrupted_images | PASS | 0 | 4 images fully decoded | 0 item(s) |
| exact_duplicate_images_sha256 | PASS | 0 | 0 groups / 0 files with identical bytes under different paths | 0 item(s) |
| near_duplicate_images_phash | PASS | 0 | pHash Hamming <= 4/64 among 4 images: 0 candidate pairs (0 span different split sets). Candidates require visual review; pHash is not proof. | 0 item(s) |
| split_overlap_by_image | PASS | 0 | 0 of 5 distinct image values occur in >1 split | 0 item(s) |
| split_overlap_by_sha256 | PASS | 0 | 0 of 4 distinct sha256 values occur in >1 split | 0 item(s) |
| split_overlap_by_patient_id | FAIL | 1 | 1 of 3 distinct patient_id values occur in >1 split (test & train: 1) | 1 item(s): 99000002 |
| split_overlap_by_study_id | PASS | 0 | 0 of 4 distinct study_id values occur in >1 split | 0 item(s) |
| annotation_validity | PASS | 0 | no annotation problems found |  |
| unreferenced_image_files | WARN | 1 | 5 image files on disk; 1 not referenced by any sample | 1 item(s): files/p99/p99000004/s99100005/syn-d0006.jpg |
| modality_consistency | PASS | 0 | 0 images with >1 modality; 0/5 samples without a source-stated modality | 0 item(s) |
| image_report_consistency | NOT_APPLICABLE |  | no report-type samples |  |

### synthetic_pmc_vqa — all samples (7)

| Check | Status | Count | Detail | Examples |
|---|---|---|---|---|
| schema_validity | PASS | 0 | all samples valid |  |
| duplicate_sample_ids | PASS | 0 | 7 unique IDs over 7 samples | 0 item(s) |
| missing_image_files | FAIL | 1 | 6 distinct referenced images | 1 item(s): images/SYN0000009_F2.jpg |
| corrupted_images | PASS | 0 | 5 images fully decoded | 0 item(s) |
| exact_duplicate_images_sha256 | PASS | 0 | 0 groups / 0 files with identical bytes under different paths | 0 item(s) |
| near_duplicate_images_phash | PASS | 0 | pHash Hamming <= 4/64 among 5 images: 0 candidate pairs (0 span different split sets). Candidates require visual review; pHash is not proof. | 0 item(s) |
| split_overlap_by_image | PASS | 0 | 0 of 6 distinct image values occur in >1 split | 0 item(s) |
| split_overlap_by_sha256 | PASS | 0 | 0 of 5 distinct sha256 values occur in >1 split | 0 item(s) |
| patient_level_separation | LIMITATION |  | No patient identifiers distributed: patient-level separation cannot be verified; image/case-level grouping is the finest available unit. |  |
| split_overlap_by_study_id | NOT_APPLICABLE |  | no 'study_id' values available |  |
| annotation_validity | WARN | 1 | malformed multiple-choice answer label (kept, flagged) x1 |  |
| unreferenced_image_files | PASS | 0 | 5 image files on disk; 0 not referenced by any sample | 0 item(s) |
| modality_consistency | PASS | 0 | 0 images with >1 modality; 7/7 samples without a source-stated modality | 0 item(s) |
| image_report_consistency | NOT_APPLICABLE |  | no report-type samples |  |

### synthetic_rexval — all samples (11)

| Check | Status | Count | Detail | Examples |
|---|---|---|---|---|
| schema_validity | FAIL | 1 | task 'report_evaluation' requires field 'error_annotations' x1 |  |
| duplicate_sample_ids | PASS | 0 | 11 unique IDs over 11 samples | 0 item(s) |
| missing_image_files | NOT_APPLICABLE |  | no local image paths in samples |  |
| corrupted_images | NOT_APPLICABLE |  | no local image files referenced |  |
| exact_duplicate_images_sha256 | NOT_APPLICABLE |  | no local image files hashed |  |
| near_duplicate_images_phash | NOT_APPLICABLE |  | fewer than 2 hashable images |  |
| split_overlap_by_image | NOT_APPLICABLE |  | no 'image' values available |  |
| split_overlap_by_sha256 | NOT_APPLICABLE |  | no 'sha256' values available |  |
| patient_level_separation | LIMITATION |  | No patient identifiers distributed: patient-level separation cannot be verified; image/case-level grouping is the finest available unit. |  |
| split_overlap_by_study_id | NOT_APPLICABLE |  | no 'study_id' values available |  |
| annotation_validity | PASS | 0 | no annotation problems found |  |
| unreferenced_image_files | NOT_APPLICABLE |  | no image references |  |
| modality_consistency | PASS | 0 | 0 images with >1 modality; 0/11 samples without a source-stated modality | 0 item(s) |
| image_report_consistency | PASS | 0 | 11 report samples consistent |  |

### synthetic_slake — all samples (10)

| Check | Status | Count | Detail | Examples |
|---|---|---|---|---|
| schema_validity | PASS | 0 | all samples valid |  |
| duplicate_sample_ids | PASS | 0 | 10 unique IDs over 10 samples | 0 item(s) |
| missing_image_files | PASS | 0 | 4 distinct referenced images | 0 item(s) |
| corrupted_images | PASS | 0 | 4 images fully decoded | 0 item(s) |
| exact_duplicate_images_sha256 | PASS | 0 | 0 groups / 0 files with identical bytes under different paths | 0 item(s) |
| near_duplicate_images_phash | PASS | 0 | pHash Hamming <= 4/64 among 4 images: 0 candidate pairs (0 span different split sets). Candidates require visual review; pHash is not proof. | 0 item(s) |
| split_overlap_by_image | WARN | 1 | 1 of 4 distinct image values occur in >1 split (test & train: 1) | 1 item(s): imgs/synlab1/source.jpg |
| split_overlap_by_sha256 | WARN | 1 | 1 of 4 distinct sha256 values occur in >1 split (test & train: 1) | 1 item(s): b48d2d90ac23d2792e599dea94a7f470215ee2cffa4b51bb6367b71eb0ac07b2 |
| patient_level_separation | LIMITATION |  | No patient identifiers distributed: patient-level separation cannot be verified; image/case-level grouping is the finest available unit. |  |
| split_overlap_by_study_id | NOT_APPLICABLE |  | no 'study_id' values available |  |
| annotation_validity | WARN | 1 | box: x_max beyond image width x1 |  |
| unreferenced_image_files | PASS | 0 | 4 image files on disk; 0 not referenced by any sample | 0 item(s) |
| modality_consistency | FAIL | 1 | 1 images with >1 modality; 0/10 samples without a source-stated modality | 1 item(s): imgs/synlab2/source.jpg |
| image_report_consistency | NOT_APPLICABLE |  | no report-type samples |  |

### synthetic_vindr_cxr — all samples (5)

| Check | Status | Count | Detail | Examples |
|---|---|---|---|---|
| schema_validity | FAIL | 1 | bounding_boxes[0]: negative coordinate x1 |  |
| duplicate_sample_ids | PASS | 0 | 5 unique IDs over 5 samples | 0 item(s) |
| missing_image_files | FAIL | 1 | 5 distinct referenced images | 1 item(s): test/synimg0102.dicom |
| corrupted_images | NOT_APPLICABLE |  | 4 DICOM file(s) present but not decoded (no DICOM reader in this pipeline) |  |
| exact_duplicate_images_sha256 | PASS | 0 | 0 groups / 0 files with identical bytes under different paths | 0 item(s) |
| near_duplicate_images_phash | NOT_APPLICABLE |  | fewer than 2 hashable images |  |
| split_overlap_by_image | PASS | 0 | 0 of 5 distinct image values occur in >1 split | 0 item(s) |
| split_overlap_by_sha256 | PASS | 0 | 0 of 4 distinct sha256 values occur in >1 split | 0 item(s) |
| patient_level_separation | LIMITATION |  | No patient identifiers distributed: patient-level separation cannot be verified; image/case-level grouping is the finest available unit. |  |
| split_overlap_by_study_id | NOT_APPLICABLE |  | no 'study_id' values available |  |
| annotation_validity | WARN | 1 | box: negative coordinate x1 |  |
| unreferenced_image_files | PASS | 0 | 4 image files on disk; 0 not referenced by any sample | 0 item(s) |
| modality_consistency | PASS | 0 | 0 images with >1 modality; 0/5 samples without a source-stated modality | 0 item(s) |
| image_report_consistency | NOT_APPLICABLE |  | no report-type samples |  |

### synthetic_vqa_rad — all samples (12)

| Check | Status | Count | Detail | Examples |
|---|---|---|---|---|
| schema_validity | PASS | 0 | all samples valid |  |
| duplicate_sample_ids | PASS | 0 | 12 unique IDs over 12 samples | 0 item(s) |
| missing_image_files | FAIL | 1 | 10 distinct referenced images | 1 item(s): VQA_RAD Image Folder/synthetic_rad_missing.jpg |
| corrupted_images | FAIL | 1 | 9 images fully decoded | 1 item(s): VQA_RAD Image Folder/synthetic_rad_corrupt.jpg |
| exact_duplicate_images_sha256 | WARN | 1 | 1 groups / 2 files with identical bytes under different paths | 1 item(s): VQA_RAD Image Folder/synthetic_rad_001.jpg/VQA_RAD Image Folder/synthetic_rad_dup.jpg |
| near_duplicate_images_phash | WARN | 1 | pHash Hamming <= 4/64 among 8 images: 1 candidate pairs (0 span different split sets). Candidates require visual review; pHash is not proof. | 1 item(s): VQA_RAD Image Folder/synthetic_rad_003.jpg~VQA_RAD Image Folder/synthetic_rad_near.jpg(d=0) |
| split_overlap_by_image | WARN | 1 | 1 of 10 distinct image values occur in >1 split (test & train: 1) | 1 item(s): VQA_RAD Image Folder/synthetic_rad_002.jpg |
| split_overlap_by_sha256 | WARN | 1 | 1 of 8 distinct sha256 values occur in >1 split (test & train: 1) | 1 item(s): 2356d68d2a60ea980a258e4f9b0f0d3ff38578dfb1f2cc9ddd1a05109a226c26 |
| patient_level_separation | LIMITATION |  | No patient identifiers distributed: patient-level separation cannot be verified; image/case-level grouping is the finest available unit. |  |
| split_overlap_by_study_id | NOT_APPLICABLE |  | no 'study_id' values available |  |
| split_overlap_by_case_group | WARN | 1 | 1 of 9 distinct case_group values occur in >1 split (test & train: 1) | 1 item(s): casegroup:synthetic_rad_002.jpg |
| annotation_validity | WARN | 2 | empty reference answer x1; answer_type label with stray whitespace (normalized) x1 |  |
| unreferenced_image_files | WARN | 1 | 10 image files on disk; 1 not referenced by any sample | 1 item(s): VQA_RAD Image Folder/synthetic_rad_orphan.jpg |
| modality_consistency | WARN | 0 | 0 images with >1 modality; cxr_status (QA records): conflicting=1, corroborated=2, not_chest=5, uncorroborated=4; 1 chest image(s) with conflicting modality evidence; 10/12 samples without a source-stated modality | 0 item(s) |
| image_report_consistency | NOT_APPLICABLE |  | no report-type samples |  |

## Cross-dataset overlap

### Pairwise overlap

| Check | Status | Count | Detail | Examples |
|---|---|---|---|---|
| cross_dataset_overlap:synthetic_chest_imagenome|synthetic_medvh | PASS | 0 | 0 identical images (SHA-256); 0 pHash pairs <= 4 bits |  |
| cross_dataset_overlap:synthetic_chest_imagenome|synthetic_mimic_cxr_jpg | PASS | 0 | 0 identical images (SHA-256); 0 pHash pairs <= 4 bits |  |
| cross_dataset_overlap:synthetic_chest_imagenome|synthetic_pmc_vqa | PASS | 0 | 0 identical images (SHA-256); 0 pHash pairs <= 4 bits |  |
| cross_dataset_overlap:synthetic_chest_imagenome|synthetic_rexval | PASS | 0 | 0 identical images (SHA-256); 0 pHash pairs <= 4 bits |  |
| cross_dataset_overlap:synthetic_chest_imagenome|synthetic_slake | PASS | 0 | 0 identical images (SHA-256); 0 pHash pairs <= 4 bits |  |
| cross_dataset_overlap:synthetic_chest_imagenome|synthetic_vindr_cxr | PASS | 0 | 0 identical images (SHA-256); 0 pHash pairs <= 4 bits |  |
| cross_dataset_overlap:synthetic_chest_imagenome|synthetic_vqa_rad | PASS | 0 | 0 identical images (SHA-256); 0 pHash pairs <= 4 bits |  |
| cross_dataset_overlap:synthetic_medvh|synthetic_mimic_cxr_jpg | PASS | 0 | 0 identical images (SHA-256); 0 pHash pairs <= 4 bits |  |
| cross_dataset_overlap:synthetic_medvh|synthetic_pmc_vqa | PASS | 0 | 0 identical images (SHA-256); 0 pHash pairs <= 4 bits |  |
| cross_dataset_overlap:synthetic_medvh|synthetic_rexval | PASS | 0 | 0 identical images (SHA-256); 0 pHash pairs <= 4 bits |  |
| cross_dataset_overlap:synthetic_medvh|synthetic_slake | PASS | 0 | 0 identical images (SHA-256); 0 pHash pairs <= 4 bits |  |
| cross_dataset_overlap:synthetic_medvh|synthetic_vindr_cxr | PASS | 0 | 0 identical images (SHA-256); 0 pHash pairs <= 4 bits |  |
| cross_dataset_overlap:synthetic_medvh|synthetic_vqa_rad | PASS | 0 | 0 identical images (SHA-256); 0 pHash pairs <= 4 bits |  |
| cross_dataset_overlap:synthetic_mimic_cxr_jpg|synthetic_pmc_vqa | PASS | 0 | 0 identical images (SHA-256); 0 pHash pairs <= 4 bits |  |
| cross_dataset_overlap:synthetic_mimic_cxr_jpg|synthetic_rexval | PASS | 0 | 0 identical images (SHA-256); 0 pHash pairs <= 4 bits |  |
| cross_dataset_overlap:synthetic_mimic_cxr_jpg|synthetic_slake | PASS | 0 | 0 identical images (SHA-256); 0 pHash pairs <= 4 bits |  |
| cross_dataset_overlap:synthetic_mimic_cxr_jpg|synthetic_vindr_cxr | PASS | 0 | 0 identical images (SHA-256); 0 pHash pairs <= 4 bits |  |
| cross_dataset_overlap:synthetic_mimic_cxr_jpg|synthetic_vqa_rad | PASS | 0 | 0 identical images (SHA-256); 0 pHash pairs <= 4 bits |  |
| cross_dataset_overlap:synthetic_pmc_vqa|synthetic_rexval | PASS | 0 | 0 identical images (SHA-256); 0 pHash pairs <= 4 bits |  |
| cross_dataset_overlap:synthetic_pmc_vqa|synthetic_slake | PASS | 0 | 0 identical images (SHA-256); 0 pHash pairs <= 4 bits |  |
| cross_dataset_overlap:synthetic_pmc_vqa|synthetic_vindr_cxr | PASS | 0 | 0 identical images (SHA-256); 0 pHash pairs <= 4 bits |  |
| cross_dataset_overlap:synthetic_pmc_vqa|synthetic_vqa_rad | PASS | 0 | 0 identical images (SHA-256); 0 pHash pairs <= 4 bits |  |
| cross_dataset_overlap:synthetic_rexval|synthetic_slake | PASS | 0 | 0 identical images (SHA-256); 0 pHash pairs <= 4 bits |  |
| cross_dataset_overlap:synthetic_rexval|synthetic_vindr_cxr | PASS | 0 | 0 identical images (SHA-256); 0 pHash pairs <= 4 bits |  |
| cross_dataset_overlap:synthetic_rexval|synthetic_vqa_rad | PASS | 0 | 0 identical images (SHA-256); 0 pHash pairs <= 4 bits |  |
| cross_dataset_overlap:synthetic_slake|synthetic_vindr_cxr | PASS | 0 | 0 identical images (SHA-256); 0 pHash pairs <= 4 bits |  |
| cross_dataset_overlap:synthetic_slake|synthetic_vqa_rad | PASS | 0 | 0 identical images (SHA-256); 0 pHash pairs <= 4 bits |  |
| cross_dataset_overlap:synthetic_vindr_cxr|synthetic_vqa_rad | PASS | 0 | 0 identical images (SHA-256); 0 pHash pairs <= 4 bits |  |

## Restricted datasets

Not validated on real data: access is BLOCKED_PENDING_AUTHORIZATION. Adapters and validators were exercised on synthetic fixtures only (see TEST_REPORT.md).
