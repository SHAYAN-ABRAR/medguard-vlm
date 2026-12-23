# Data acquisition plan (Sprint 4, task 6)

> **Partly superseded, 2026-12-23**, by `docs/sprint5/MATCHED_PAIR_PROTOCOL.md`. The VinDr-CXR question builder described here treated a missing box as "finding absent"; it has been replaced by a builder that needs an explicit negative label from every reader. "SLAKE" below means the 550 questions this project used.

**Status: BLOCKED_PENDING_AUTHORIZATION.** PhysioNet credentialing is awaiting approval. No restricted file was downloaded, opened or requested. Everything below was built from public documentation and tested on **artificial fixtures only**.

## 1. What is ready

| Piece | Where | Tested on |
|---|---|---|
| Registry entry and adapter for MIMIC-Ext-MIMIC-CXR-VQA 1.0.0 | `configs/datasets/mimic_ext_mimic_cxr_vqa.yaml`, `src/datasets/adapters/mimic_ext_mimic_cxr_vqa.py` | Invented questions about invented images |
| Yes/no abnormality filter, with a count of every reason for dropping a question | `src/datasets/fresh_data.py` (`vqa_items`) | Same |
| VinDr-CXR question builder: majority of readers, one question per image, finding-matched negatives | `src/datasets/fresh_data.py` (`vindr_items`) | Same |
| Equal numbers of "yes" and "no" per finding, and a printed measure of how guessable the pool still is | `src/datasets/fresh_data.py` (`balance_by_finding`, `blind_error_rate`) | Same |
| Patient-separated, hash-locked partitions; a cap on questions per patient; pseudonymous patient keys | `scripts/plan_fresh_data.py` | Same |
| Image list for the selected questions, and a disk estimate **before** any image is fetched | `scripts/plan_fresh_data.py` | Same |
| Download of only the listed images, each verified against PhysioNet's SHA-256 list | `scripts/download_datasets.py --files-from` | Simulated file list |
| DICOM decoding for VinDr-CXR (display window applied, inverted scans corrected) | `src/preprocessing/images.py` | Generated DICOM files |
| Provenance record: version, licence, label source, rules version, seed, source-file hashes, code commit | `provenance.json` beside each pool | Artificial data |
| Exact and near-duplicate detection, and overlap with earlier datasets | `scripts/validate_datasets.py` (existing) | Existing tests |

**Built-in refusals.**
- Real restricted data is refused unless the researcher has authorised their own environment. Claude Code sessions never have that authorisation.
- Official test splits are not read, and passing a test sample to the partitioner raises an error that names Phase C.
- A locked pool is never overwritten.
- Printed output holds counts only.

## 2. The datasets

| | MIMIC-Ext-MIMIC-CXR-VQA 1.0.0 | VinDr-CXR 1.0.0 |
|---|---|---|
| Role | Fresh development, calibration and candidate evaluation data | Candidate external validation |
| Questions | About 377,000, from 48 templates; the "verify" kind is yes/no | None. Questions are built from the readers' boxes |
| Labels | Programs run over Chest ImaGenome scene graphs, which were extracted from **reports**. Nobody read the image to answer the question | **Radiologists reading the images**: 3 per training image, a 5-reader consensus for the test set |
| Patient IDs | `subject_id`, so patient-level separation is possible | Removed by the provider, so separation is by image only |
| Official test split | 500 images with gold labels. **Phase C approval needed** | 3,000 images. **Phase C approval needed** |
| Images | From MIMIC-CXR-JPG, a separate dataset with its own agreement | DICOM, included |

- **ReXVal stays secondary.** It records radiologists' judgements of errors in *reports*, not answers to questions about images.
- **Why balancing matters.** Sprint 4 found that SLAKE's answers can largely be predicted without the image. Balancing removes the clue in the wording. Clues in the image format (size, source, view) must still be checked with the no-image predictor before any model runs.
- **Known label problem.** MIMIC-Ext's answers are grounded in reports. A finding the report does not mention can be recorded as "no". That inflates the apparent rate of unsupported claims and hits both models alike.

## 3. Disk space

Estimated from published totals: 612.4 GB for 377,110 MIMIC-CXR-JPG images (about 1.6 MB each), and 206.0 GB for 18,000 VinDr-CXR images (about 11.4 MB each).

| Images | MIMIC-CXR-JPG | VinDr-CXR |
|---|---|---|
| 500 | 0.8 GB | 5.7 GB |
| 1,000 | 1.6 GB | 11.4 GB |
| 3,000 | 4.9 GB | 34.3 GB |
| 5,000 | 8.1 GB | 57.2 GB |

- **Free now:** C: 33 GB, D: 22 GB, G: 50 GB. Point `MEDGUARD_RESTRICTED_DATA_ROOT` at a private folder on G:.
- **Approval:** more than about 1,200 MIMIC images, or 170 VinDr images, passes the project's 2 GB approval threshold.

## 4. Steps for the researcher

Run these in your **own** terminal after credentialing, never through Claude Code or another hosted assistant.

1. Sign the agreement for each dataset: MIMIC-Ext-MIMIC-CXR-VQA, MIMIC-CXR-JPG and VinDr-CXR.
2. Set `MEDGUARD_RESTRICTED_DATA_ROOT` and `MEDGUARD_AUTHORIZED_RESTRICTED_ENV=1` in that terminal only.
3. Get the question files (0.35 GB), then size the image download before making it:

   ```bash
   .venv/Scripts/python.exe scripts/download_datasets.py --dataset mimic_ext_mimic_cxr_vqa
   .venv/Scripts/python.exe scripts/plan_fresh_data.py --dataset mimic_ext_mimic_cxr_vqa --questions 4000
   .venv/Scripts/python.exe scripts/download_datasets.py --dataset mimic_cxr_jpg --files-from <image_list.txt> --into mimic_ext_mimic_cxr_vqa --dry-run
   ```

4. Read the estimate, approve it, then repeat the last command with `--approve-large-download` in place of `--dry-run`.
5. Run `prepare_datasets.py` and `validate_datasets.py` for the new dataset. They check patient overlap between official splits, duplicates, and overlap with VQA-RAD and SLAKE.
6. Share only the printed counts.

## 5. Unverified until access is granted

- Whether any patient appears in more than one official MIMIC-Ext split. The page does not say; the validator will.
- Whether the answer field is text or a list in the released files. The adapter accepts both.
- Whether image paths built from MIMIC-CXR-JPG 2.0.0, which the authors used, are unchanged in 2.1.0.
- Whether VinDr-CXR's DICOM compression needs an extra decoder package.
- Whether Qwen3-VL saw any of this data in training. Its training data is undisclosed.
