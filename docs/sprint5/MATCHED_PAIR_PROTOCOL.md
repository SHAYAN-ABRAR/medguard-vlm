# Matched-pair evaluation pool (Sprint 5, tasks 3 and 6)

**Status: DRAFT. No real film or label has been read.** The rules live in `configs/sprint5/matched_pairs.yaml` and were tested on artificial films only. VinDr-CXR and MIMIC are BLOCKED_PENDING_AUTHORIZATION. A radiologist still has to review the findings and the question wording.

## 1. What a pair is

Two different real chest X-rays and exactly the same question, for example "Is there a pleural effusion in this chest X-ray?" The finding is labelled present on one film and absent on the other.

- **What it tests:** whether the answer changes when the label changes. An answer that ignores the film is right on exactly one film of every pair, so guessing cannot look good.
- **What it does not show:** that the finding caused the change. The films come from different people and differ in ways nobody recorded. A pair is not a causal test of one pathology.

## 2. Which labels count (VinDr-CXR)

Three radiologists read every training film and wrote 1 or 0 for each label.

| Rule | Detail |
|---|---|
| Source | Official training split only (15,000 films). The 3,000 test films and their labels are never opened |
| Present | Exactly three readers, and all wrote 1 |
| Absent | Exactly three readers, and all wrote 0 |
| Not eligible | The readers disagree, a cell is empty, or the number of readers is not three. Each reason is counted and reported |
| Column not in the file | The program stops. A missing label is never read as "absent" |
| Findings | Aortic enlargement, cardiomegaly, pulmonary fibrosis, pleural thickening, pleural effusion, nodule or mass |

- **How the findings were chosen:** every finding with at least 400 positive training films by majority vote in the published table. Two were left out: "lung opacity" covers other labels, and "other lesion" is a leftover category.
- **The cost of unanimity:** it removes the films that radiologists found hard. Every model will look better than it would on unselected films, and the report must say how many films were removed.

## 3. How films are matched

| Characteristic | Limit |
|---|---|
| Question text | Identical |
| Sex, stored bits, photometric type | Same. The last two are the only trace of the scanner |
| View | Same where recorded. VinDr-CXR describes all its films as PA |
| Age | At most 10 years apart |
| Film shape (width divided by height) | At most 5% apart |
| Resolution | Long side of at least 768 px. Every film is then shown to the model at 768 px |
| Other findings | The share of readers who marked each other finding, summed over all of them, may differ by at most 1.0 (for example one extra finding that all three readers marked) |
| Unknown values | Match only unknown |

- **Procedure:** as many pairs as the limits allow, choosing the closest films overall. Rare findings choose first. If there are more pairs than needed, a random subset is kept.
- **Each film is used once**, across all findings.
- **Not matched, because VinDr-CXR does not release it:** which of the two hospitals a film came from. This is the largest remaining gap.

## 4. Partitions and duplicates

| Partition | Share of films | Pairs per finding, at most | Pairs in total, at most | Unmatched films |
|---|---|---|---|---|
| Development | 15% | 20 | 120 | none |
| Calibration | 25% | 40 | 240 | none |
| Evaluation | 60% | 100 | 600 | 300 |

- **Patients:** one film per patient, and no patient in two partitions. VinDr-CXR removed patient IDs, so there each film counts as its own patient. **Patient-level separation cannot be claimed.**
- **Near-duplicates:** of any two films whose fingerprints differ in 4 of 64 bits or fewer, one is dropped, across all partitions.
- **Preprocessing** is that of the pilot: display window applied, inverted scans corrected, one fixed prompt.
- **The unmatched films** are a random sample of the evaluation partition with one random eligible question each. They keep the dataset's own mix of answers. That is **not** how common findings are in patients: the providers filtered the films, and our unanimity rule filters them again.

## 5. Locking, and shortcut checks

| Stage | May the rules change? | What happens |
|---|---|---|
| `status: draft` | Yes | The builder prints counts and checks the development pairs. It locks nothing |
| `status: approved` (researcher, after the radiologist's review) | No | Each partition is written once, with its hash, the label file's hash, the rules and the code version. The builder then refuses to run again |
| Evaluation answers | No | The model script needs an approval file with a name and the exact pool hash (Phase C) |

**Shortcuts are looked for in the development pairs only.** Two checks run there:
- the difference between the "present" and "absent" films in every recorded trait;
- how well a predictor that knows the question and the film's metadata, but not its content, tells them apart. An AUROC of 0.5 means nothing leaks. With 120 pairs, chance alone gives 0.43 to 0.57 (95% range), so the proposed trigger for tightening the limits is **above 0.57**. Below 20 pairs the check reports NOT_APPLICABLE, never a pass.

**If the locked evaluation pool turns out to contain a shortcut, that is reported as a result. The pool is not rebuilt.** This replaces the Sprint 4 rule, which rebuilt the pool when guessing got more than 55% right.

## 6. Second dataset: MIMIC-Ext-MIMIC-CXR-VQA

It can check whether a result carries over to another hospital, but it **does not meet this sprint's label requirement**.

| | VinDr-CXR | MIMIC-Ext-MIMIC-CXR-VQA |
|---|---|---|
| Labels come from | Three radiologists reading the film | Software reading the written report |
| Counted as absent | Three explicit zeros | The dataset's answer, CheXpert and NegBio all state it explicitly |
| Patient IDs and view | No | Yes. Frontal films only, one per patient |
| Findings | The six above | Pleural effusion, pneumothorax, atelectasis, consolidation. Only effusion overlaps |
| Role | Primary | Separate validation, reported on its own and never pooled |

Its agreement, and that of MIMIC-CXR-JPG for the images, must be signed separately.

## 7. Steps for the researcher

Run these in your **own** terminal after credentialing, never through Claude Code or another hosted assistant. Set `MEDGUARD_RESTRICTED_DATA_ROOT` to a private folder on G: and `MEDGUARD_AUTHORIZED_RESTRICTED_ENV=1` in that terminal only.

```bash
# 1. The label file alone (small), then count what is possible
.venv/Scripts/python.exe scripts/download_datasets.py --dataset vindr_cxr --files-from configs/sprint5/vindr_label_file.txt
.venv/Scripts/python.exe scripts/build_matched_pairs.py --dataset vindr_cxr --labels-only

# 2. Size the film download, then approve it. images.txt is in data/processed/restricted/vindr_cxr/matched_pairs/
.venv/Scripts/python.exe scripts/download_datasets.py --dataset vindr_cxr --files-from <images.txt> --dry-run
.venv/Scripts/python.exe scripts/download_datasets.py --dataset vindr_cxr --files-from <images.txt> --approve-large-download

# 3. Check the development pairs. Nothing is locked yet
.venv/Scripts/python.exe scripts/build_matched_pairs.py --dataset vindr_cxr

# 4. After the radiologist's review, set "status: approved" in the configuration. Repeat step 3 to lock the pools, then:
.venv/Scripts/python.exe scripts/run_matched_pairs.py --dataset vindr_cxr --model qwen4b --partition calibration
.venv/Scripts/python.exe scripts/run_matched_pairs.py --dataset vindr_cxr --model qwen4b --partition development
.venv/Scripts/python.exe scripts/analyze_matched_pairs.py --dataset vindr_cxr --partition development --models qwen4b
```

- **Step 1 decides whether the study is possible** (FEASIBILITY_DECISION.md). It costs a few minutes and no large download.
- **Stop after step 4.** The evaluation partition needs Phase C approval.
- **Share only the printed numbers.** They are counts and averages. `images.txt`, the pools and the answers stay in the restricted folder.

## 8. Not verified until access is granted

- How many films have unanimous labels, and so how many pairs exist.
- The exact column names in the label file. The program stops if one is missing.
- How the films are compressed. JPEG 2000 was tested and decodes exactly. If another format needs an extra decoder, step 3 stops with a message before anything is locked.
- MIMIC-Ext's attribute names, apart from "pleural effusion".
- Whether Qwen3-VL saw any of these films in training. Its training data is undisclosed.
