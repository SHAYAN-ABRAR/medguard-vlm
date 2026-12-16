# Test report

Run on 2026-12-16 on the development machine (Windows 11, Python 3.12.13, pytest 9.2.0) with:

```bash
.venv/Scripts/python.exe -m pytest
```

**Result: 199 passed, 0 failed, 0 errors, 0 skipped (2.4 s).** No test carries the `gpu` or `network` marker, so the default filter deselects nothing. Every unit test runs offline, without model weights, and on synthetic or hand-written data only. No test reads restricted data.

## Unit tests by file

| File | Tests | What it checks |
|---|---:|---|
| `test_abnormality_polarity.py` | 31 | Question-polarity rules: which answer asserts an abnormality; case and punctuation insensitivity; the rules read the question text only (never the answer) |
| `test_access_privacy.py` | 21 | **Credentials:** credential checks report presence only, and the fake secrets never appear in results. **PhysioNet probes:** 403 or an HTML 200 means BLOCKED; a text 200 means AUTHORIZED. **Privacy helpers:** secret redaction, the log filter, aggregate-only output, and the restricted-data switch accepts exactly `1`. **Partial downloads:** a partial download (PMC-VQA question tables without images) is reported as partial |
| `test_download_safety.py` | 37 | **Path containment:** traversal, nested paths, and symlink or junction escape (a regression test for the bug fixed this session). **Downloads:** checksums; fresh, skip, resume and restart; 401/403 handling. **Archive extraction:** traversal, symlinks, oversize files and unknown formats refused. **Disk check** |
| `test_pilot_pipeline_mock.py` | 3 | End-to-end pilot plumbing with the mock model: image modes, the sign of the log-odds, the full run |
| `test_platt_and_policies.py` | 6 | **Platt fitting:** recovers known parameters; stays finite on separable or single-class data. **Budgets:** the adaptive policy never exceeds the fixed policy's budget. **Rechecks:** the most uncertain claims are chosen. **Uninformative re-looks** make the adaptive policy equal a single look. **B0** equals the base rate at every coverage |
| `test_registry_schema_tracking.py` | 30 | **Registry:** complete; every dataset has a licence and citation; restricted datasets are blocked; SLAKE is pinned and limited to the pipeline test; no tracking parameters in URLs; incomplete or duplicate configs are rejected. **Schema:** round trip and sample validation. **Bounding boxes:** checked against image size. **Tracker:** completed, failed and partial runs are recorded |
| `test_selective_metrics.py` | 8 | **Selective risk:** whole-number and fractional coverage, ties as expected value, a brute-force cross-check. **Other metrics:** AURC; AUROC against scikit-learn with ties; ECE; Brier; invalid inputs |
| `test_semantic_entropy.py` | 9 | B2 discrete semantic entropy: known values and log bases; the 15-sample maximum (log10 15 ≈ 1.18); polarity clustering; mutual-entailment clustering; nested budgets; the contradiction caveat |
| `test_synthetic_errors.py` | 6 | §12 synthetic errors: each type changes exactly one field; inapplicable cases return nothing; no reference finding is reused; records are deterministic and carry no evidence; provenance pools are kept apart |
| `test_synthetic_fixtures.py` | 48 | **Adapters:** all eight dataset adapters read their artificial fixtures. **Validator:** reports every injected fault with the expected status and count. **Fixtures:** deterministic, and identical to the committed copy. **Restricted-data guards:** refusal without authorization; restricted output is marked; identifiers are withheld |
| **Total** | **199** | |

## Checks outside pytest (scripts, 2026-12-16)

| Check | Command | Outcome |
|---|---|---|
| GPU and dtype | `check_environment.py --gpu-test` | PASS. bf16 matmul finite; NF4 relative error 0.0948; int8 relative error 0.0087 |
| Model smoke inference | `check_models.py --smoke` | PASS. Qwen3-VL-2B answered "yes", 1.07 s, 4,153 MB peak, deterministic. MedGemma 1.5 not run: BLOCKED_PENDING_AUTHORIZATION |
| Synthetic end to end | `make_synthetic_fixtures.py` → `prepare_datasets.py --synthetic` → `validate_datasets.py --synthetic` | All 8 adapters ran; 0 of 56 expected check statuses differed |
| Real public data validation | `validate_datasets.py` (re-run after this session's validator fixes) | 0 FAIL. WARNs are documented split overlaps and annotation notes (see DATASET_VALIDATION_REPORT.md) |
| Dataset access (live) | `check_dataset_access.py` | 3 public datasets local (PMC-VQA partial); 5 credentialed datasets BLOCKED_PENDING_AUTHORIZATION (HTTP 403) |
| Pilot run | `run_baseline.py --pool vqa_rad` | Completed: 563 items, 1,255 model calls, 0 failed calls |

## Not covered

- **GPU model code:** exercised only through the smoke test and the pilot run, not unit tests.
- **Real restricted data:** never (by design); the restricted code paths are tested only on synthetic fixtures.
- **B2 on real samples:** not run yet; the sampling run needs a pre-registered protocol first.
- **B3 to B5:** not implemented or not reproducible (see `configs/baselines/`).
