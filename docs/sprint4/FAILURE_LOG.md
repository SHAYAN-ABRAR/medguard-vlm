# Sprint 4 failure log

> **Clarification, 2026-12-23 (Sprint 5).** "SLAKE" in this document means the 550 closed yes/no abnormality questions used here, 9% of the 5,972 English training and validation questions. The no-image result holds for that subset. It does not show that SLAKE as a whole is visually uninformative. Likewise, the 4B's added value as a Sprint 3 verifier became inconclusive under the no-image control; it was not disproved. The text and numbers below are unchanged.

Failures, deviations and limitations found in Sprint 4, including those that were fixed.

| # | What happened | Effect | Resolution | Status |
|---|---|---|---|---|
| 1 | **The cascade hypothesis failed.** The pre-committed rule returned STOP/PIVOT | The central idea of this sprint is not supported | Reported as the main result | Final |
| 2 | **SLAKE can be answered without the image.** A blind predictor beats both models there | Two thirds of the development questions cannot measure visual reliability. This was not checked in Sprints 2–3 | A no-image control now runs with the analysis. The fresh-data builder balances answers per finding | Open: needs better data |
| 3 | **Sprint 3's gate result does not survive that control** | An earlier public claim was overstated | The Sprint 3 test was reproduced exactly, then repeated with the control. Dated corrections added to three Sprint 3 documents | Corrected |
| 4 | **The first benchmark ran without mains power**, with the GPU held at 40 W. Mains power returned partway through | Times were 2.5–2.8 times slower, and the power change was mixed up with the order of the datasets | Noticed before any comparison was viewed. All timings were redone on mains power, in shuffled order, with the power state logged. The first runs are kept | Fixed |
| 5 | The learned router looked better than the 4B alone | It could have been reported as a success | It used question features the other policies lacked. With equal inputs it is worse than the 4B | Explained |
| 6 | Timings from separate runs give different cost ratios (0.69 in Sprint 3, 0.55 here) | Break-even escalation would shift from 45% to 31% | Ratios now come only from a run where both models alternate. The verdict holds under both | Documented |
| 7 | Sprint 3 had run the 1024 px look only on the 2B's *positive* answers | No question-level comparison of the recheck was possible | The 257 missing looks were run | Fixed |
| 8 | The first adapter for MIMIC-Ext-MIMIC-CXR-VQA pointed image paths at another dataset's folder | The validator rejects paths that leave a dataset's own folder | Images are stored inside the dataset's folder; the downloader gained `--into` | Fixed before use |
| 9 | With `--into`, borrowed images would have overwritten the host dataset's download record | Lost provenance of the question files | Borrowed files get their own record; regression test added | Fixed before use |
| 10 | The image loader could not open DICOM files | VinDr-CXR would have failed at the first image | DICOM decoding added and tested on generated files. Compressed DICOM may need another decoder | Fixed; compression unverified |
| 11 | Two instructions in the brief conflict: push when done, and push nothing until the researcher confirms the repository should be private. **It is public** | The push could not follow both | Push withheld until the researcher decided; visibility not changed | **Resolved 2026-12-23:** the researcher chose to push with the repository public |

**Not done**
- No clinician reviewed any case.
- Energy use was not measured.
- Direct 4B inference was benchmarked on one laptop only.
- The two medical cascade papers found on arXiv were read only as abstracts.
