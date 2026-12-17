# Sprint 3 failure log

Every failure, deviation and methodological problem found in Sprint 3, including ones that were fixed. Nothing was hidden or deleted.

| # | What happened | Impact | Resolution | Status |
|---|---|---|---|---|
| 1 | **Security audit: the GitHub repository is public**, though it was created private | Pilot code, docs, aggregate results and the pilot tag have been publicly readable since 2026-12-16. No secrets or restricted data in them | Push withheld; visibility not changed by Claude Code. RESEARCH_HANDOFF_V2.md corrected | **Open: researcher decision** |
| 2 | Qwen3-VL-4B download failed at 12 MB with a CDN request error ("CAS Client Error … error sending request") | Delay only | Retried with up to 3 attempts; completed files are skipped on resume | Fixed (see experiment log) |
| 3 | The PhysioNet metadata agent stopped: its API connection failed (DNS lookup error, the same network outage) | Delay only | Resumed after the network recovered | See DATASET_READINESS_REPORT.md §5 |
| 4 | `uv pip freeze` overwrote the three-line header of `requirements-lock.txt` | Provenance comment lost | Header restored with the new date | Fixed |
| 5 | **Methodological: Sprint 2's learned fusion did not standardize features.** `crossfit` fitted an L2-penalized logistic regression on raw features, which shrinks small-scale features (semantic entropy in [−0.69, 0], encoder margins around ±0.05) more than log-odds | Sprint 2's "learned fusion makes predictions worse" may understate semantic entropy's contribution; its single-operation AUROCs are unaffected | `crossfit(scale=True)` standardizes inside training folds and is used in Sprint 3. The default stays off so Sprint 2 remains reproducible. Regression test added | Fixed for Sprint 3; Sprint 2 interpretation qualified |
| 6 | C: free space fell from 27 GB to 16 GB during the sprint | None so far. Windows grew `C:\pagefile.sys` to 22 GB under memory pressure (about 1 GB of RAM free) | Model weights kept on G:; noted as an environment limit | Monitoring |
