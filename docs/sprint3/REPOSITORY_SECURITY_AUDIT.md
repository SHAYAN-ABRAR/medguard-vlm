# Repository security and data-licensing audit (Sprint 3, task 3)

**Date:** 2026-12-17. **Scope:** the two unpushed Sprint 2 commits (`d491599`, `0a468ac`: 41 files changed, 3,737 insertions, 9 deletions) and all 287 files tracked at that HEAD.

**Result.** Every content check passed. **The visibility check failed: the GitHub repository is public.** The push was therefore **not made**, and the visibility was not changed. Both are the researcher's decisions.

## Checks

| Check | Method | Result |
|---|---|---|
| Credentials, keys, tokens | `git grep` over HEAD for Hugging Face, GitHub, OpenAI/Anthropic-style, AWS and Slack token patterns, private-key blocks and secret-looking assignments | **Pass.** One match: the fake `hf_abc…` string that `tests/test_access_privacy.py` uses to test redaction |
| Personal information | E-mail-like strings, local user paths, the researcher's domain | **Pass.** None in tracked files. Commit metadata carries the researcher's configured git identity (a gmail.com address), as in any git repository |
| Raw data, model weights, restricted information | Tracked file types and paths; `.gitignore` | **Pass.** All 28 JPEG, 4 DICOM, 3 gz and 8 JSONL files are artificial fixtures under `data/synthetic_fixtures/`, and a test checks them against their generator. The 7 PNGs are pilot plots. The largest tracked file is 217 KB. There are no weights and nothing under a restricted path. Sample-level outputs (`experiments/runs/`) and `data/*` are git-ignored |
| Experiment artefacts | Contents of `results/` and `docs/` tables | **Pass.** Aggregate CSV/JSON only (metrics, reliability bins, risk-coverage points, bootstrap differences, summaries) |
| Dataset redistribution | Dataset-derived content in tracked files against each licence | **Pass.** VQA-RAD (CC0 1.0): its question text in `docs/pilot/*.csv` may be redistributed. SLAKE (CC BY 4.0 on the authors' HF card): only image identifiers and aggregate counts. PMC-VQA (CC BY-SA, version unstated): only image file names and aggregate counts. No images or PMC-VQA question text are tracked |
| Experiment records preserved | `git diff e50a05c..HEAD -- experiments/registry.csv` | **Pass.** 0 lines removed (append-only) |
| Frozen pilot tag | `git rev-parse`, `git ls-remote` | **Pass.** `pilot-v1.0.1` → `e50a05c` locally and on the remote (tag object `7b58bc0`) |
| Test suite | `pytest` | **Pass.** 215 passed at the audited HEAD |
| **Repository visibility** | `gh repo view`; unauthenticated GitHub API request | **Fail: PUBLIC** (API status 200 without credentials). 0 forks, 0 stars, 0 watchers |

## What the visibility finding means

- **History.** The repository was created on 2026-12-16 at 04:46 UTC with `gh repo create medguard-vlm --private` (the command is in the session transcript). No visibility command appears in any Claude Code session, so the change to public happened outside them. The last push was at 05:18 UTC that day.
- **Exposure.** Everything pushed so far is publicly readable: pilot code, documentation, aggregate results and the pilot tag. The audit found no secret and no restricted data in it. What is exposed is unpublished research in progress.
- **Correction.** RESEARCH_HANDOFF_V2.md and the Sprint 2 report called the remote "private". That was wrong; a dated correction is added there.

## Decision for the researcher

1. Make the repository private (`gh repo edit SHAYAN-ABRAR/medguard-vlm --visibility private --accept-visibility-change-consequences`), then push; or
2. confirm that public visibility is intended, for example so that ChatGPT can read it, then push.

The two Sprint 2 commits and the Sprint 3 commits wait until then. Making it private is reversible. Forks of a public repository would stay public, but there are none.

## Resolution (2026-12-18)

After being told the repository is public, the researcher instructed: "push it". Visibility was left unchanged (public). Before the push, the two Sprint 3 commits went through the same content checks. They contain no credentials, e-mail addresses, local user paths, item identifiers or binaries. The Sprint 2 and Sprint 3 commits were then pushed to `main`.
