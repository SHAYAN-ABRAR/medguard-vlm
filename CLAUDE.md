# CLAUDE.md: working rules for AI coding assistants in MedGuard-VLM

This repository is a medical-AI research prototype. The principal researcher is Shayan Abrar. Claude Code implements; the researcher decides scope, approves large downloads and authorizes any restricted-data work. The research question and current results are in `docs/handoff/RESEARCH_HANDOFF.md` and `docs/pilot/PILOT_RESULTS.md`.

## Restricted data: hard rules

- Never read, print, list, grep, summarise or open restricted patient-level records, images, reports or annotations. These are MIMIC-CXR(-JPG), Chest ImaGenome, ReXVal, VinDr-CXR, MedVH and anything else under PhysioNet credentialed access. Locations:
  - `data/raw/restricted/`, or wherever `MEDGUARD_RESTRICTED_DATA_ROOT` points
  - `data/processed/restricted/`
  - `results/restricted/`
  - `docs/local_only/`
- **What this repository does to stop it.** `.claude/settings.json` denies the file tools on those paths and on credential files. The deny rules do **not** cover shell commands, so do not run `ls`, `cat`, `find`, `Get-ChildItem`, Python one-liners or anything else that reaches into them.
- **Restricted pipelines are built and tested on artificial data only.** Use the fixtures in `data/synthetic_fixtures/` and the public schemas. The researcher runs real restricted processing in their own authorized terminal, not through Claude Code.
- **Leave the authorization switch alone.** Inside Claude Code sessions, `MEDGUARD_AUTHORIZED_RESTRICTED_ENV` is forced to `0` by `.claude/settings.json`; never set it to `1` or work around it. Restricted adapters refuse real data unless it is exactly `1`.
- **Credentials.** Never ask for passwords or tokens, never read `.env`, `~/.netrc` or token files, and never write secrets into code, logs, configs or commits. Report only whether a credential source is present (see `src/datasets/access.py`).
- **The repository is public**, by the researcher's decision (2026-12-23). The same day they gave standing approval to push commits. Before every push, still scan the outgoing commits (every version of every file, not only the final one) for credentials, restricted data, identifiers, weights and medical images, and report the result. If the scan finds anything, do not push: ask them.
- **Outputs.** Only aggregate, non-identifying numbers may appear in tool output, reports or commits. Use `src/utils/privacy.py` (`aggregate_only`, `RedactingFilter`, `assert_restricted_processing_authorized`).
- If authorization is missing, mark the dataset `BLOCKED_PENDING_AUTHORIZATION` and move on. Do not work around authentication, training requirements or data use agreements.

## Scientific rules

- **Never fabricate** results, references, dataset availability, identifiers, labels or bounding boxes. Mark unverified facts as unverified.
- **Splits.** Preserve official splits. Never tune or select anything on an official test split; the VQA-RAD test split is untouched and must stay so until Phase C is approved.
- **The pilot's evaluation half is now spent.** Any changed method needs fresh, unseen data.
- **Development data** for Sprint 2+ is the pilot's calibration partition (and approved new sources). Mark such runs `phase=development`; tag `pilot-v1.0.1` freezes the pilot.
- **SLAKE (Sprint 3)** is development data: `slake_dev_a` for exploration, `slake_dev_b` for one replication. Neither may later be presented as confirmatory evaluation. Its official test split is never read. The 550 yes/no abnormality questions used here are largely predictable from question type, body region and image size (Sprint 4), so **this subset** cannot show whether a model uses the image. Do not extend that to SLAKE as a whole.
- **No-image control.** Report a predictor that never sees the image (question type, region, image size) next to every model result, and give every compared policy the same inputs.
- **The development pools are used up.** Label any further analysis of VQA-RAD dev or SLAKE as reuse. Do not tune on them.
- **Labels.** Never present synthetic labels as radiologist-verified. A missing or unmentioned finding is not a negative: use explicit negative labels only.
- **Shortcut checks run on development data.** Never rebuild a locked evaluation pool; report any shortcut found in it.
- **Patient identifiers.** Where patient identifiers are unavailable (VQA-RAD, SLAKE, PMC-VQA), say so; do not claim patient-level separation.
- **Pilot vs confirmatory.** The run tracker's `phase` must be `pilot`, `confirmatory`, `test` or `debug`, and results are labelled with it. Keep unfavourable and failed runs (`experiments/registry.csv`, amendment logs).
- **Frozen protocols.** Change one only through a versioned amendment with a reason (see `docs/PILOT_PROTOCOL.md` §14). Never change one silently.
- **Claims.** No novelty claim, no clinical-readiness claim, no claim that publication is assured.
- **Approval first.** Ask the researcher before downloads over the threshold (2 GB data, 5 GB models), paid services, irreversible actions and any Phase C work (large-scale training, final test-set evaluation).

## Commands

Always use the project interpreter: `.venv/Scripts/python.exe` (Python 3.12; there is no `pip` in the venv, use `uv pip --python .venv/Scripts/python.exe`).

```bash
.venv/Scripts/python.exe -m pytest                         # unit tests; gpu/network tests skipped by default
.venv/Scripts/python.exe scripts/check_environment.py --gpu-test
.venv/Scripts/python.exe scripts/check_dataset_access.py   # live probes; --offline overwrites the live report
.venv/Scripts/python.exe scripts/check_models.py --smoke   # without --smoke the smoke column is reset to "not run"
.venv/Scripts/python.exe scripts/make_synthetic_fixtures.py
.venv/Scripts/python.exe scripts/prepare_datasets.py --synthetic
.venv/Scripts/python.exe scripts/validate_datasets.py --synthetic
.venv/Scripts/python.exe scripts/build_pilot_claims.py
.venv/Scripts/python.exe scripts/run_baseline.py --pool vqa_rad     # GPU, ~6 min
.venv/Scripts/python.exe scripts/evaluate.py --run <experiment_id>  # ~3 min
.venv/Scripts/python.exe scripts/generate_figures.py --run <experiment_id>
```

## Known pitfalls

- **YAML 1.1 booleans.** An unquoted `yes` becomes boolean `true`. Quote answer strings in configs; the runner type-checks them.
- **transformers 5.x.** Pass `dtype=` (not `torch_dtype=`) and quantize only via `BitsAndBytesConfig`. Load with `use_kernels=False`, and keep `HF_HUB_OFFLINE=1` during runs.
- **Model cache.** Qwen3-VL-4B (8.9 GB) lives on G: through a directory junction from the default Hugging Face cache. It needs `--precision int8|nf4`, because its bf16 weights exceed 8 GB of VRAM.
- **Power state.** Without mains power the GPU is held near 40 W and runs about 2.5 times slower. Log the power state with timings, and compare models only within one alternating run.
- **Memory.** The machine has 16 GB RAM, often with under 2 GB free, and 8 GB of VRAM. Load one model at a time and stop programs you started when they finish.
- **Generated files.** `data/synthetic_fixtures/` is produced by `src/datasets/synthetic_fixtures.py`; a test checks the committed copy matches the generator. Regenerate rather than hand-edit.
- **Validator results.** A check that had nothing to inspect returns `NOT_APPLICABLE`, never `PASS`.
