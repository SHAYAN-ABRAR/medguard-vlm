# data/raw

Downloaded source data, exactly as published. Git-ignored except this file.

- `public/<dataset>/`: open datasets (VQA-RAD, SLAKE, PMC-VQA question tables), each with a `_download_manifest.json` (files, sizes, checksums, source revision).
- `restricted/<dataset>/`: credentialed PhysioNet data, which is **absent** until the researcher is authorized. `MEDGUARD_RESTRICTED_DATA_ROOT` can move it outside the repository (recommended). Only the researcher processes it, in an authorized local environment; AI assistants must not open it (see `CLAUDE.md`).

Populate with `scripts/download_datasets.py`, which checks licence, access and free disk first. Downloads above 2 GB need explicit approval.
