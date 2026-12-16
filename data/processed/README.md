# data/processed

Datasets converted to the unified sample schema (`src/datasets/schema.py`) by `scripts/prepare_datasets.py`. Git-ignored except this file.

- `public/<dataset>/`: processed open data.
- `restricted/<dataset>/`: processed credentialed data. Written only in an authorized local environment (`MEDGUARD_AUTHORIZED_RESTRICTED_ENV=1`); never committed, never opened by AI assistants.
