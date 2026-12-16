# data/synthetic_fixtures

**Artificial** miniature copies of every dataset layout, used only to test the adapters, the validator and the restricted-data guards. No real patient, image, report or label is included. Every image is a random pattern stamped "SYN", and every identifier is obviously synthetic (e.g. `syn-d0001`, subject IDs in the 99xxxxxx range, `example.invalid` URLs).

- **Regenerate:** run `scripts/make_synthetic_fixtures.py`. The output is deterministic (base seed 20261216), and `tests/test_synthetic_fixtures.py` checks that the committed copy matches the generator.
- **Injected faults:** each dataset folder has an `INJECTED_ISSUES.json` listing the deliberate defects (missing or corrupt images, duplicates, train/test overlap, malformed boxes, etc.) and the validator result each one should produce.
- **Generated output:** `_processed/` holds the output of `prepare_datasets.py --synthetic`.

Labels here are synthetic and must never be described as radiologist-verified.
