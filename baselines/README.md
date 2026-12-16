# baselines

Baseline definitions and their status are in `configs/baselines/` (B0 to B5). The baselines that ran in the pilot (B0 and B1) are scored in `src/adaptive_inference/policies.py`. B2 (discrete semantic entropy) is in `src/uncertainty/semantic_entropy.py` (unit-tested, not yet run). This package is reserved for B3 to B5 adapters. No published method has been reproduced yet; see `configs/baselines/b5_published_methods.yaml` for why.
