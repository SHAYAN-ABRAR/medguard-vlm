#!/usr/bin/env python
"""Generate the in-repo ARTIFICIAL fixtures used to test every dataset adapter.

Writes data/synthetic_fixtures/<dataset>/ for all eight adapters, including the
restricted ones (MIMIC-CXR-JPG, Chest ImaGenome, ReXVal, VinDr-CXR, MedVH).
Fixtures contain no real data: identifiers, texts, labels, boxes and images are
generated from a fixed seed and are placeholders for testing code paths only.
Each fixture carries SYNTHETIC_FIXTURE.txt and lists its deliberately injected
problems, with the validator status expected for each, in INJECTED_ISSUES.json.

An existing directory is replaced only if it is itself a synthetic fixture.

Examples
--------
  python scripts/make_synthetic_fixtures.py
  python scripts/make_synthetic_fixtures.py --dataset mimic_cxr_jpg
  python scripts/prepare_datasets.py --synthetic && python scripts/validate_datasets.py --synthetic
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

from src.datasets.synthetic_fixtures import BUILDERS, make_all
from src.utils.paths import SYNTHETIC_FIXTURES_DIR


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", action="append", choices=sorted(BUILDERS), help="repeatable; default: all")
    ap.add_argument("--out", default=str(SYNTHETIC_FIXTURES_DIR), help="fixture root directory")
    args = ap.parse_args(argv)
    root = Path(args.out)
    records = make_all(root, args.dataset)
    for name, rec in records.items():
        n_files = sum(1 for p in (root / name).rglob("*") if p.is_file())
        print(f"[synthetic_{name}] {n_files} files, {rec['expected_n_samples']} expected samples, "
              f"{len(rec['injected'])} injected issue(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
