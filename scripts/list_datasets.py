"""List the dataset registry (configs/datasets/*.yaml) with access category, status and local availability.

Usage: python scripts/list_datasets.py [--json]
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
import sys

from src.datasets.pipeline import raw_data_present
from src.datasets.registry import load_registry


def rows() -> list[dict]:
    out = []
    for name, spec in sorted(load_registry().items(), key=lambda kv: (kv[1].group, kv[0])):
        out.append({
            "name": name, "group": spec.group, "access_category": spec.access_category.value,
            "config_status": spec.config_status.value, "version": spec.version,
            "license": (spec.license or {}).get("name"), "tasks": ",".join(spec.tasks),
            "download_bytes": ((spec.size or {}).get("download_bytes") or (spec.size or {}).get("expected_total_bytes")
                               or (spec.size or {}).get("download_bytes_metadata_profile")),
            "local_raw_present": raw_data_present(spec),
            "project_role": spec.raw.get("project_role", ""),
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    data = rows()
    if args.json:
        print(json.dumps(data, indent=2))
        return 0
    hdr = f"{'name':16s} {'grp':3s} {'access':20s} {'status':34s} {'local':5s} {'size_GB':>8s}  role"
    print(hdr)
    print("-" * len(hdr))
    for r in data:
        gb = f"{r['download_bytes'] / 1e9:.2f}" if r["download_bytes"] else "?"
        print(f"{r['name']:16s} {r['group']:3s} {r['access_category']:20s} {r['config_status']:34s} "
              f"{'yes' if r['local_raw_present'] else 'no':5s} {gb:>8s}  {r['project_role']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
