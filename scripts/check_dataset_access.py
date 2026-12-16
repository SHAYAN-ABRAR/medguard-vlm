"""Check access to every registered dataset; write DATASET_ACCESS_REPORT.md and DATASET_INVENTORY.csv.

* Public datasets: probe the public endpoint (or report LOCAL_AVAILABLE when downloaded).
* PhysioNet datasets: request SHA256SUMS.txt for the configured version. Without
  configured credentials this returns 403 -> BLOCKED_PENDING_AUTHORIZATION.
  Credentials are only ever read from the environment / netrc and are never
  printed; nothing is downloaded.

Usage
  python scripts/check_dataset_access.py            # with network probes
  python scripts/check_dataset_access.py --offline  # registry + local state only
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import csv
import sys
from datetime import datetime, timezone

from src.datasets.access import AccessStatus, check_access, physionet_cli_credentials_present
from src.datasets.pipeline import raw_data_present
from src.datasets.registry import load_registry
from src.utils.paths import HANDOFF_DIR, REPO_ROOT

INVENTORY_COLUMNS = ["name", "display_name", "group", "access_category", "config_status", "access_status",
                     "http_status", "version", "license", "license_verified_from", "tasks", "download_bytes",
                     "size_verified", "local_raw_present", "project_role", "official_splits", "patient_ids",
                     "requirements", "citation_doi", "citation_verification", "detail"]

ACTIONS = {
    "BLOCKED_PENDING_AUTHORIZATION": ("Researcher: complete PhysioNet credentialing, the required CITI training and "
                                      "the project DUA, then configure credentials locally (never in chat/git) and "
                                      "re-run this check."),
    "LICENSE_UNCLEAR": "Researcher: confirm license / redistribution terms before any download.",
    "MANUAL_ACQUISITION": "Researcher: acquire manually per the source instructions.",
    "PUBLIC_UNREACHABLE": "Retry later; check network / endpoint.",
}


def _requirements(spec) -> str:
    req = spec.access_requirements or {}
    parts = []
    if req.get("credentialed_user"):
        parts.append("credentialed PhysioNet user")
    if req.get("training"):
        parts.append(f"training: {req['training']}")
    if req.get("signed_dua"):
        parts.append("signed DUA")
    return "; ".join(parts) or "none beyond license"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    reg = load_registry()
    rows = []
    for name, spec in sorted(reg.items(), key=lambda kv: (kv[1].group, kv[0])):
        if args.offline:
            local = raw_data_present(spec)
            status = ("LOCAL_AVAILABLE" if local else
                      "BLOCKED_PENDING_AUTHORIZATION" if spec.config_status.value == "blocked_pending_authorization"
                      else "NOT_CHECKED_OFFLINE")
            res = {"access_status": status, "http_status": None, "detail": "offline check (registry + local state)"}
        else:
            r = check_access(spec)
            res = {"access_status": r.status.value, "http_status": r.http_status, "detail": r.detail}
        cit = (spec.citations or [{}])[0]
        rows.append({
            "name": name, "display_name": spec.display_name, "group": spec.group,
            "access_category": spec.access_category.value, "config_status": spec.config_status.value,
            **res, "version": spec.version, "license": (spec.license or {}).get("name"),
            "license_verified_from": (spec.license or {}).get("verified_from"), "tasks": ",".join(spec.tasks),
            "download_bytes": ((spec.size or {}).get("download_bytes")
                               or (spec.size or {}).get("download_bytes_metadata_profile")),
            "size_verified": (spec.size or {}).get("verified"),
            "local_raw_present": raw_data_present(spec), "project_role": spec.raw.get("project_role", ""),
            "official_splits": (spec.splits or {}).get("official"),
            "patient_ids": (spec.identifiers or {}).get("patient_id"), "requirements": _requirements(spec),
            "citation_doi": cit.get("doi"), "citation_verification": cit.get("verification", cit.get("verified")),
        })

    HANDOFF_DIR.mkdir(parents=True, exist_ok=True)
    with open(HANDOFF_DIR / "DATASET_INVENTORY.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=INVENTORY_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in INVENTORY_COLUMNS})

    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    cli = physionet_cli_credentials_present()
    md = ["# Dataset access report", "",
          f"Generated {stamp} by `scripts/check_dataset_access.py`" + (" (offline)" if args.offline else
                                                                         " (live endpoint probes)") + ".",
          "Credentials are reported by presence only. PhysioNet CLI credentials: "
          f"{cli or 'none'}.", "",
          "| Dataset | Group | Access category | Access status | Version | License | Size (GB) | Local | Role |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        gb = f"{r['download_bytes'] / 1e9:.2f}" if r["download_bytes"] else "?"
        version = str(r["version"])[:60] + ("..." if len(str(r["version"])) > 60 else "")
        md.append(f"| {r['display_name']} | {r['group']} | {r['access_category']} | **{r['access_status']}** | "
                  f"{version} | {r['license']} | {gb} | {'yes' if r['local_raw_present'] else 'no'} | "
                  f"{r['project_role'] or '-'} |")
    md += ["", "## Details and required actions", ""]
    for r in rows:
        md.append(f"### {r['display_name']} (`{r['name']}`)")
        md.append("")
        md.append(f"- Access status: **{r['access_status']}** (HTTP {r['http_status']}). {r['detail']}")
        md.append(f"- Requirements: {r['requirements']}")
        md.append(f"- License: {r['license']} (verified from {r['license_verified_from']})")
        md.append(f"- Official splits: {r['official_splits']}; patient identifiers available: {r['patient_ids']}")
        md.append(f"- Citation DOI: {r['citation_doi']} (verification: {r['citation_verification']})")
        action = ACTIONS.get(r["access_status"])
        if action:
            md.append(f"- Action: {action}")
        md.append("")
    md += ["## Rules applied", "",
           "- No credential is requested in chat, stored in code, logs or git; PhysioNet credentials are read from "
           "the environment or `~/.netrc` only, at run time.",
           "- Public availability of files is not treated as permission to reuse: every dataset's license is "
           "recorded with its verification source.",
           "- Restricted (credentialed) datasets stay BLOCKED_PENDING_AUTHORIZATION until the researcher confirms "
           "authorization; adapters for them are tested on synthetic fixtures only.", ""]
    (HANDOFF_DIR / "DATASET_ACCESS_REPORT.md").write_text("\n".join(md), encoding="utf-8")
    for r in rows:
        print(f"{r['name']:16s} {r['access_status']:32s} http={r['http_status']}")
    print(f"wrote {(HANDOFF_DIR / 'DATASET_ACCESS_REPORT.md').relative_to(REPO_ROOT)} and DATASET_INVENTORY.csv")
    blocked = sum(r["access_status"] == AccessStatus.BLOCKED_PENDING_AUTHORIZATION.value for r in rows)
    return 0 if blocked == 0 else 3


if __name__ == "__main__":
    sys.exit(main())
