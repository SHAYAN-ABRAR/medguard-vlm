#!/usr/bin/env python
"""Plan and perform permitted dataset downloads.

Examples
--------
  python scripts/download_datasets.py --dry-run                 # plan every registered dataset
  python scripts/download_datasets.py --dataset vqa_rad         # download one permitted dataset
  python scripts/download_datasets.py --dataset slake --approve-large-download

Safety rules enforced here:
  * Only datasets whose registry entry is ``verified_open`` (license and
    endpoint verified) are downloaded automatically.
  * Credentialed PhysioNet datasets are downloaded only if the researcher's own
    credentials grant access; otherwise they are reported as
    BLOCKED_PENDING_AUTHORIZATION. Authentication is never bypassed.
  * Downloads larger than --max-unapproved-gb (default 2 GB) require
    --approve-large-download, and a disk-space check must pass.
  * Every file with a published checksum is verified; downloads resume.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import _bootstrap  # noqa: F401
from tqdm import tqdm

from src.datasets.access import physionet_auth
from src.datasets.download import (
    AccessBlocked, DownloadError, build_plan, download_file, download_osf_folder_zip, make_session,
    osf_top_level_folders, safe_extract, safe_join, verify_file, write_manifest,
)
from src.datasets.registry import ConfigStatus, load_registry
from src.utils.paths import HANDOFF_DIR, ensure_dir


def human(n: int | None) -> str:
    if n is None:
        return "?"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1000:
            return f"{n:.1f} {unit}"
        n /= 1000
    return f"{n:.1f} PB"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", action="append", help="dataset name (repeatable); default: all registered")
    ap.add_argument("--dry-run", action="store_true", help="plan only: list files, sizes, disk and access status")
    ap.add_argument("--approve-large-download", action="store_true",
                    help="researcher approval for downloads above --max-unapproved-gb")
    ap.add_argument("--max-unapproved-gb", type=float, default=2.0)
    ap.add_argument("--no-extract", action="store_true", help="skip archive extraction")
    ap.add_argument("--workers", type=int, default=4, help="parallel file downloads (be polite to servers)")
    ap.add_argument("--profile", help="named file subset for datasets that define profiles "
                                      "(e.g. pmc_vqa: metadata | full)")
    ap.add_argument("--files-from", help="download only the relative paths listed in this file, one per line "
                                         "(written by build_matched_pairs.py or plan_fresh_data.py)")
    ap.add_argument("--into", help="store the files in this registered dataset's folder (images that another dataset refers to)")
    ap.add_argument("--plan-out", default=str(HANDOFF_DIR / "DOWNLOAD_PLAN_DRY_RUN.json"),
                    help="where to write the aggregate dry-run plan (no sample-level data)")
    args = ap.parse_args(argv)

    registry = load_registry()
    names = args.dataset or sorted(registry)
    unknown = [n for n in names if n not in registry]
    if unknown:
        ap.error(f"unknown dataset(s): {unknown}; known: {sorted(registry)}")

    max_bytes = int(args.max_unapproved_gb * 1e9)
    only = set(Path(args.files_from).read_text(encoding="utf-8").split()) if args.files_from else None
    if only is not None and len(names) != 1:
        ap.error("--files-from needs exactly one --dataset")
    plans = []
    exit_code = 0
    for name in names:
        spec = registry[name]
        provider = spec.source.get("provider")
        raw_dir = registry[args.into].raw_dir if args.into else spec.raw_dir
        auth = physionet_auth() if provider == "physionet" else None
        session = make_session(auth)
        profile = args.profile if (args.profile and spec.source.get("profiles")) else None
        plan = build_plan(name, spec.source, raw_dir, session, max_bytes, profile=profile, only=only)
        if spec.config_status in (ConfigStatus.LICENSE_UNCLEAR, ConfigStatus.NOT_VERIFIED) and not plan.blocked_reason:
            plan.blocked_reason = f"registry status '{spec.config_status.value}': download disabled until verified"
        if spec.config_status == ConfigStatus.REQUIRES_APPROVAL_LARGE_DOWNLOAD:
            plan.requires_approval = True
        plans.append(plan.summary() | {"display_name": spec.display_name,
                                        "access_category": spec.access_category.value,
                                        "config_status": spec.config_status.value})
        print(f"\n== {spec.display_name} ({name}) | provider={provider} | access={spec.access_category.value}")
        print(f"   files={len(plan.files)} total={human(plan.total_bytes)} present={human(plan.present_verified_bytes)} "
              f"remaining={human(plan.remaining_bytes)} free_disk={human(plan.free_bytes)} "
              f"disk_ok={plan.disk_ok} requires_approval={plan.requires_approval}")
        if plan.blocked_reason:
            print(f"   BLOCKED: {plan.blocked_reason}")
        for note in plan.notes:
            print(f"   note: {note}")

        if args.dry_run or plan.blocked_reason:
            continue
        if spec.config_status not in (ConfigStatus.VERIFIED_OPEN, ConfigStatus.REQUIRES_APPROVAL_LARGE_DOWNLOAD) \
                and provider != "physionet":
            print("   skipped: registry status does not permit automatic download")
            continue
        if plan.requires_approval and not args.approve_large_download:
            print(f"   skipped: {human(plan.total_bytes)} exceeds the unapproved limit; rerun with "
                  "--approve-large-download after researcher approval")
            exit_code = max(exit_code, 2)
            continue
        if not plan.disk_ok:
            print("   skipped: insufficient disk space")
            exit_code = max(exit_code, 2)
            continue

        ensure_dir(raw_dir)
        results: dict[str, str] = {}
        local = threading.local()

        # OSF throttles anonymous per-file downloads (HTTP 429): fetch configured
        # folders as one zip and verify each member against the API hashes.
        pending = [rf for rf in plan.files if not verify_file(safe_join(raw_dir, rf.relative_path), rf)[0]]
        if provider == "osf" and spec.source.get("osf_zip_folders"):
            folders = osf_top_level_folders(spec.source["osf_node"], session)
            for folder in spec.source["osf_zip_folders"]:
                members = [rf for rf in pending if rf.relative_path.startswith(folder + "/")]
                if members and folder in folders:
                    try:
                        results.update(download_osf_folder_zip(spec.source["osf_node"], folder, folders[folder],
                                                               members, raw_dir, session))
                    except Exception as exc:  # noqa: BLE001 - fall back to per-file downloads
                        print(f"   folder zip failed ({type(exc).__name__}); falling back to per-file downloads")
        plan_files = [rf for rf in pending if not results.get(rf.relative_path, "").startswith("downloaded")]
        for rf in plan.files:
            if rf not in pending:
                results[rf.relative_path] = "verified_existing"

        def fetch(rf, bar):
            if not hasattr(local, "session"):
                local.session = make_session(auth)  # one session per worker thread
            return download_file(rf, raw_dir, local.session, progress=bar.update)

        with tqdm(total=plan.remaining_bytes or None, unit="B", unit_scale=True, desc=name) as bar, \
                ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = {pool.submit(fetch, rf, bar): rf for rf in plan_files}
            for fut in as_completed(futures):
                rf = futures[fut]
                try:
                    results[rf.relative_path] = fut.result()
                except AccessBlocked as exc:
                    results[rf.relative_path] = f"blocked: {exc}"
                    exit_code = max(exit_code, 3)
                except DownloadError as exc:
                    results[rf.relative_path] = f"failed: {exc}"
                    exit_code = max(exit_code, 1)
        if any(v.startswith("blocked") for v in results.values()):
            print("   BLOCKED_PENDING_AUTHORIZATION: remote denied access for at least one file")
        failed = {k: v for k, v in results.items() if not (v.startswith("downloaded") or v.startswith("verified"))}
        if not args.no_extract:
            for rf in plan.files:
                if rf.extract and rf.relative_path not in failed:
                    archive = safe_join(raw_dir, rf.relative_path)
                    n = safe_extract(archive, archive.parent)  # extract next to the archive
                    results[rf.relative_path] += f"; extracted {n} files"
        manifest = write_manifest(raw_dir, name, spec.version, spec.source, results, plan,
                                  *([f"_download_manifest_{name}.json"] if args.into else []))   # keep the host dataset's own record
        ok = len(results) - len(failed)
        print(f"   done: {ok}/{len(plan.files)} files verified; {len(failed)} failed; manifest: {manifest.name}")

    if args.dry_run:
        ensure_dir(HANDOFF_DIR)
        with open(args.plan_out, "w", encoding="utf-8") as fh:
            json.dump({"note": "Aggregate download plan; contains no sample-level data.", "plans": plans}, fh, indent=2)
        print(f"\nDry-run plan written to {args.plan_out}")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
