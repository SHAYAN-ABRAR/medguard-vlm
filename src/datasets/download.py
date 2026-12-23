"""Dataset acquisition: dry-run planning, disk checks, resumable downloads,
checksum verification and safe archive extraction.

Supported providers (``source.provider`` in the dataset YAML):

* ``osf``          – Open Science Framework API listing with per-file hashes.
* ``http``         – explicit file URLs listed in the config.
* ``huggingface``  – a pinned revision of a Hugging Face repository.
* ``physionet``    – credentialed PhysioNet projects (SHA256SUMS.txt based).
                     Requires the researcher's own credentials and approval;
                     never bypasses authentication.

Large downloads (default > 2 GiB) are refused unless explicitly approved.
"""

from __future__ import annotations

import json
import shutil
import tarfile
import time
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from fnmatch import fnmatch
from pathlib import Path, PurePosixPath
from typing import Any, Callable

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from ..utils.hashing import file_digest
from ..utils.log import get_logger

log = get_logger("medguard.download")

USER_AGENT = "MedGuard-VLM-research-downloader/0.1"
DEFAULT_MAX_UNAPPROVED_BYTES = 2 * 1024**3   # 2 GiB
DISK_SAFETY_FACTOR = 2.5                     # archive + extracted copy + slack
MIN_FREE_AFTER_BYTES = 5 * 1024**3           # always leave 5 GiB free
MANIFEST_NAME = "_download_manifest.json"


class DownloadError(RuntimeError):
    pass


class AccessBlocked(DownloadError):
    """Raised when the remote denies access (missing credentials/DUA/training)."""


@dataclass
class RemoteFile:
    relative_path: str
    url: str
    size: int | None = None
    sha256: str | None = None
    md5: str | None = None
    extract: bool = False


@dataclass
class DownloadPlan:
    dataset: str
    provider: str
    target_dir: str
    files: list[RemoteFile]
    total_bytes: int
    unknown_size_files: int
    present_verified_bytes: int
    remaining_bytes: int
    free_bytes: int
    required_free_bytes: int
    disk_ok: bool
    requires_approval: bool
    blocked_reason: str | None = None
    notes: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        d = asdict(self)
        d["n_files"] = len(self.files)
        d.pop("files")
        return d


# ---------------------------------------------------------------------------
# HTTP session
# ---------------------------------------------------------------------------
def make_session(auth: tuple[str, str] | None = None) -> requests.Session:
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    retry = Retry(total=5, backoff_factor=1.0, status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=frozenset({"GET", "HEAD"}))
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.mount("http://", HTTPAdapter(max_retries=retry))
    if auth:
        session.auth = auth  # never logged
    return session


# ---------------------------------------------------------------------------
# Provider listings
# ---------------------------------------------------------------------------
def _matches(name: str, patterns: list[str] | None) -> bool:
    """fnmatch-style include filter (``*`` also matches ``/``); no patterns = all."""
    if not patterns:
        return True
    return any(fnmatch(name, p) for p in patterns)


def _folder_wanted(folder: str, patterns: list[str] | None) -> bool:
    if not patterns:
        return True
    return any(p == folder or p.startswith(folder + "/") for p in patterns)


def list_osf_files(node: str, session: requests.Session, include: list[str] | None = None) -> list[RemoteFile]:
    """Recursively list an OSF project's osfstorage files with their hashes."""
    out: list[RemoteFile] = []

    def walk(url: str, prefix: str) -> None:
        while url:
            resp = session.get(url, timeout=60)
            resp.raise_for_status()
            payload = resp.json()
            for item in payload["data"]:
                attrs = item["attributes"]
                rel = f"{prefix}{attrs['name']}"
                if attrs["kind"] == "folder":
                    if not _folder_wanted(rel, include):
                        continue
                    sub = item["relationships"]["files"]["links"]["related"]["href"]
                    walk(sub, rel + "/")
                else:
                    if not _matches(rel, include):
                        continue
                    hashes = (attrs.get("extra") or {}).get("hashes") or {}
                    out.append(RemoteFile(relative_path=rel, url=item["links"]["download"], size=attrs.get("size"),
                                          sha256=hashes.get("sha256"), md5=hashes.get("md5")))
            url = payload["links"].get("next")

    walk(f"https://api.osf.io/v2/nodes/{node}/files/osfstorage/?page[size]=100", "")
    return out


def osf_top_level_folders(node: str, session: requests.Session) -> dict[str, str]:
    """Map top-level OSF folder names to their osfstorage paths (one API call)."""
    resp = session.get(f"https://api.osf.io/v2/nodes/{node}/files/osfstorage/?page[size]=100", timeout=60)
    resp.raise_for_status()
    return {it["attributes"]["name"]: it["attributes"]["path"]
            for it in resp.json()["data"] if it["attributes"]["kind"] == "folder"}


def download_osf_folder_zip(node: str, folder_name: str, folder_path: str, files: list[RemoteFile],
                            target_dir: Path, session: requests.Session) -> dict[str, str]:
    """Fetch an OSF folder as one zip (avoids per-file rate limits), then verify
    every member against the per-file hashes from the API listing."""
    url = f"https://files.osf.io/v1/resources/{node}/providers/osfstorage{folder_path}?zip="
    work = target_dir / "_tmp_osf_zip"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    archive = work / "folder.zip"
    with session.get(url, stream=True, timeout=300) as resp:
        resp.raise_for_status()
        with open(archive, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
    extract_dir = work / "extract"
    safe_extract(archive, extract_dir)
    by_name = {p.name: p for p in extract_dir.rglob("*") if p.is_file()}
    results: dict[str, str] = {}
    for rf in files:
        src = by_name.get(PurePosixPath(rf.relative_path).name)
        if src is None:
            results[rf.relative_path] = "missing_in_zip"
            continue
        ok, why = verify_file(src, rf)
        if not ok:
            results[rf.relative_path] = f"zip_member_failed ({why})"
            continue
        dest = safe_join(target_dir, rf.relative_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dest))
        results[rf.relative_path] = f"downloaded_via_folder_zip ({why})"
    shutil.rmtree(work)
    log.info("OSF folder zip '%s': %d/%d files verified", folder_name,
             sum(v.startswith("downloaded") for v in results.values()), len(files))
    return results


def list_http_files(file_specs: list[dict[str, Any]], session: requests.Session) -> list[RemoteFile]:
    out = []
    for spec in file_specs:
        size = spec.get("size")
        if size is None:
            try:
                head = session.head(spec["url"], allow_redirects=True, timeout=60)
                if head.ok and head.headers.get("Content-Length"):
                    size = int(head.headers["Content-Length"])
            except requests.RequestException:
                size = None
        out.append(RemoteFile(relative_path=spec["relative_path"], url=spec["url"], size=size,
                              sha256=spec.get("sha256"), md5=spec.get("md5"), extract=bool(spec.get("extract"))))
    return out


def list_hf_files(repo_id: str, repo_type: str, revision: str, allow_patterns: list[str] | None,
                  extract_patterns: list[str] | None = None) -> list[RemoteFile]:
    """List files of a pinned Hugging Face repo revision with sizes and LFS SHA-256."""
    from huggingface_hub import HfApi, hf_hub_url

    api = HfApi()
    out = []
    for entry in api.list_repo_tree(repo_id, repo_type=repo_type, revision=revision, recursive=True):
        path = getattr(entry, "path", None)
        if path is None or not hasattr(entry, "size"):
            continue  # folders
        if allow_patterns and not any(fnmatch(path, p) for p in allow_patterns):
            continue
        lfs = getattr(entry, "lfs", None)
        sha = None
        if lfs is not None:
            sha = getattr(lfs, "sha256", None) or (lfs.get("sha256") if isinstance(lfs, dict) else None)
        out.append(RemoteFile(relative_path=path, url=hf_hub_url(repo_id, path, repo_type=repo_type, revision=revision),
                              size=entry.size, sha256=sha,
                              extract=bool(extract_patterns and any(fnmatch(path, p) for p in extract_patterns))))
    return out


def list_physionet_files(slug: str, version: str, session: requests.Session) -> list[RemoteFile]:
    """Parse SHA256SUMS.txt of a PhysioNet project (requires authorized session)."""
    base = f"https://physionet.org/files/{slug}/{version}/"
    resp = session.get(base + "SHA256SUMS.txt", timeout=60)
    if resp.status_code in (401, 403) or "text/html" in resp.headers.get("Content-Type", ""):
        raise AccessBlocked(f"PhysioNet denied access to {slug}/{version} (HTTP {resp.status_code}). "
                            "Credentialed access, required training and the signed DUA are needed.")
    resp.raise_for_status()
    out = []
    for line in resp.text.splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2:
            sha, rel = parts
            out.append(RemoteFile(relative_path=rel.lstrip("*"), url=base + rel.lstrip("*"), sha256=sha.lower()))
    return out


# ---------------------------------------------------------------------------
# Verification / safety
# ---------------------------------------------------------------------------
def safe_join(root: Path, relative: str) -> Path:
    """Join a remote relative path to ``root`` refusing traversal/absolute paths."""
    pure = PurePosixPath(relative.replace("\\", "/"))
    if pure.is_absolute() or ".." in pure.parts or (pure.parts and ":" in pure.parts[0]):
        raise DownloadError(f"Unsafe path from remote listing: {relative!r}")
    dest = (root / Path(*pure.parts)).resolve()
    # component-wise containment (a string-prefix test would accept sibling dirs such as root + "2")
    if not dest.is_relative_to(root.resolve()):
        raise DownloadError(f"Path escapes target directory: {relative!r}")
    return dest


def verify_file(path: Path, rf: RemoteFile) -> tuple[bool, str]:
    if not path.exists():
        return False, "missing"
    if rf.size is not None and path.stat().st_size != rf.size:
        return False, f"size mismatch ({path.stat().st_size} != {rf.size})"
    if rf.sha256:
        digest = file_digest(path, "sha256")
        return (digest == rf.sha256.lower(), "sha256 ok" if digest == rf.sha256.lower() else "sha256 mismatch")
    if rf.md5:
        digest = file_digest(path, "md5")
        return (digest == rf.md5.lower(), "md5 ok" if digest == rf.md5.lower() else "md5 mismatch")
    return True, "size-only verification (no checksum published)"


def check_disk(target_dir: Path, remaining_bytes: int, has_archives: bool) -> tuple[int, int, bool]:
    probe = target_dir
    while not probe.exists():
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    factor = DISK_SAFETY_FACTOR if has_archives else 1.1
    required = int(remaining_bytes * factor) + MIN_FREE_AFTER_BYTES
    return free, required, free >= required


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------
def build_plan(dataset: str, source: dict[str, Any], target_dir: Path, session: requests.Session,
               max_unapproved_bytes: int = DEFAULT_MAX_UNAPPROVED_BYTES, profile: str | None = None,
               only: set[str] | None = None) -> DownloadPlan:
    """``only``: relative paths to keep (an image list); the size is then estimated from the average file size."""
    provider = source.get("provider", "manual")
    notes: list[str] = []
    if profile:
        profiles = source.get("profiles") or {}
        if profile not in profiles:
            raise DownloadError(f"{dataset}: unknown profile '{profile}'; available: {sorted(profiles)}")
        source = dict(source)
        source["allow_patterns"] = profiles[profile]
        source["include"] = profiles[profile]
        notes.append(f"profile '{profile}'")
    blocked: str | None = None
    files: list[RemoteFile] = []
    try:
        if provider == "osf":
            files = list_osf_files(source["osf_node"], session, source.get("include"))
        elif provider == "http":
            files = list_http_files(source.get("files", []), session)
        elif provider == "huggingface":
            files = list_hf_files(source["repo_id"], source.get("repo_type", "dataset"), source["revision"],
                                  source.get("allow_patterns"), source.get("extract_patterns"))
        elif provider == "physionet":
            files = list_physionet_files(source["slug"], source["version"], session)
        else:
            blocked = f"provider '{provider}' requires manual acquisition (see dataset config notes)"
    except AccessBlocked as exc:
        blocked = f"BLOCKED_PENDING_AUTHORIZATION: {exc}"
    except requests.RequestException as exc:
        blocked = f"endpoint unreachable: {type(exc).__name__}: {exc}"

    cfg_bytes = source.get("expected_total_bytes") or 0
    if only is not None and files:
        wanted = {p.lower() for p in only}                       # releases differ in folder capitalisation (Train/ or train/)
        kept = [f for f in files if f.relative_path.lower() in wanted]
        notes.append(f"file list: {len(kept)} of {len(only)} requested files exist in the release")
        cfg_bytes, files = cfg_bytes * len(kept) / len(files), kept
    total = sum(f.size or 0 for f in files)
    unknown = sum(1 for f in files if f.size is None)
    if unknown:
        notes.append(f"{unknown} file(s) without published size; disk estimate uses config size if provided")
        total = max(total, int(cfg_bytes))
    present = 0
    for f in files:
        dest = safe_join(target_dir, f.relative_path)
        if dest.exists() and f.size is not None and dest.stat().st_size == f.size:
            present += f.size
    remaining = max(total - present, 0)
    has_archives = any(f.extract for f in files)
    free, required, disk_ok = check_disk(target_dir, remaining, has_archives)
    if not disk_ok:
        notes.append(f"insufficient disk: free {free/1e9:.1f} GB < required {required/1e9:.1f} GB")
    return DownloadPlan(dataset=dataset, provider=provider, target_dir=str(target_dir), files=files,
                        total_bytes=total, unknown_size_files=unknown, present_verified_bytes=present,
                        remaining_bytes=remaining, free_bytes=free, required_free_bytes=required,
                        disk_ok=disk_ok, requires_approval=total > max_unapproved_bytes,
                        blocked_reason=blocked, notes=notes)


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def download_file(rf: RemoteFile, target_dir: Path, session: requests.Session, retries: int = 4,
                  progress: Callable[[int], None] | None = None) -> str:
    """Download one file with resume support; verify checksum; atomic rename."""
    dest = safe_join(target_dir, rf.relative_path)
    ok, why = verify_file(dest, rf)
    if ok:
        return f"verified_existing ({why})"
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last_error = ""
    for attempt in range(1, retries + 1):
        offset = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with session.get(rf.url, stream=True, timeout=120, headers=headers, allow_redirects=True) as resp:
                if resp.status_code in (401, 403):
                    raise AccessBlocked(f"HTTP {resp.status_code} for {rf.relative_path}")
                if resp.status_code == 416:  # range not satisfiable -> already complete
                    pass
                else:
                    resp.raise_for_status()
                    mode = "ab" if (offset and resp.status_code == 206) else "wb"
                    with open(part, mode) as fh:
                        for chunk in resp.iter_content(chunk_size=1 << 20):
                            if chunk:
                                fh.write(chunk)
                                if progress:
                                    progress(len(chunk))
            ok, why = verify_file(part, rf)
            if ok:
                part.replace(dest)
                return f"downloaded ({why})"
            last_error = why
            part.unlink(missing_ok=True)  # corrupt -> restart from zero
        except AccessBlocked:
            raise
        except (requests.RequestException, OSError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        time.sleep(min(2 ** attempt, 30))
    raise DownloadError(f"Failed to download {rf.relative_path}: {last_error}")


JUNK_ARCHIVE_PREFIXES = ("__MACOSX/",)
JUNK_ARCHIVE_NAMES = {".DS_Store", "Thumbs.db", "desktop.ini"}


def _is_archive_junk(name: str) -> bool:
    """macOS resource forks / OS metadata files that are not dataset content."""
    norm = name.replace("\\", "/").lstrip("./")
    return norm.startswith(JUNK_ARCHIVE_PREFIXES) or "/__MACOSX/" in f"/{norm}" or norm.rsplit("/", 1)[-1] in JUNK_ARCHIVE_NAMES


def safe_extract(archive: Path, dest_dir: Path, max_total_bytes: int = 64 * 1024**3,
                 max_members: int = 2_000_000) -> int:
    """Extract zip/tar archives refusing traversal, absolute paths, links and bombs.

    OS metadata (``__MACOSX/``, ``.DS_Store``, ``Thumbs.db``) is skipped - but
    still path-checked first, so a malicious junk entry still aborts extraction.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    root = dest_dir.resolve()
    count = 0
    total = 0
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            infos = zf.infolist()
            if len(infos) > max_members:
                raise DownloadError("archive has too many members")
            for info in infos:
                mode = (info.external_attr >> 16) & 0o170000
                if mode == 0o120000:
                    raise DownloadError(f"symlink in archive refused: {info.filename}")
                target = safe_join(root, info.filename)
                if _is_archive_junk(info.filename):
                    continue
                total += info.file_size
                if total > max_total_bytes:
                    raise DownloadError("archive expands beyond the allowed size (possible zip bomb)")
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
                count += 1
        return count
    if tarfile.is_tarfile(archive):
        with tarfile.open(archive) as tf:
            members = tf.getmembers()
            if len(members) > max_members:
                raise DownloadError("archive has too many members")
            for m in members:
                if m.issym() or m.islnk() or m.isdev():
                    raise DownloadError(f"link/device in archive refused: {m.name}")
                safe_join(root, m.name)
                total += m.size
                if total > max_total_bytes:
                    raise DownloadError("archive expands beyond the allowed size")
            members = [m for m in members if not _is_archive_junk(m.name)]
            tf.extractall(root, members=members, filter="data")
            count = sum(1 for m in members if m.isfile())
        return count
    raise DownloadError(f"Unsupported archive format: {archive.name}")


def write_manifest(target_dir: Path, dataset: str, version: str, source: dict[str, Any],
                   results: dict[str, str], plan: DownloadPlan, file_name: str = MANIFEST_NAME) -> Path:
    manifest = {
        "dataset": dataset,
        "version": version,
        "provider": plan.provider,
        "source": {k: v for k, v in source.items() if k not in {"auth", "token"}},
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_files": len(plan.files),
        "total_bytes": plan.total_bytes,
        "files": [
            {"relative_path": f.relative_path, "size": f.size, "sha256": f.sha256, "md5": f.md5,
             "status": results.get(f.relative_path, "not_attempted")}
            for f in plan.files
        ],
    }
    path = target_dir / file_name
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return path
