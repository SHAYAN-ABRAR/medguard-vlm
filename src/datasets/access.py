"""Dataset access checks.

* Public datasets: verify that the official endpoint responds.
* Credentialed PhysioNet datasets: detect whether credentials are configured
  (environment variables or a ~/.netrc entry) WITHOUT reading or printing their
  values, then probe the project's SHA256SUMS.txt. HTTP 401/403 (or an HTML
  login page) means BLOCKED_PENDING_AUTHORIZATION.

This module never prompts for, prints, logs or stores credentials.
"""

from __future__ import annotations

import enum
import json
import netrc
import os
from dataclasses import dataclass
from pathlib import Path

import requests

from .download import MANIFEST_NAME, make_session
from .registry import DatasetSpec

PHYSIONET_HOST = "physionet.org"


class AccessStatus(str, enum.Enum):
    LOCAL_AVAILABLE = "LOCAL_AVAILABLE"                       # downloaded + manifest present
    PUBLIC_REACHABLE = "PUBLIC_REACHABLE"                     # open source endpoint responds
    PUBLIC_UNREACHABLE = "PUBLIC_UNREACHABLE"                 # network/endpoint problem
    AUTHORIZED = "AUTHORIZED"                                 # credentialed access confirmed
    BLOCKED_PENDING_AUTHORIZATION = "BLOCKED_PENDING_AUTHORIZATION"
    MANUAL_ACQUISITION = "MANUAL_ACQUISITION"                 # no automated endpoint
    LICENSE_UNCLEAR = "LICENSE_UNCLEAR"


@dataclass
class AccessCheckResult:
    dataset: str
    access_category: str
    status: AccessStatus
    http_status: int | None
    credentials_configured: bool | None
    credential_source: str | None
    local_files_present: bool
    detail: str


def physionet_cli_credentials_present() -> str | None:
    """Presence of credentials for the official `physionet` CLI (MIT-LCP), never their values.

    Returns "env_token" (PHYSIONET_TOKEN set), "cli_credentials_file"
    (%APPDATA%/physionet/credentials.json on Windows, ~/.config/physionet/credentials.json
    elsewhere) or None. These credentials are for the CLI's own login flow; this
    module does not read them and does not use them for HTTP requests.
    """
    if os.environ.get("PHYSIONET_TOKEN"):
        return "env_token"
    candidates = []
    if os.environ.get("APPDATA"):
        candidates.append(Path(os.environ["APPDATA"]) / "physionet" / "credentials.json")
    candidates.append(Path.home() / ".config" / "physionet" / "credentials.json")
    if any(c.exists() for c in candidates):
        return "cli_credentials_file"
    return None


def physionet_credentials_source() -> str | None:
    """Return where PhysioNet HTTP credentials are configured ("env"/"netrc") or None.

    Only presence is checked; values are never returned or printed. CLI token
    credentials are reported separately (physionet_cli_credentials_present).
    """
    if os.environ.get("PHYSIONET_USERNAME") and os.environ.get("PHYSIONET_PASSWORD"):
        return "env"
    for name in (".netrc", "_netrc"):
        path = Path.home() / name
        if path.exists():
            try:
                if netrc.netrc(str(path)).authenticators(PHYSIONET_HOST):
                    return "netrc"
            except (netrc.NetrcParseError, OSError):
                return None
    return None


def physionet_auth() -> tuple[str, str] | None:
    """Credentials tuple for requests (in-memory only, never logged)."""
    if os.environ.get("PHYSIONET_USERNAME") and os.environ.get("PHYSIONET_PASSWORD"):
        return os.environ["PHYSIONET_USERNAME"], os.environ["PHYSIONET_PASSWORD"]
    for name in (".netrc", "_netrc"):
        path = Path.home() / name
        if path.exists():
            try:
                auth = netrc.netrc(str(path)).authenticators(PHYSIONET_HOST)
            except (netrc.NetrcParseError, OSError):
                return None
            if auth and auth[0] and auth[2]:
                return auth[0], auth[2]
    return None


def _local_present(spec: DatasetSpec) -> bool:
    return (spec.raw_dir / MANIFEST_NAME).exists()


def _local_detail(spec: DatasetSpec) -> str:
    """Say what is on disk, so a partial download is never reported as the whole dataset.

    Datasets with download profiles (e.g. PMC-VQA: ``metadata`` = question tables,
    ``full`` = tables + image archives) are compared against their largest profile.
    """
    try:
        manifest = json.loads((spec.raw_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "Downloaded; see _download_manifest.json"
    have = {Path(str(f.get("relative_path", ""))).name for f in manifest.get("files", [])}
    profiles = spec.source.get("profiles") or {}
    largest = max(profiles.values(), key=len, default=[])
    missing = [name for name in largest if Path(name).name not in have]
    if missing:
        return (f"PARTIAL download: {len(have)} file(s) present; not downloaded: {', '.join(missing)} "
                f"(see _download_manifest.json)")
    return "Downloaded; see _download_manifest.json"


def check_access(spec: DatasetSpec, session: requests.Session | None = None, timeout: int = 30) -> AccessCheckResult:
    source = spec.source
    provider = source.get("provider", "manual")
    local = _local_present(spec)
    category = spec.access_category.value

    if spec.config_status.value == "license_unclear":
        return AccessCheckResult(spec.name, category, AccessStatus.LICENSE_UNCLEAR, None, None, None, local,
                                 "License/redistribution terms not yet confirmed; download disabled.")

    if provider == "physionet":
        cred_source = physionet_credentials_source()
        auth = physionet_auth() if cred_source else None
        sess = session or make_session(auth)
        url = f"https://physionet.org/files/{source['slug']}/{source['version']}/SHA256SUMS.txt"
        try:
            resp = sess.get(url, timeout=timeout, stream=True)
            code = resp.status_code
            ctype = resp.headers.get("Content-Type", "")
            resp.close()
        except requests.RequestException as exc:
            return AccessCheckResult(spec.name, category, AccessStatus.PUBLIC_UNREACHABLE, None,
                                     cred_source is not None, cred_source, local,
                                     f"PhysioNet unreachable: {type(exc).__name__}")
        if code == 200 and "text/html" not in ctype:
            return AccessCheckResult(spec.name, category, AccessStatus.AUTHORIZED, code, True, cred_source,
                                     local, "Credentialed access confirmed for this project version.")
        cli = physionet_cli_credentials_present()
        if cred_source is None and cli:
            reason = (f"physionet CLI credentials present ({cli}); not used for this HTTP probe - verify locally with "
                      f"`physionet access {source['slug']}`")
        else:
            reason = ("no PhysioNet credentials configured locally" if cred_source is None
                      else "credentials configured but access denied (check credentialing, training and signed DUA)")
        return AccessCheckResult(spec.name, category, AccessStatus.BLOCKED_PENDING_AUTHORIZATION, code,
                                 cred_source is not None, cred_source, local, reason)

    if local:
        return AccessCheckResult(spec.name, category, AccessStatus.LOCAL_AVAILABLE, None, None, None, True,
                                 _local_detail(spec))

    probe = source.get("probe_url") or source.get("landing_page")
    if not probe:
        return AccessCheckResult(spec.name, category, AccessStatus.MANUAL_ACQUISITION, None, None, None, local,
                                 "No automated endpoint configured.")
    sess = session or make_session()
    try:
        resp = sess.get(probe, timeout=timeout, stream=True, allow_redirects=True)
        code = resp.status_code
        resp.close()
    except requests.RequestException as exc:
        return AccessCheckResult(spec.name, category, AccessStatus.PUBLIC_UNREACHABLE, None, None, None, local,
                                 f"{type(exc).__name__}")
    status = AccessStatus.PUBLIC_REACHABLE if code < 400 else AccessStatus.PUBLIC_UNREACHABLE
    return AccessCheckResult(spec.name, category, status, code, None, None, local, f"probe {probe}")
