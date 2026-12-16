"""Access probing and privacy helpers: presence-only credential checks, no secret leakage.

All network calls are replaced by fake sessions. Every credential below is a fake
string made up for the test.
"""

from __future__ import annotations

import logging

import pytest

from src.datasets import access
from src.datasets.access import AccessStatus, check_access, physionet_cli_credentials_present
from src.datasets.registry import load_registry
from src.utils import privacy
from src.utils.privacy import (
    AUTHORIZED_ENV_VAR, RedactingFilter, RestrictedDataError, aggregate_only, assert_restricted_processing_authorized,
    disable_telemetry, redact_secrets,
)

FAKE_USER, FAKE_PASS, FAKE_TOKEN = "fake-user", "fake-pass-3141", "fake-token-2718"


class _Resp:
    def __init__(self, status, ctype="text/plain"):
        self.status_code = status
        self.headers = {"Content-Type": ctype}

    def close(self):
        pass


class _Session:
    def __init__(self, status, ctype="text/plain"):
        self.status, self.ctype, self.urls = status, ctype, []

    def get(self, url, **kw):
        self.urls.append(url)
        return _Resp(self.status, self.ctype)


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    for var in ("PHYSIONET_USERNAME", "PHYSIONET_PASSWORD", "PHYSIONET_TOKEN", AUTHORIZED_ENV_VAR):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setattr(access.Path, "home", classmethod(lambda cls: tmp_path / "home"))
    return tmp_path


@pytest.fixture(scope="module")
def registry():
    return load_registry()


def _no_secret(result) -> None:
    text = repr(result)
    for secret in (FAKE_USER, FAKE_PASS, FAKE_TOKEN):
        assert secret not in text


# ---------------------------------------------------------------------------
# credential presence (never values)
# ---------------------------------------------------------------------------
def test_cli_credentials_presence_only(clean_env, monkeypatch):
    assert physionet_cli_credentials_present() is None
    cred = clean_env / "appdata" / "physionet" / "credentials.json"
    cred.parent.mkdir(parents=True)
    cred.write_text('{"token": "%s"}' % FAKE_TOKEN, encoding="utf-8")
    assert physionet_cli_credentials_present() == "cli_credentials_file"
    monkeypatch.setenv("PHYSIONET_TOKEN", FAKE_TOKEN)
    assert physionet_cli_credentials_present() == "env_token"


def test_http_credentials_source_reports_presence_only(clean_env, monkeypatch):
    assert access.physionet_credentials_source() is None
    monkeypatch.setenv("PHYSIONET_USERNAME", FAKE_USER)
    monkeypatch.setenv("PHYSIONET_PASSWORD", FAKE_PASS)
    assert access.physionet_credentials_source() == "env"


@pytest.mark.parametrize("status,ctype,expected", [
    (403, "text/html", AccessStatus.BLOCKED_PENDING_AUTHORIZATION),
    (200, "text/html; charset=utf-8", AccessStatus.BLOCKED_PENDING_AUTHORIZATION),  # login page, not the file
    (200, "text/plain", AccessStatus.AUTHORIZED),
])
def test_physionet_probe_outcomes_never_echo_credentials(clean_env, monkeypatch, registry, status, ctype, expected):
    monkeypatch.setenv("PHYSIONET_USERNAME", FAKE_USER)
    monkeypatch.setenv("PHYSIONET_PASSWORD", FAKE_PASS)
    session = _Session(status, ctype)
    result = check_access(registry["mimic_cxr_jpg"], session=session)
    assert result.status == expected
    assert result.credential_source == "env" and result.credentials_configured is True
    assert session.urls and session.urls[0].endswith("/SHA256SUMS.txt")
    _no_secret(result)


def test_physionet_probe_mentions_cli_without_using_it(clean_env, monkeypatch, registry):
    monkeypatch.setenv("PHYSIONET_TOKEN", FAKE_TOKEN)
    result = check_access(registry["mimic_cxr_jpg"], session=_Session(403))
    assert result.status == AccessStatus.BLOCKED_PENDING_AUTHORIZATION
    assert "physionet access" in result.detail and result.credentials_configured is False
    _no_secret(result)


def test_public_probe_status(clean_env, registry, monkeypatch):
    spec = registry["slake"]
    monkeypatch.setattr(access, "_local_present", lambda s: False)
    assert check_access(spec, session=_Session(200)).status == AccessStatus.PUBLIC_REACHABLE
    assert check_access(spec, session=_Session(503)).status == AccessStatus.PUBLIC_UNREACHABLE


def test_local_detail_flags_partial_downloads(registry, monkeypatch, tmp_path):
    """A smaller download profile (PMC-VQA question tables, no images) must be reported as partial."""
    import json

    from src.datasets import registry as registry_module
    spec = registry["pmc_vqa"]
    monkeypatch.setattr(registry_module, "dataset_raw_dir", lambda name, restricted: tmp_path / name)
    spec.raw_dir.mkdir(parents=True)
    manifest_path = spec.raw_dir / access.MANIFEST_NAME
    for profile, partial in (("metadata", True), ("full", False)):
        files = [{"relative_path": name} for name in spec.source["profiles"][profile]]
        manifest_path.write_text(json.dumps({"files": files}), encoding="utf-8")
        result = check_access(spec, session=_Session(200))
        assert result.status == AccessStatus.LOCAL_AVAILABLE
        assert result.detail.startswith("PARTIAL download") is partial
        assert ("images.zip" in result.detail) is partial


# ---------------------------------------------------------------------------
# privacy helpers
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("text,leak", [
    ("token=hf_abcdefghijklmnopqrstuvwxyz123456", "hf_abcdefghijklmnopqrstuvwxyz123456"),
    ("Authorization: Bearer abc.def-ghi", "abc.def-ghi"),
    (f"password={FAKE_PASS}", FAKE_PASS),
    (f"api_key: {FAKE_TOKEN}", FAKE_TOKEN),
    (f"https://{FAKE_USER}:{FAKE_PASS}@physionet.org/files/x", FAKE_PASS),
])
def test_redact_secrets(text, leak):
    assert leak not in redact_secrets(text)


def test_redacting_filter_suppresses_restricted_content_and_secrets(caplog):
    logger = logging.getLogger("medguard.test.redaction")
    logger.addFilter(RedactingFilter())
    with caplog.at_level(logging.INFO, logger="medguard.test.redaction"):
        logger.info("report text: %s", "SYNTHETIC SAMPLE CONTENT", extra={"restricted_content": True})
        logger.info("login with password=%s", FAKE_PASS)
    joined = "\n".join(r.getMessage() for r in caplog.records)
    assert "SYNTHETIC SAMPLE CONTENT" not in joined and FAKE_PASS not in joined
    assert "suppressed" in joined


def test_aggregate_only_withholds_identifiers_for_restricted_data():
    ids = [f"syn-{i}" for i in range(7)]
    assert "syn-0" not in aggregate_only(ids, restricted=True)
    assert aggregate_only(ids, restricted=True).startswith("7 item(s)")
    assert "syn-0" in aggregate_only(ids, restricted=False) and "(+2 more)" in aggregate_only(ids, restricted=False)


@pytest.mark.parametrize("value,allowed", [("1", True), ("0", False), ("true", False), ("yes", False), ("", False)])
def test_authorization_requires_explicit_one(monkeypatch, value, allowed):
    monkeypatch.setenv(AUTHORIZED_ENV_VAR, value)
    if allowed:
        assert_restricted_processing_authorized("mimic_cxr_jpg")
    else:
        with pytest.raises(RestrictedDataError):
            assert_restricted_processing_authorized("mimic_cxr_jpg")


def test_disable_telemetry_sets_defaults_without_overriding(monkeypatch):
    for key in privacy.TELEMETRY_OFF_ENV:
        monkeypatch.setenv(key, "placeholder")   # records the original state so teardown restores it
        monkeypatch.delenv(key)
    monkeypatch.setenv("WANDB_MODE", "offline")          # an explicit choice is kept
    disable_telemetry()
    import os
    assert os.environ["HF_HUB_DISABLE_TELEMETRY"] == "1" and os.environ["DO_NOT_TRACK"] == "1"
    assert os.environ["WANDB_MODE"] == "offline"
