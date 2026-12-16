"""Privacy and data-governance guards.

Mandatory project rules implemented here:

* Restricted (credentialed) data may only be processed in an environment the
  researcher has explicitly marked as authorized
  (``MEDGUARD_AUTHORIZED_RESTRICTED_ENV=1``), never in hosted services.
* Sample-level content of restricted datasets must never be printed, logged or
  written to shareable reports; only aggregate, non-identifying numbers.
* Secrets (tokens, passwords, credentials in URLs) are redacted from logs.
* Third-party telemetry is disabled.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Iterable

AUTHORIZED_ENV_VAR = "MEDGUARD_AUTHORIZED_RESTRICTED_ENV"

TELEMETRY_OFF_ENV: dict[str, str] = {
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "DO_NOT_TRACK": "1",
    "WANDB_DISABLED": "true",
    "WANDB_MODE": "disabled",
    "DISABLE_MLFLOW_INTEGRATION": "TRUE",
    "GRADIO_ANALYTICS_ENABLED": "False",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
}

_SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"hf_[A-Za-z0-9]{16,}"), "hf_[REDACTED]"),
    (re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._\-]+"), r"\1 [REDACTED]"),
    (re.compile(r"(?i)(authorization\s*[:=]\s*)(\S+(\s+\S+)?)"), r"\1[REDACTED]"),
    (
        re.compile(r"(?i)\b(password|passwd|pwd|token|secret|api[_-]?key)(\s*[=:]\s*)(\S+)"),
        r"\1\2[REDACTED]",
    ),
    (re.compile(r"(https?://)[^/\s:@]+:[^/\s@]+@"), r"\1[REDACTED]@"),
]


class RestrictedDataError(RuntimeError):
    """Raised when restricted data would be processed or exposed unsafely."""


def disable_telemetry() -> None:
    """Disable known third-party telemetry/experiment-tracker uploads."""
    for key, value in TELEMETRY_OFF_ENV.items():
        os.environ.setdefault(key, value)


def restricted_processing_authorized() -> bool:
    return os.environ.get(AUTHORIZED_ENV_VAR, "0").strip() == "1"


def assert_restricted_processing_authorized(dataset_name: str) -> None:
    """Refuse to touch restricted data unless the researcher authorized this environment."""
    if not restricted_processing_authorized():
        raise RestrictedDataError(
            f"'{dataset_name}' is a credentialed/restricted dataset. It may only be processed "
            f"locally in an environment authorized under its Data Use Agreement. The researcher "
            f"must set {AUTHORIZED_ENV_VAR}=1 in their own local shell to proceed. Do not run "
            f"this inside hosted assistants or share sample-level output."
        )


def redact_secrets(text: str) -> str:
    """Redact tokens, passwords and URL-embedded credentials from text."""
    out = text
    for pattern, repl in _SECRET_PATTERNS:
        out = pattern.sub(repl, out)
    return out


class RedactingFilter(logging.Filter):
    """Logging filter that redacts secrets and suppresses restricted content.

    Log calls that may carry sample-level content must pass
    ``extra={"restricted_content": True}``; such records are always replaced
    by a placeholder, regardless of environment.
    """

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: A003
        if getattr(record, "restricted_content", False):
            record.msg = "[restricted sample-level content suppressed]"
            record.args = ()
            return True
        try:
            message = record.getMessage()
        except Exception:  # pragma: no cover - defensive
            return True
        record.msg = redact_secrets(message)
        record.args = ()
        return True


def examples_allowed(restricted: bool) -> bool:
    """Whether sample-level examples may be shown in reports/console output."""
    return not restricted


def aggregate_only(values: Iterable[Any], restricted: bool, limit: int = 5) -> str:
    """Render example identifiers only for public data; counts only otherwise."""
    items = list(values)
    if restricted:
        return f"{len(items)} item(s) [identifiers withheld: restricted dataset]"
    shown = ", ".join(str(v) for v in items[:limit])
    more = f" (+{len(items) - limit} more)" if len(items) > limit else ""
    return f"{len(items)} item(s): {shown}{more}" if items else "0 item(s)"
