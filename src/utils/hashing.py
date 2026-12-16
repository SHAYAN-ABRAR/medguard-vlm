"""File hashing helpers (cryptographic and perceptual)."""

from __future__ import annotations

import hashlib
from pathlib import Path

_CHUNK = 1 << 20


def file_digest(path: str | Path, algorithm: str = "sha256") -> str:
    h = hashlib.new(algorithm)
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_file(path: str | Path) -> str:
    return file_digest(path, "sha256")


def md5_file(path: str | Path) -> str:
    return file_digest(path, "md5")


def stable_hash(text: str, length: int = 16) -> str:
    """Deterministic short hash for identifiers (e.g., pseudonymous IDs)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]
