"""Small helpers shared by restricted adapters (defensive CSV access)."""

from __future__ import annotations

import csv
import gzip
from pathlib import Path
from typing import Iterator


def open_text(path: Path):
    """Open .csv or .csv.gz transparently as text."""
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return open(path, "r", encoding="utf-8", newline="")


def read_csv(path: Path) -> Iterator[dict[str, str]]:
    with open_text(path) as fh:
        yield from csv.DictReader(fh)


def find_ci(root: Path, *candidates: str) -> Path | None:
    """Find the first existing path among candidates, case-insensitively per component."""
    for cand in candidates:
        current = root
        ok = True
        for part in Path(cand).parts:
            direct = current / part
            if direct.exists():
                current = direct
                continue
            if not current.is_dir():
                ok = False
                break
            match = next((p for p in current.iterdir() if p.name.lower() == part.lower()), None)
            if match is None:
                ok = False
                break
            current = match
        if ok:
            return current
    return None


def pick(row: dict[str, str], *names: str) -> str | None:
    """Return the first present, non-empty value among column-name variants."""
    lowered = {k.lower(): v for k, v in row.items() if k is not None}
    for name in names:
        value = lowered.get(name.lower())
        if value is not None and str(value).strip() != "":
            return str(value).strip()
    return None


def to_float(value: str | None) -> float | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        out = float(value)
    except ValueError:
        return None
    return None if out != out else out  # NaN -> None
