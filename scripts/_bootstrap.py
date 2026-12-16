"""Common bootstrap for CLI scripts.

* Makes the repository importable when scripts are run directly.
* Loads a local, git-ignored ``.env`` (values are never printed).
* Disables third-party telemetry before any ML library is imported.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.config import load_env_file  # noqa: E402
from src.utils.privacy import disable_telemetry  # noqa: E402

load_env_file()
disable_telemetry()

# Windows consoles default to legacy code pages; force UTF-8 output.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass
