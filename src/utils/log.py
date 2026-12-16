"""Privacy-aware logging setup (console + optional local file under logs/)."""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path

from .paths import LOGS_DIR, ensure_dir
from .privacy import RedactingFilter

_CONFIGURED = False


def get_logger(name: str = "medguard", level: int = logging.INFO, log_to_file: bool = True) -> logging.Logger:
    """Return a configured logger. Log files go to the git-ignored ``logs/`` folder."""
    global _CONFIGURED
    logger = logging.getLogger("medguard")
    if not _CONFIGURED:
        logger.setLevel(level)
        fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%H:%M:%S")
        console = logging.StreamHandler(sys.stderr)
        console.setFormatter(fmt)
        console.addFilter(RedactingFilter())
        logger.addHandler(console)
        if log_to_file:
            ensure_dir(LOGS_DIR)
            path = Path(LOGS_DIR) / f"medguard_{datetime.now():%Y%m%d}.log"
            fh = logging.FileHandler(path, encoding="utf-8")
            fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"))
            fh.addFilter(RedactingFilter())
            logger.addHandler(fh)
        logger.propagate = False
        _CONFIGURED = True
    return logger if name == "medguard" else logger.getChild(name.replace("medguard.", ""))
