"""Local, file-based experiment tracking (structured JSON + CSV registry).

Every run records: experiment ID, git commit (and dirty flag), dataset version,
model checkpoint/revision, seed, full configuration, hardware, dependency
versions, runtime, metrics, warnings and failures. Runs are never deleted; a
failed run is kept with status ``failed``. Nothing is sent to external
trackers.

Per-sample outputs live in ``experiments/runs/<id>/`` (git-ignored). Only the
aggregate registry ``experiments/registry.csv`` is suitable for sharing.
"""

from __future__ import annotations

import csv
import json
import time
import traceback
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .env_info import collect_environment
from .paths import EXPERIMENTS_DIR, RUNS_DIR, ensure_dir
from .privacy import redact_secrets

REGISTRY_PATH = EXPERIMENTS_DIR / "registry.csv"
REGISTRY_COLUMNS = [
    "experiment_id", "name", "phase", "status", "started_at_utc", "finished_at_utc", "runtime_s",
    "git_commit", "git_dirty", "dataset", "dataset_version", "split_used", "model", "model_revision",
    "seed", "n_warnings", "n_failures", "metrics_summary", "run_dir",
]
VALID_PHASES = {"pilot", "development", "confirmatory", "test", "debug"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _jsonable(obj: Any) -> Any:
    try:
        json.dumps(obj)
        return obj
    except TypeError:
        if isinstance(obj, dict):
            return {str(k): _jsonable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple, set)):
            return [_jsonable(v) for v in obj]
        if isinstance(obj, Path):
            return obj.as_posix()
        return repr(obj)


@dataclass
class ExperimentTracker:
    """Context manager that records a single experiment run.

    ``phase`` must be ``pilot`` (exploratory), ``development`` (feasibility work on
    development data only), ``confirmatory`` (pre-registered,
    requires researcher approval), ``test`` (unit tests) or ``debug``.
    """

    name: str
    config: dict[str, Any]
    phase: str = "pilot"
    dataset: str | None = None
    dataset_version: str | None = None
    split_used: str | None = None
    model: str | None = None
    model_revision: str | None = None
    seed: int | None = None
    runs_dir: Path = RUNS_DIR
    registry_path: Path = REGISTRY_PATH
    resume_id: str | None = None
    experiment_id: str = field(init=False)
    run_dir: Path = field(init=False)
    metrics: dict[str, Any] = field(default_factory=dict, init=False)
    warnings: list[str] = field(default_factory=list, init=False)
    failures: list[str] = field(default_factory=list, init=False)
    status: str = field(default="created", init=False)
    _t0: float = field(default=0.0, init=False)
    _started: str = field(default="", init=False)

    def __post_init__(self) -> None:
        if self.phase not in VALID_PHASES:
            raise ValueError(f"phase must be one of {sorted(VALID_PHASES)}")
        if self.resume_id:
            self.experiment_id = self.resume_id
        else:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            self.experiment_id = f"{stamp}_{self.name}_{uuid.uuid4().hex[:6]}"
        self.run_dir = Path(self.runs_dir) / self.experiment_id

    # ------------------------------------------------------------------
    def __enter__(self) -> "ExperimentTracker":
        ensure_dir(self.run_dir)
        self._t0 = time.perf_counter()
        self._started = _now()
        self.status = "running"
        self.environment = collect_environment()
        self._write_run_json()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc is not None:
            self.status = "failed"
            summary = "".join(traceback.format_exception(exc_type, exc, tb)[-3:])
            self.failures.append(redact_secrets(summary))
        elif self.status == "running":
            self.status = "completed"
        self._finished = _now()
        self.runtime_s = round(time.perf_counter() - self._t0, 3)
        self._write_run_json()
        self._append_registry()
        return False  # never swallow exceptions

    # ------------------------------------------------------------------
    def log_metrics(self, metrics: dict[str, Any]) -> None:
        self.metrics.update(_jsonable(metrics))
        with open(self.run_dir / "metrics.json", "w", encoding="utf-8") as fh:
            json.dump(self.metrics, fh, indent=2)

    def log_warning(self, message: str) -> None:
        self.warnings.append(redact_secrets(message))

    def log_failure(self, message: str) -> None:
        self.failures.append(redact_secrets(message))

    def mark_partial(self, reason: str) -> None:
        self.status = "partial"
        self.log_warning(f"partial run: {reason}")

    def path(self, name: str) -> Path:
        return self.run_dir / name

    # ------------------------------------------------------------------
    def _record(self) -> dict[str, Any]:
        git = self.environment.get("git", {}) if hasattr(self, "environment") else {}
        return {
            "experiment_id": self.experiment_id,
            "name": self.name,
            "phase": self.phase,
            "status": self.status,
            "started_at_utc": self._started,
            "finished_at_utc": getattr(self, "_finished", None),
            "runtime_s": getattr(self, "runtime_s", None),
            "git_commit": git.get("commit"),
            "git_dirty": git.get("dirty"),
            "dataset": self.dataset,
            "dataset_version": self.dataset_version,
            "split_used": self.split_used,
            "model": self.model,
            "model_revision": self.model_revision,
            "seed": self.seed,
            "config": _jsonable(self.config),
            "metrics": self.metrics,
            "warnings": self.warnings,
            "failures": self.failures,
            "environment": getattr(self, "environment", None),
        }

    def _write_run_json(self) -> None:
        with open(self.run_dir / "run.json", "w", encoding="utf-8") as fh:
            json.dump(self._record(), fh, indent=2)

    def _append_registry(self) -> None:
        rec = self._record()
        ensure_dir(Path(self.registry_path).parent)
        new_file = not Path(self.registry_path).exists()
        summary = {k: v for k, v in self.metrics.items() if isinstance(v, (int, float, str)) and not isinstance(v, bool)}
        row = {k: rec.get(k) for k in REGISTRY_COLUMNS if k in rec}
        row.update({
            "n_warnings": len(self.warnings),
            "n_failures": len(self.failures),
            "metrics_summary": json.dumps(summary)[:2000],
            "run_dir": self.run_dir.as_posix(),
        })
        with open(self.registry_path, "a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=REGISTRY_COLUMNS)
            if new_file:
                writer.writeheader()
            writer.writerow(row)
