"""Dataset registry integrity, unified schema rules and the local experiment tracker."""

from __future__ import annotations

import csv
import json
import re

import pytest

from src.datasets.registry import ConfigStatus, DatasetSpec, load_registry
from src.datasets.schema import (
    AccessCategory, BoundingBox, MedicalSample, SchemaError, Split, TaskType, normalize_split, read_jsonl,
    require_task, validate_sample, write_jsonl,
)
from src.utils import tracking
from src.utils.paths import DATASET_CONFIGS_DIR
from src.utils.tracking import ExperimentTracker

SHA40 = re.compile(r"^[0-9a-f]{40}$")


@pytest.fixture(scope="module")
def registry():
    return load_registry()


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------
def test_registry_has_all_configured_datasets(registry):
    assert set(registry) == {p.stem for p in DATASET_CONFIGS_DIR.glob("*.yaml")}
    assert {"vqa_rad", "slake", "pmc_vqa", "mimic_cxr_jpg", "chest_imagenome", "rexval", "vindr_cxr",
            "medvh"} <= set(registry)


def test_every_dataset_documents_license_and_citation(registry):
    for spec in registry.values():
        assert spec.license.get("name"), spec.name
        assert spec.citations, spec.name
        for c in spec.citations:
            assert c.get("text") and (c.get("doi") or c.get("arxiv") or c.get("url")), spec.name
            assert c.get("verification"), f"{spec.name}: citation lacks a verification note"


def test_restricted_datasets_are_blocked_until_authorized(registry):
    for spec in registry.values():
        if spec.access_category in (AccessCategory.CREDENTIALED, AccessCategory.RESTRICTED):
            assert spec.restricted
            assert spec.config_status == ConfigStatus.BLOCKED_PENDING_AUTHORIZATION, spec.name


def test_slake_is_pinned_and_scoped_to_pipeline_tests(registry):
    raw = registry["slake"].raw
    assert raw["project_role"] == "pipeline_test_only"
    assert SHA40.match(raw["pinned_revision"])
    assert raw["canonical_url"] == "https://huggingface.co/datasets/BoKelvin/SLAKE"


def test_no_tracking_parameters_in_any_config_url():
    for path in DATASET_CONFIGS_DIR.glob("*.yaml"):
        text = path.read_text(encoding="utf-8")
        assert "utm_" not in text, path.name


def test_registry_rejects_incomplete_or_duplicate_configs(tmp_path, registry):
    with pytest.raises(ValueError, match="missing keys"):
        DatasetSpec.from_dict({"name": "x"})
    src = (DATASET_CONFIGS_DIR / "vqa_rad.yaml").read_text(encoding="utf-8")
    (tmp_path / "a.yaml").write_text(src, encoding="utf-8")
    (tmp_path / "b.yaml").write_text(src, encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        load_registry(tmp_path)


# ---------------------------------------------------------------------------
# schema
# ---------------------------------------------------------------------------
def _sample(**kw) -> MedicalSample:
    base = dict(dataset_name="synthetic_unit", dataset_version="v0", sample_id="s1", task_type=TaskType.VQA,
                split=Split.TRAIN, license_reference="synthetic", access_category=AccessCategory.SYNTHETIC,
                image_id="img1", question="Is there a synthetic marker?", reference_answer="yes")
    base.update(kw)
    return MedicalSample(**base)


def test_jsonl_round_trip_preserves_everything(tmp_path):
    samples = [_sample(), _sample(sample_id="s2", task_type=TaskType.LOCALIZATION, question=None, reference_answer=None,
                                  bounding_boxes=[BoundingBox("x", 1, 2, 3, 4)], extra={"k": [1, 2]})]
    write_jsonl(samples, tmp_path / "s.jsonl")
    assert list(read_jsonl(tmp_path / "s.jsonl")) == samples


def test_from_dict_rejects_unknown_fields():
    d = _sample().to_dict()
    d["surprise"] = 1
    with pytest.raises(ValueError, match="Unknown schema fields"):
        MedicalSample.from_dict(d)


@pytest.mark.parametrize("kw,problem", [
    (dict(reference_answer=None), "requires field 'reference_answer'"),
    (dict(image_id=None), "requires image_id or local_image_path"),
    (dict(local_image_path="../x.jpg"), "relative POSIX path"),
    (dict(local_image_path="C:/x.jpg"), "relative POSIX path"),
    (dict(local_image_path="a\\b.jpg"), "relative POSIX path"),
    (dict(annotation_confidence=1.5), "within [0, 1]"),
    (dict(dataset_name="unit"), "synthetic samples must use"),
    (dict(task_type=TaskType.LOCALIZATION, bounding_boxes=[BoundingBox("x", 5, 5, 1, 1)]), "non-positive"),
])
def test_validate_sample_flags_problems(kw, problem):
    assert any(problem in p for p in validate_sample(_sample(**kw)))


def test_validate_sample_accepts_a_good_sample():
    assert validate_sample(_sample()) == []


def test_bounding_box_problems_against_image_size():
    assert BoundingBox("x", 0, 0, 70, 10).problems(64, 64) == ["x_max beyond image width"]
    assert BoundingBox("x", 0, 0, 0.5, 1.2, coordinate_system="normalized").problems() == ["normalized coordinate > 1"]
    assert BoundingBox("x", -1, 0, 5, 5).problems() == ["negative coordinate"]


def test_require_task_refuses_mixed_tasks():
    good = [_sample(), _sample(sample_id="s2")]
    assert list(require_task(good, TaskType.VQA)) == good
    with pytest.raises(SchemaError):
        list(require_task(good + [_sample(sample_id="s3", task_type=TaskType.CLASSIFICATION)], TaskType.VQA))


@pytest.mark.parametrize("raw,split", [("train", Split.TRAIN), ("Validate", Split.VALIDATION),
                                       ("valid", Split.VALIDATION), (" test ", Split.TEST),
                                       ("test_freeform", Split.UNASSIGNED), (None, Split.UNASSIGNED)])
def test_normalize_split(raw, split):
    assert normalize_split(raw) == split


def test_safe_summary_has_no_content():
    summary = _sample(question="SECRET-ish synthetic text").safe_summary()
    assert "SECRET" not in json.dumps(summary)


# ---------------------------------------------------------------------------
# tracker
# ---------------------------------------------------------------------------
@pytest.fixture
def tracker_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking, "collect_environment", lambda: {"git": {"commit": None, "dirty": None}})
    return tmp_path / "runs", tmp_path / "registry.csv"


def _registry_rows(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_tracker_records_completed_run(tracker_dirs):
    runs, reg = tracker_dirs
    with ExperimentTracker("unit", {"a": 1}, phase="test", runs_dir=runs, registry_path=reg, seed=7) as t:
        t.log_metrics({"risk": 0.25})
    run = json.loads((t.run_dir / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == "completed" and run["metrics"] == {"risk": 0.25} and run["seed"] == 7
    rows = _registry_rows(reg)
    assert len(rows) == 1 and rows[0]["status"] == "completed" and rows[0]["phase"] == "test"


def test_tracker_keeps_failed_runs_and_reraises(tracker_dirs):
    runs, reg = tracker_dirs
    with pytest.raises(RuntimeError, match="boom"):
        with ExperimentTracker("unit", {}, phase="test", runs_dir=runs, registry_path=reg) as t:
            raise RuntimeError("boom password=fake-pass-3141")
    run = json.loads((t.run_dir / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == "failed" and run["failures"]
    assert "fake-pass-3141" not in json.dumps(run)
    assert _registry_rows(reg)[0]["status"] == "failed"


def test_tracker_partial_status_and_redacted_warnings(tracker_dirs):
    runs, reg = tracker_dirs
    with ExperimentTracker("unit", {}, phase="debug", runs_dir=runs, registry_path=reg) as t:
        t.log_warning("token=fake-token-2718 rejected")
        t.mark_partial("3 items failed")
    run = json.loads((t.run_dir / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == "partial"
    assert "fake-token-2718" not in json.dumps(run)


def test_tracker_rejects_unknown_phase(tracker_dirs):
    runs, reg = tracker_dirs
    with pytest.raises(ValueError):
        ExperimentTracker("unit", {}, phase="final", runs_dir=runs, registry_path=reg)
