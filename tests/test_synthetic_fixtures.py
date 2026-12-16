"""Adapters, validators and the restricted-data guard on ARTIFICIAL fixtures.

No real data is read anywhere in this module: every fixture is generated into a
temporary directory by src/datasets/synthetic_fixtures.py.
"""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import pytest

from src.datasets.adapters import get_adapter_class
from src.datasets.adapters.base import SYNTHETIC_MARKER
from src.datasets.schema import AccessCategory, Split, TaskType, validate_sample
from src.datasets.synthetic_fixtures import BUILDERS, MIMIC_REPORTS_SUBDIR, make_fixture
from src.datasets.validation import DatasetValidator
from src.utils.paths import SYNTHETIC_FIXTURES_DIR
from src.utils.privacy import AUTHORIZED_ENV_VAR, RestrictedDataError

NAMES = sorted(BUILDERS)
RESTRICTED = [n for n in NAMES if get_adapter_class(n).restricted]
PUBLIC = [n for n in NAMES if not get_adapter_class(n).restricted]


@pytest.fixture(scope="module")
def fixtures(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic_fixtures")
    return root, {name: make_fixture(name, root) for name in NAMES}


@pytest.fixture(autouse=True)
def _not_authorized(monkeypatch):
    """Every test runs as an unauthorized environment unless it opts in explicitly."""
    monkeypatch.delenv(AUTHORIZED_ENV_VAR, raising=False)


def _load(root: Path, name: str, **kwargs):
    adapter = get_adapter_class(name)(root / name, **kwargs)
    return adapter, list(adapter.iter_samples())


def _hashes(directory: Path) -> dict[str, str]:
    return {p.relative_to(directory).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(directory.rglob("*")) if p.is_file()}


# ---------------------------------------------------------------------------
# every adapter, every fixture
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", NAMES)
def test_adapter_reads_fixture_and_labels_it_synthetic(fixtures, name):
    root, records = fixtures
    adapter, samples = _load(root, name)
    assert adapter.synthetic and not adapter.is_restricted_output
    assert adapter.check_layout() == []
    assert len(samples) == records[name]["expected_n_samples"]
    assert {s.access_category for s in samples} == {AccessCategory.SYNTHETIC}
    assert {s.dataset_name for s in samples} == {f"synthetic_{name}"}
    assert {s.dataset_version for s in samples} == {"synthetic-fixture"}
    assert len({s.sample_id for s in samples}) == len(samples)


@pytest.mark.parametrize("name", NAMES)
def test_validator_reports_every_injected_issue(fixtures, name):
    root, records = fixtures
    _, samples = _load(root, name)
    results = {r.check: r for r in DatasetValidator(samples, root / name, f"synthetic_{name}",
                                                    restricted=False).run_all()}
    for check, exp in records[name]["expected_checks"].items():
        assert check in results, f"{name}: check '{check}' was not run"
        got = results[check]
        assert got.status == exp["status"], (
            f"{name}.{check}: got {got.status} ({got.detail}); expected {exp['status']} ({exp['why']})")
        if exp["count"] is not None:
            assert got.count == exp["count"], f"{name}.{check}: count {got.count} != {exp['count']}"


def test_fixtures_are_deterministic(tmp_path):
    for name in NAMES:
        make_fixture(name, tmp_path / "a")
        make_fixture(name, tmp_path / "b")
        assert _hashes(tmp_path / "a" / name) == _hashes(tmp_path / "b" / name), name


@pytest.mark.parametrize("name", NAMES)
def test_committed_fixtures_match_generator(tmp_path, name):
    committed = SYNTHETIC_FIXTURES_DIR / name
    if not (committed / SYNTHETIC_MARKER).exists():
        pytest.skip("fixture not generated in this checkout (run scripts/make_synthetic_fixtures.py)")
    make_fixture(name, tmp_path)
    assert _hashes(committed) == _hashes(tmp_path / name), "re-run scripts/make_synthetic_fixtures.py"


def test_make_fixture_refuses_to_replace_a_non_fixture_directory(tmp_path):
    precious = tmp_path / "vqa_rad" / "precious.txt"
    precious.parent.mkdir(parents=True)
    precious.write_text("not a fixture", encoding="utf-8")
    with pytest.raises(FileExistsError):
        make_fixture("vqa_rad", tmp_path)
    assert precious.read_text(encoding="utf-8") == "not a fixture"


# ---------------------------------------------------------------------------
# restricted-data guard
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", RESTRICTED)
def test_restricted_adapter_refuses_unmarked_data_without_authorization(fixtures, tmp_path, name):
    root, _ = fixtures
    unmarked = tmp_path / name
    shutil.copytree(root / name, unmarked)
    (unmarked / SYNTHETIC_MARKER).unlink()
    with pytest.raises(RestrictedDataError):
        get_adapter_class(name)(unmarked)


@pytest.mark.parametrize("name", RESTRICTED)
def test_restricted_adapter_marks_output_restricted_when_authorized(fixtures, tmp_path, monkeypatch, name):
    root, _ = fixtures
    unmarked = tmp_path / name
    shutil.copytree(root / name, unmarked)
    (unmarked / SYNTHETIC_MARKER).unlink()
    monkeypatch.setenv(AUTHORIZED_ENV_VAR, "1")
    adapter = get_adapter_class(name)(unmarked)
    assert adapter.is_restricted_output and adapter.dataset_name == name


@pytest.mark.parametrize("name", PUBLIC)
def test_public_adapter_needs_no_authorization(fixtures, tmp_path, name):
    root, _ = fixtures
    unmarked = tmp_path / name
    shutil.copytree(root / name, unmarked)
    (unmarked / SYNTHETIC_MARKER).unlink()
    adapter = get_adapter_class(name)(unmarked)
    assert not adapter.synthetic and not adapter.is_restricted_output


def test_restricted_validation_withholds_identifiers(fixtures):
    root, _ = fixtures
    _, samples = _load(root, "mimic_cxr_jpg")
    results = DatasetValidator(samples, root / "mimic_cxr_jpg", "mimic_cxr_jpg", restricted=True).run_all()
    flagged = [r for r in results if r.examples]
    assert flagged, "expected at least one check with examples"
    for r in flagged:
        assert "identifiers withheld" in r.examples
        assert "syn-d" not in r.examples and "99000" not in r.examples


# ---------------------------------------------------------------------------
# adapter-specific behaviour
# ---------------------------------------------------------------------------
def test_mimic_reports_add_report_samples(fixtures):
    root, records = fixtures
    _, samples = _load(root, "mimic_cxr_jpg", reports_dir=root / "mimic_cxr_jpg" / MIMIC_REPORTS_SUBDIR)
    assert len(samples) == records["mimic_cxr_jpg"]["expected_n_samples_with_reports"]
    by_task = {t: [s for s in samples if s.task_type == t] for t in TaskType}
    assert len(by_task[TaskType.REPORT_GENERATION]) == 5
    assert all("SYNTHETIC" in s.reference_report for s in by_task[TaskType.REPORT_GENERATION])
    results = {r.check: r for r in DatasetValidator(samples, root / "mimic_cxr_jpg", "x", False).run_all()}
    assert results["image_report_consistency"].status == "PASS"
    assert results["unreferenced_image_files"].status == "PASS"   # syn-d0006 is now referenced


def test_mimic_label_parsing(fixtures):
    root, _ = fixtures
    _, samples = _load(root, "mimic_cxr_jpg")
    claims = [c for s in samples for c in s.clinical_claims]
    assert claims and {c["status"] for c in claims} <= {"positive", "negative", "uncertain"}
    assert all(c["negated"] == (c["status"] == "negative") for c in claims)
    assert all(c["uncertain"] == (c["status"] == "uncertain") for c in claims)
    assert {s.split for s in samples} == {Split.TRAIN, Split.TEST, Split.VALIDATION}
    assert all(validate_sample(s) == [] for s in samples)


def test_chest_imagenome_details(fixtures):
    root, _ = fixtures
    adapter, samples = _load(root, "chest_imagenome")
    assert adapter.schema_mismatches == 1
    by_id = {s.image_id: s for s in samples}
    assert by_id["syn-d0003"].extra["in_images_to_avoid"] is True
    assert by_id["syn-d0001"].extra["in_images_to_avoid"] is False
    assert len(by_id["syn-d0003"].bounding_boxes) == 1             # the incomplete box is dropped, not guessed
    assert by_id["syn-d0007"].split == Split.VALIDATION            # 'valid.csv' -> validation
    assert all(s.local_image_path is None for s in samples)


def test_medvh_details(fixtures):
    root, _ = fixtures
    adapter, samples = _load(root, "medvh")
    assert adapter.unparsed_records == 1
    baseline = [s for s in samples if s.extra["medvh_task"] == "baseline_cli"]
    assert len(baseline) == 2 and all(s.extra["is_baseline_variant"] for s in baseline)
    assert {s.split for s in samples} == {Split.TEST}


def test_vindr_reader_bookkeeping(fixtures):
    root, _ = fixtures
    _, samples = _load(root, "vindr_cxr")
    by_id = {s.image_id: s for s in samples}
    assert by_id["synimg0002"].extra == {"n_readers": 3, "readers_reporting_no_finding": 3}
    assert by_id["synimg0002"].bounding_boxes == []
    assert {b.annotator_id for b in by_id["synimg0101"].bounding_boxes} == {"consensus"}
    assert by_id["synimg0101"].split == Split.TEST


def test_slake_detection_samples(fixtures):
    root, _ = fixtures
    _, samples = _load(root, "slake")
    det = {s.image_id: s for s in samples if s.task_type == TaskType.LOCALIZATION}
    assert det["synlab1/source.jpg"].split == Split.UNASSIGNED     # image used in train and test
    assert det["synlab1/source.jpg"].source_split == "test,train"
    heart = next(b for b in det["synlab0/source.jpg"].bounding_boxes if b.label == "Heart")
    assert (heart.x_min, heart.y_min, heart.x_max, heart.y_max) == (40.0, 30.0, 80.0, 50.0)  # x,y,w,h converted
    assert {s.extra["q_lang"] for s in samples if s.task_type == TaskType.VQA} == {"en", "zh"}


def test_rexval_ratings_join(fixtures):
    root, _ = fixtures
    _, samples = _load(root, "rexval")
    by_id = {s.sample_id: s for s in samples}
    assert "rexval:01:radgraph" not in by_id                       # blank candidate -> no sample
    assert by_id["rexval:01:s_emb"].error_annotations is None      # ratings missing -> flagged, not invented
    assert len(by_id["rexval:00:bleu"].error_annotations) == 8
    assert {s.split for s in samples} == {Split.UNASSIGNED}


def test_vqa_rad_case_groups_and_modality_status(fixtures):
    root, _ = fixtures
    _, samples = _load(root, "vqa_rad")
    by_img = {}
    for s in samples:
        by_img.setdefault(s.image_id, s)
    assert by_img["synthetic_rad_000.jpg"].extra["case_group"] == by_img["synthetic_rad_001.jpg"].extra["case_group"]
    assert by_img["synthetic_rad_000.jpg"].extra["cxr_status"] == "corroborated"
    assert by_img["synthetic_rad_004.jpg"].extra["cxr_status"] == "conflicting"
    assert by_img["synthetic_rad_004.jpg"].modality is None         # conflicting evidence -> left missing
    assert by_img["synthetic_rad_003.jpg"].extra["cxr_status"] == "not_chest"
    assert sum(s.split == Split.TEST for s in samples) == 1
