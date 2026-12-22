"""Fresh-data preparation on ARTIFICIAL fixtures only: filters, patient separation, refusals, DICOM, image lists."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from src.datasets import download
from src.datasets.adapters import get_adapter_class
from src.datasets.fresh_data import balance_by_finding, blind_error_rate, select_and_partition, vindr_items, vqa_items
from src.datasets.schema import Split
from src.datasets.synthetic_fixtures import make_fixture
from src.preprocessing.images import load_image_rgb
from src.utils.privacy import AUTHORIZED_ENV_VAR, RestrictedDataError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import plan_fresh_data  # noqa: E402


@pytest.fixture(autouse=True)
def _not_authorized(monkeypatch):
    monkeypatch.delenv(AUTHORIZED_ENV_VAR, raising=False)


def samples(tmp_path, name, **kw):
    make_fixture(name, tmp_path)
    return list(get_adapter_class(name)(tmp_path / name, **kw).iter_samples())


def test_official_test_split_is_not_read_and_real_data_is_refused(tmp_path):
    got = samples(tmp_path, "mimic_ext_mimic_cxr_vqa")
    assert len(got) == 8 and all(s.split is not Split.TEST for s in got)
    assert all("report-derived" in s.annotation_source for s in got)
    with_test = list(get_adapter_class("mimic_ext_mimic_cxr_vqa")(tmp_path / "mimic_ext_mimic_cxr_vqa", include_test=True).iter_samples())
    items, _ = vqa_items(with_test)
    with pytest.raises(RuntimeError, match="Phase C"):
        select_and_partition(items, with_test, {"a": 1.0}, 10, 5, seed=0)
    (tmp_path / "real").mkdir()
    with pytest.raises(RestrictedDataError):
        get_adapter_class("mimic_ext_mimic_cxr_vqa")(tmp_path / "real")


def test_only_single_abnormality_yes_no_questions_survive(tmp_path):
    items, dropped = vqa_items(samples(tmp_path, "mimic_ext_mimic_cxr_vqa"))
    assert len(items) == 5 and {i.polarity for i in items} == {"yes_is_abnormal"}
    assert dropped == {"asks about several findings at once": 1, "polarity rules cannot decide": 1, "not a yes/no question": 1}
    assert not any("9900000" in i.case_group for i in items)                 # patient keys are pseudonymous


def test_balancing_leaves_nothing_to_guess_from_the_wording(tmp_path):
    items, _ = vqa_items(samples(tmp_path, "mimic_ext_mimic_cxr_vqa"))       # effusion yes+no, pneumothorax yes+no, pneumonia no
    kept = balance_by_finding(items, seed=0)
    assert len(kept) == 4 and {i.polarity_matched for i in kept} == {"effusion", "pneumothorax"}
    assert blind_error_rate(items) == pytest.approx(0.4) and blind_error_rate(kept) == 0.5


def test_a_patient_seen_in_two_official_splits_stays_in_one_partition(tmp_path):
    got = samples(tmp_path, "mimic_ext_mimic_cxr_vqa")
    for seed in range(8):
        chosen = select_and_partition(vqa_items(got)[0], got, {"calibration": .5, "evaluation": .5}, 100, per_patient=2, seed=seed)
        by = {}
        for i in chosen:
            by.setdefault(i.case_group, []).append(i.partition)
        assert all(len(set(v)) == 1 for v in by.values()) and max(map(len, by.values())) == 2      # that patient has 3 questions; the cap is 2


def test_vindr_questions_follow_the_reader_majority_and_are_matched(tmp_path):
    train = [s for s in samples(tmp_path, "vindr_cxr") if s.split is not Split.TEST]
    items, dropped = vindr_items(train, seed=1)
    assert sorted(i.reference_answer for i in items) == ["no", "yes"]          # one matched pair about the same finding
    assert len({i.question for i in items}) == 1 and len({i.case_group for i in items}) == 2
    assert dropped["positive image without a matching negative"] == 1


@pytest.mark.parametrize("name", ["mimic_ext_mimic_cxr_vqa", "vindr_cxr"])
def test_planning_script_is_aggregate_only_and_blocked_without_data(name, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(plan_fresh_data, "INTERIM_DIR", tmp_path)
    assert plan_fresh_data.main(["--dataset", name, "--synthetic", "--questions", "10"]) == 0
    text = capsys.readouterr().out
    assert "syn" not in text.replace("synthetic", "") and "99000001" not in text
    record = json.loads((tmp_path / "fresh_data_synthetic" / name / "provenance.json").read_text(encoding="utf-8"))
    assert record["label_sources"] and record["estimated_image_gb"] >= 0 and record["official_test_split"] == "refused"
    assert plan_fresh_data.main(["--dataset", name]) == 3
    assert "BLOCKED" in capsys.readouterr().out


def test_dicom_is_decoded_and_monochrome1_is_inverted(tmp_path):
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian

    meta = FileMetaDataset()
    meta.TransferSyntaxUID, meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID = ExplicitVRLittleEndian, "1.2.3", "1.2.3.4"
    pixels = np.tile(np.arange(32, dtype=np.uint16) * 100, (32, 1))
    for kind, brighter in (("MONOCHROME2", "right"), ("MONOCHROME1", "left")):
        ds = FileDataset("x", {}, file_meta=meta, preamble=b"\0" * 128)
        ds.Rows, ds.Columns, ds.SamplesPerPixel, ds.PhotometricInterpretation = 32, 32, 1, kind
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
        ds.PixelData = pixels.tobytes()
        ds.save_as(tmp_path / f"{kind}.dicom", enforce_file_format=True)
        a = np.asarray(load_image_rgb(tmp_path / f"{kind}.dicom"))[:, :, 0].astype(int)
        assert ("right" if a[0, -1] > a[0, 0] else "left") == brighter


def test_image_list_limits_the_download_and_its_size_estimate(tmp_path, monkeypatch):
    files = [download.RemoteFile(relative_path=f"files/p{i}.jpg", url=f"https://x/{i}", size=None) for i in range(4)]
    monkeypatch.setattr(download, "list_physionet_files", lambda *a: files)
    source = {"provider": "physionet", "slug": "s", "version": "1", "expected_total_bytes": 4_000_000}
    assert download.build_plan("d", source, tmp_path, None).total_bytes == 4_000_000
    plan = download.build_plan("d", source, tmp_path, None, only={"files/p1.jpg", "files/absent.jpg"})
    assert [f.relative_path for f in plan.files] == ["files/p1.jpg"] and plan.total_bytes == 1_000_000
    own = download.write_manifest(tmp_path, "vqa", "1", source, {}, plan)
    borrowed = download.write_manifest(tmp_path, "images", "1", source, {}, plan, "_download_manifest_images.json")
    assert own != borrowed and json.loads(own.read_text(encoding="utf-8"))["dataset"] == "vqa"      # not overwritten
