"""Preparing one dataset must not drop other datasets from the handoff statistics."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_datasets import merge_handoff_stats  # noqa: E402


def test_merge_keeps_datasets_not_prepared_in_this_run(tmp_path):
    path = tmp_path / "dataset_statistics.json"
    merge_handoff_stats(path, {"a": {"n": 1}, "b": {"n": 2}})
    merge_handoff_stats(path, {"b": {"n": 3}})
    assert json.loads(path.read_text(encoding="utf-8"))["datasets"] == {"a": {"n": 1}, "b": {"n": 3}}
