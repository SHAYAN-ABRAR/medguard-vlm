"""Verification operations: evidence records, statuses, region parsing and image transforms (mock model)."""

from __future__ import annotations

import pytest
from PIL import Image

from src.adaptive_inference.looks import LookSpec
from src.models.mock import MockVLM
from src.visual_verification.operations import (
    crop, mask, parse_box, propose_region, semantic_entropy, vlm_look,
)

SPEC = LookSpec("L1", "{question}\nAnswer with one word: yes or no.", 768)
IMG = Image.new("RGB", (200, 100), (128, 128, 128))


def test_vlm_look_scores_follow_polarity_and_record_costs():
    m = MockVLM()
    yes = vlm_look(m, IMG, "is there an effusion", "yes_is_abnormal", SPEC)
    no = vlm_look(m, IMG, "is there an effusion", "no_is_abnormal", SPEC)
    assert yes.status == no.status == "ok" and yes.score == pytest.approx(-no.score)
    assert yes.calls == 1 and yes.input_tokens > 0 and yes.output_tokens == 2


def test_failures_and_inapplicable_transforms_are_recorded_not_raised():
    class Broken(MockVLM):
        def generate(self, *a, **k):
            raise RuntimeError("CUDA out of memory")
    ev = vlm_look(Broken(), IMG, "q", "yes_is_abnormal", SPEC)
    assert ev.status == "failed" and "out of memory" in ev.detail["error"] and ev.score is None
    ev = vlm_look(MockVLM(), IMG, "q", "yes_is_abnormal", SPEC, op_name="crop", transform=crop(None))
    assert ev.status == "not_applicable" and ev.calls == 0


def test_semantic_entropy_operation_reports_budgets_and_agreement():
    ev = semantic_entropy(MockVLM(noise=1.0), IMG, "is there a mass", "yes_is_abnormal", SPEC, n=15)
    assert ev.status == "ok" and ev.calls == 1 and ev.output_tokens == 30
    d = ev.detail
    assert sorted(d["entropy_by_budget"]) == [2, 3, 5, 10, 15] and 0.0 <= d["claim_agreement"] <= 1.0
    assert ev.score == pytest.approx(-d["entropy_by_budget"][15])


def test_parse_box_reads_relative_coordinates_and_rejects_garbage():
    assert parse_box('{"bbox_2d": [100, 200, 600, 900]}', (200, 100)) == pytest.approx((20, 20, 120, 90))
    assert parse_box("[0, 0, 2000, 500]", (100, 100)) == pytest.approx((0, 0, 100, 50))   # clipped
    assert parse_box("no box here", (100, 100)) is None
    assert parse_box('{"bbox_2d": [500, 500, 400, 600]}', (100, 100)) is None              # inverted
    box, ev = propose_region(MockVLM(), IMG, "where is the effusion")
    assert box is None and ev.status == "failed"                                            # mock answers yes/no


def test_crop_and_mask_geometry():
    box = (50.0, 20.0, 150.0, 80.0)
    c = crop(box, margin=0.1)(IMG)
    assert c.size == (120, 72)
    m = mask(box)(Image.new("RGB", (200, 100), (255, 255, 255)))
    assert m.getpixel((100, 50)) == (0, 0, 0) and m.getpixel((10, 10)) == (255, 255, 255)
