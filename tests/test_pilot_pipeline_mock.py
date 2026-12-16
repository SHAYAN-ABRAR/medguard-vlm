"""End-to-end pilot plumbing with the mock model (no GPU, no weights, no real data)."""

import numpy as np
from PIL import Image

from evaluation.pilot_analysis import build_claims, cluster_bootstrap, evaluate_once, to_arrays
from src.adaptive_inference.looks import LookSpec, abnormality_logodds, run_look
from src.claim_extraction.claims import QuestionItem
from src.models.base import prepare_image
from src.models.mock import MockVLM

LOOKS = [LookSpec("L1", "{question}\nAnswer with one word: yes or no.", 768, "cap"),
         LookSpec("L2", "Look carefully.\n{question}\nReply yes or no.", 1024, "exact"),
         LookSpec("L3", "Radiology image.\n{question}\nyes or no.", 512, "exact")]


def _items(n, partition):
    qs = ["Is there a pneumothorax?", "Is the heart enlarged?", "Is the heart size normal?", "Is there a fracture?",
          "Is there an effusion?", "Is the trachea midline?"]
    out = []
    for i in range(n):
        q = f"{qs[i % len(qs)]} (case {i})"
        pol = "no_is_abnormal" if ("normal" in q or "midline" in q) else "yes_is_abnormal"
        out.append(QuestionItem(item_id=f"synthetic:{partition}:{i}", dataset_name="synthetic_fixture",
                                official_split="train", partition=partition, case_group=f"g{partition}{i // 2}",
                                local_image_path=f"img{i}.png", organ="CHEST", question=q, polarity=pol,
                                polarity_rule="test", polarity_matched=None,
                                reference_answer="yes" if i % 3 else "no"))
    return out


def _run(items, model):
    img = Image.new("RGB", (600, 500), color=(40, 40, 40))
    records = {}
    for it in items:
        rec = {"item_id": it.item_id, "partition": it.partition, "polarity": it.polarity,
               "looks": {"L1": run_look(model, img, it.question, LOOKS[0])}}
        if rec["looks"]["L1"]["answer"] == it.abnormal_answer:
            for spec in LOOKS[1:]:
                rec["looks"][spec.look_id] = run_look(model, img, it.question, spec)
        records[it.item_id] = rec
    return records


def test_prepare_image_modes():
    im = Image.new("RGB", (600, 400))
    assert prepare_image(im, 768, "cap").size == (600, 400)
    assert prepare_image(im, 1024, "exact").size == (1024, 683)
    assert prepare_image(im, 300, "cap").size == (300, 200)


def test_mock_looks_differ_and_logodds_sign():
    m = MockVLM()
    img = Image.new("RGB", (64, 64))
    r1 = run_look(m, img, "Is there a pneumothorax?", LOOKS[0])
    r2 = run_look(m, img, "Is there a pneumothorax?", LOOKS[1])
    assert r1["lp_yes"] != r2["lp_yes"]
    z = abnormality_logodds(r1, "yes_is_abnormal")
    assert z == -abnormality_logodds(r1, "no_is_abnormal")


def test_end_to_end_with_mock():
    model = MockVLM()
    cal_items, ev_items = _items(60, "calibration"), _items(60, "pilot_eval")
    records = _run(cal_items + ev_items, model)
    cal_b, ev_b = build_claims(cal_items, records), build_claims(ev_items, records)
    assert cal_b.diagnostics["n_claims"] > 5 and ev_b.diagnostics["n_claims"] > 5
    cal, ev = to_arrays(cal_b.claims), to_arrays(ev_b.claims)
    res = evaluate_once(cal, ev, [0.5, 0.7, 0.9], n_random=10, rng=np.random.default_rng(0), with_costs=True)
    n = len(ev)
    assert res["B_fixed_second_look"]["calls_per_claim"] == 2.0
    assert res["C_adaptive_recheck"]["calls_per_claim"] == (n + 2 * (n // 2)) / n
    for meth in ("A_calibrated_confidence", "B_fixed_second_look", "C_adaptive_recheck", "R_random_recheck"):
        assert 0.0 <= res[meth]["risk@0.7"] <= 1.0
    boot = cluster_bootstrap(cal, ev, [0.7], n_rep=20, n_random=3, seed=0)
    assert boot["C_adaptive_recheck"]["risk@0.7"].size == 20 - int(boot["_meta"]["n_skipped"][0])
