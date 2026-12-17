"""BiomedCLIP prompt construction and margin bookkeeping (no model needed)."""

import numpy as np

from src.claim_extraction.claims import QuestionItem
from src.utils.config import load_yaml
from src.utils.paths import REPO_ROOT
from src.visual_verification.encoders import encoder_check, prompt_pairs

CFG = load_yaml(REPO_ROOT / "configs/sprint3/biomedclip_prompts.yaml")


def item(polarity, matched, organ, modality=None):
    return QuestionItem("x", "d", "train", "dev_a", "g", "i.jpg", organ, "q?", polarity, "rule", matched, "yes",
                        modality=modality)


def test_normality_question_uses_generic_finding_and_metadata_context():
    fam, syn = prompt_pairs(item("no_is_abnormal", "healthy", "Lung", "X-Ray"), CFG)
    assert fam["negation"] == ("X-ray of the chest showing abnormality", "X-ray of the chest showing no abnormality")
    assert fam["normal_reference"][1] == "a normal X-ray of the chest"
    assert fam["bare"] == ("abnormality", "no abnormality")
    assert set(syn) == {"abnormal finding", "pathology", "disease"}


def test_adjective_term_is_mapped_and_unknown_modality_is_generic():
    fam, syn = prompt_pairs(item("yes_is_abnormal", "Enlarged", "CHEST"), CFG)
    assert fam["negation"][0] == "radiology image of the chest showing enlargement" and syn == {}
    fam, syn = prompt_pairs(item("yes_is_abnormal", "pneumothorax", "CHEST"), CFG)
    assert fam["bare"] == ("pneumothorax", "no pneumothorax") and len(syn) == 2


class FakeEncoder:
    name, revision = "fake/enc", "0123456789"

    def similarities(self, image, texts):
        return np.arange(len(texts), dtype=float)[::-1] / 10, len(texts)   # pos always 0.1 above its neg


def test_margins_pair_positive_with_its_negative():
    fam, syn = prompt_pairs(item("yes_is_abnormal", "mass", "Lung", "CT"), CFG)
    ev = encoder_check(FakeEncoder(), None, fam, syn)
    assert ev.status == "ok" and np.isclose(ev.score, 0.1)
    assert all(np.isclose(v["margin"], 0.1) for v in ev.detail["pairs"].values())
