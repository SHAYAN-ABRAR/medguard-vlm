import inspect

import pytest

from src.claim_extraction import abnormality_polarity as ap
from src.claim_extraction.abnormality_polarity import Polarity, classify_question

CASES = [
    ("Is there a pneumothorax?", Polarity.YES_IS_ABNORMAL),
    ("Is the heart enlarged?", Polarity.YES_IS_ABNORMAL),
    ("Is this chest x-ray abnormal?", Polarity.YES_IS_ABNORMAL),
    ("Is there a midline shift?", Polarity.YES_IS_ABNORMAL),
    ("Can you appreciate a pleural effusion?", Polarity.YES_IS_ABNORMAL),
    ("Are the ventricles larger than normal?", Polarity.YES_IS_ABNORMAL),
    ("Is there air in the peritoneal cavity?", Polarity.YES_IS_ABNORMAL),
    ("Is the heart size normal?", Polarity.NO_IS_ABNORMAL),
    ("Is the trachea midline?", Polarity.NO_IS_ABNORMAL),
    ("Are the costophrenic angles sharp?", Polarity.NO_IS_ABNORMAL),
    ("Is there no evidence of pneumothorax?", Polarity.NO_IS_ABNORMAL),
    ("Are the lungs free of consolidation?", Polarity.NO_IS_ABNORMAL),
    ("Is the celiac trunk patent?", Polarity.NO_IS_ABNORMAL),
    ("Is this a CT?", Polarity.EXCLUDED),
    ("Was IV contrast given?", Polarity.EXCLUDED),
    ("Is this an axial plane image?", Polarity.EXCLUDED),
    ("Is the patient intubated?", Polarity.EXCLUDED),
    ("Is the mass calcified?", Polarity.EXCLUDED),
    ("Is the pancreatic mass enhancing?", Polarity.EXCLUDED),
    ("Is this a hepatic mass?", Polarity.EXCLUDED),
    ("Are there multiple lesions?", Polarity.EXCLUDED),
    ("Is the right hemidiaphragm higher than the left?", Polarity.EXCLUDED),
    ("Is the liver visualized?", Polarity.EXCLUDED),
    ("Is the celiac trunk visualized and patent?", Polarity.EXCLUDED),
    ("Is there not a fracture?", Polarity.EXCLUDED),
    ("Is the enlarged heart normal?", Polarity.EXCLUDED),
    ("Is there air in the bowel?", Polarity.UNCLASSIFIED),
]


@pytest.mark.parametrize("question,expected", CASES)
def test_polarity_cases(question, expected):
    assert classify_question(question).polarity == expected


def test_case_and_punctuation_insensitive():
    assert classify_question("IS THERE A PNEUMOTHORAX???").polarity == Polarity.YES_IS_ABNORMAL


def test_classifier_reads_question_text_only():
    # label-leakage guard: the public classifier takes a single text argument
    params = list(inspect.signature(classify_question).parameters)
    assert params == ["text"]


def test_abnormal_answer_mapping():
    assert Polarity.YES_IS_ABNORMAL.abnormal_answer == "yes"
    assert Polarity.NO_IS_ABNORMAL.abnormal_answer == "no"
    assert Polarity.EXCLUDED.abnormal_answer is None
    assert not Polarity.UNCLASSIFIED.usable


def test_rules_version_is_set():
    assert ap.RULES_VERSION.count(".") >= 1
