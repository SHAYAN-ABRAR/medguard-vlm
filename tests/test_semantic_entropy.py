"""Discrete semantic entropy (B2): values, clustering rules and nested budgets."""

from __future__ import annotations

import math

import pytest

from src.uncertainty.semantic_entropy import (
    DEFAULT_BUDGETS, UNPARSED, claim_agreement, cluster_by_equivalence, cluster_closed_answers,
    discrete_semantic_entropy, entropy_at_budgets, max_entropy, normalized_exact_match,
)


def test_single_cluster_has_zero_entropy():
    assert discrete_semantic_entropy(["yes"] * 15) == 0.0


def test_known_values_and_bases():
    assert discrete_semantic_entropy(["a", "b"]) == pytest.approx(math.log(2))
    assert discrete_semantic_entropy(["a", "b"], base=2) == pytest.approx(1.0)
    # counts (2, 1, 1): -(0.5 ln 0.5 + 2 * 0.25 ln 0.25)
    assert discrete_semantic_entropy(["a", "a", "b", "c"]) == pytest.approx(1.0397207708)


def test_maximum_matches_wienholt_scale():
    """15 distinct meanings in log base 10 give log10(15) ~ 1.18, the maximum quoted by Wienholt et al."""
    h = discrete_semantic_entropy(list(range(15)), base=10)
    assert h == pytest.approx(math.log10(15)) and h == pytest.approx(max_entropy(15, base=10))
    assert round(h, 2) == 1.18


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        discrete_semantic_entropy([])
    with pytest.raises(ValueError):
        discrete_semantic_entropy(["a"], base=1)
    with pytest.raises(ValueError):
        cluster_closed_answers(["yes"], unparsed="drop")


def test_closed_answers_cluster_by_committed_polarity():
    answers = ["Yes, there is an effusion.", "No.", "yes", "Maybe", "Cannot be determined", None]
    assert cluster_closed_answers(answers) == ["yes", "no", "yes", UNPARSED, UNPARSED, UNPARSED]
    singles = cluster_closed_answers(answers, unparsed="singletons")
    assert singles[:3] == ["yes", "no", "yes"] and len(set(singles[3:])) == 3
    assert discrete_semantic_entropy(singles) > discrete_semantic_entropy(cluster_closed_answers(answers))


def test_equivalence_clustering_requires_mutual_entailment():
    entails = {("pleural effusion", "effusion"), ("effusion", "pleural effusion"),
               ("left effusion", "effusion")}                      # one direction only

    def judge(a: str, b: str) -> bool:
        return a == b or (a, b) in entails

    ids = cluster_by_equivalence(["effusion", "pleural effusion", "left effusion", "effusion"], judge)
    assert ids == [0, 0, 1, 0]          # one-way entailment does not merge "left effusion"


def test_exact_match_default_is_case_and_punctuation_insensitive():
    assert normalized_exact_match("A pleural effusion.", "pleural effusion")
    assert not normalized_exact_match("pleural effusion", "pneumothorax")
    assert cluster_by_equivalence(["Effusion.", "effusion", "Pneumothorax"], normalized_exact_match) == [0, 0, 1]


def test_budgets_are_nested_prefixes():
    ids = cluster_closed_answers(["yes", "no"] + ["yes"] * 13)
    scores = entropy_at_budgets(ids)
    assert sorted(scores) == list(DEFAULT_BUDGETS)
    assert scores[2] == pytest.approx(math.log(2))                  # first two samples disagree
    assert scores[15] == pytest.approx(discrete_semantic_entropy(ids))
    # greedy clustering of a prefix equals the truncated clustering of the whole sequence
    texts = ["effusion", "pneumothorax", "Effusion", "edema", "edema."]
    full = cluster_by_equivalence(texts, normalized_exact_match)
    for k in range(1, len(texts) + 1):
        assert cluster_by_equivalence(texts[:k], normalized_exact_match) == full[:k]
    with pytest.raises(ValueError):
        entropy_at_budgets(ids[:5])                                  # budget 10 > 5 samples


def test_entropy_is_blind_to_contradiction_but_agreement_is_not():
    """The documented caveat: all samples deny a claimed abnormality -> entropy 0, agreement 0."""
    ids = cluster_closed_answers(["no"] * 15)
    assert discrete_semantic_entropy(ids) == 0.0
    assert claim_agreement(ids, claimed="yes") == 0.0
    assert claim_agreement(cluster_closed_answers(["yes", "yes", "no", "Maybe"]), "yes") == 0.5


def test_small_budgets_underestimate_entropy_on_synthetic_clusters():
    """Plug-in discrete entropy is biased low at small budgets; the bias shrinks as the budget grows."""
    import numpy as np
    rng = np.random.default_rng(20261216)
    p, true = [0.8, 0.2], -(0.8 * math.log(0.8) + 0.2 * math.log(0.2))
    means = [np.mean([discrete_semantic_entropy(list(rng.choice(2, size=k, p=p))) for _ in range(3000)])
             for k in (2, 5, 15)]
    assert means[0] < means[1] < means[2] < true
    assert means[0] < 0.5 * true and means[2] > 0.85 * true
