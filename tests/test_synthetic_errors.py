"""Synthetic claim errors (plan section 12): one labelled error per record, nothing guessed, never mixed."""

from __future__ import annotations

import pytest

from src.claim_extraction.claims import ClinicalClaim
from src.claim_extraction.synthetic_errors import (
    PROVENANCE, SEVERITY_GRADES, TEMPORAL_PHRASES, ErrorType, generate_errors, perturb, render_claim,
    split_by_provenance,
)

FINDINGS = ["pleural effusion", "pneumothorax", "cardiomegaly", "consolidation"]
LOCATIONS = ["upper lobe", "lower lobe", "costophrenic angle"]
EFFUSION = ClinicalClaim(finding="pleural effusion", laterality="left", severity="moderate",
                         anatomical_location="lower lobe", supporting_evidence=["SYNTHETIC sentence"],
                         source_text="SYNTHETIC")


def test_false_positive_never_reuses_reference_findings():
    for seed in range(20):
        err = perturb(EFFUSION, "false_positive_finding", seed=seed, finding_vocabulary=FINDINGS,
                      reference_findings=["Cardiomegaly"])
        assert err.claim.finding in {"pneumothorax", "consolidation"} and err.claim.present
    assert perturb(EFFUSION, ErrorType.FALSE_POSITIVE_FINDING, finding_vocabulary=["pleural effusion"]) is None


def test_each_error_changes_exactly_the_named_field():
    expectations = {
        ErrorType.WRONG_NEGATION: ("present", False),
        ErrorType.WRONG_LATERALITY: ("laterality", "right"),
    }
    for et, (field_name, value) in expectations.items():
        err = perturb(EFFUSION, et)
        assert err.changed_field == field_name and getattr(err.claim, field_name) == value
    loc = perturb(EFFUSION, ErrorType.WRONG_LOCATION, location_vocabulary=LOCATIONS)
    assert loc.claim.anatomical_location in {"upper lobe", "costophrenic angle"}
    sev = perturb(EFFUSION, ErrorType.WRONG_SEVERITY)
    assert sev.claim.severity in SEVERITY_GRADES and sev.claim.severity != "moderate"
    tmp = perturb(EFFUSION, ErrorType.UNSUPPORTED_TEMPORAL_COMPARISON)
    assert tmp.claim.temporal_comparison in TEMPORAL_PHRASES
    for err in (loc, sev, tmp):
        untouched = {k: v for k, v in err.claim.to_dict().items()
                     if k not in (err.changed_field, "supporting_evidence", "source_text", "extraction_method")}
        assert untouched == {k: v for k, v in EFFUSION.to_dict().items() if k in untouched}


def test_inapplicable_perturbations_return_none():
    bare = ClinicalClaim(finding="pleural effusion")                       # nothing else known
    assert perturb(bare, ErrorType.WRONG_LATERALITY) is None
    assert perturb(bare, ErrorType.WRONG_LOCATION, location_vocabulary=LOCATIONS) is None
    assert perturb(bare, ErrorType.WRONG_SEVERITY) is None
    assert perturb(ClinicalClaim(finding="x", severity="small"), ErrorType.WRONG_SEVERITY) is None
    assert perturb(ClinicalClaim(finding="x", temporal_comparison="stable"),
                   ErrorType.UNSUPPORTED_TEMPORAL_COMPARISON) is None
    bilateral = perturb(ClinicalClaim(finding="x", laterality="bilateral"), ErrorType.WRONG_LATERALITY)
    assert bilateral.claim.laterality in {"left", "right"}


def test_records_are_synthetic_deterministic_and_drop_evidence():
    a = generate_errors([EFFUSION], seed=3, finding_vocabulary=FINDINGS, location_vocabulary=LOCATIONS)
    b = generate_errors([EFFUSION], seed=3, finding_vocabulary=FINDINGS, location_vocabulary=LOCATIONS)
    assert [e.to_dict() for e in a] == [e.to_dict() for e in b]
    assert {e.error_type for e in a} == set(ErrorType)                       # all six apply to this claim
    for err in a:
        assert err.provenance == PROVENANCE and err.claim.extraction_method == PROVENANCE
        assert err.claim.supporting_evidence == [] and err.claim.source_text is None
        assert err.source_claim is EFFUSION


def test_split_by_provenance_refuses_unlabelled_records():
    synthetic = [e.to_dict() for e in generate_errors([EFFUSION], error_types=["wrong_negation"])]
    natural = [{"provenance": "natural_model_output", "error_type": "false_positive_finding"}]
    groups = split_by_provenance(synthetic + natural)
    assert set(groups) == {PROVENANCE, "natural_model_output"}
    with pytest.raises(ValueError):
        split_by_provenance(synthetic + [{"error_type": "wrong_negation"}])


def test_render_claim_templates():
    assert render_claim(EFFUSION) == "There is moderate left pleural effusion in the lower lobe."
    assert render_claim(ClinicalClaim(finding="pneumothorax", present=False)) == "No pneumothorax."
    tmp = perturb(EFFUSION, ErrorType.UNSUPPORTED_TEMPORAL_COMPARISON)
    assert render_claim(tmp.claim).endswith(f", {tmp.claim.temporal_comparison}.")
