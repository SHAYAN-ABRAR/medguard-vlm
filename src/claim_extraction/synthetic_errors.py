"""Synthetic clinical-claim errors (project plan section 12), kept apart from natural errors.

``perturb`` takes a claim that the reference supports and returns a copy with
exactly one injected error, recording the error type:

=================================  ============================================================
false_positive_finding             a finding absent from the reference is asserted present
wrong_negation                     presence flipped (present <-> absent)
wrong_laterality                   left <-> right; bilateral -> one side
wrong_location                     anatomical location replaced by another from a vocabulary
wrong_severity                     severity moved to another grade (mild / moderate / severe)
unsupported_temporal_comparison    a comparison with a prior study is added; none was given
=================================  ============================================================

Rules:

* **Labels are synthetic.** Every record carries ``provenance =
  "synthetic_perturbation"``. Never present one as radiologist-verified, and
  never pool synthetic and natural errors in one metric (``split_by_provenance``
  refuses unlabelled records).
* **Nothing is guessed.** A perturbation that does not apply (unknown laterality,
  no location, a severity outside the three grades) returns ``None``.
* **No invented findings.** Findings and locations come only from the
  vocabularies passed in.
* **Determinism.** The choice among alternatives depends only on (seed, claim,
  error type).
* **Evidence is dropped.** The perturbed claim keeps no supporting evidence or
  source text, because the original evidence does not support it.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

from ..preprocessing.text import normalize_answer
from .claims import ClinicalClaim

GENERATOR_VERSION = "2026-12-16.1"
PROVENANCE = "synthetic_perturbation"


class ErrorType(str, Enum):
    FALSE_POSITIVE_FINDING = "false_positive_finding"
    WRONG_NEGATION = "wrong_negation"
    WRONG_LATERALITY = "wrong_laterality"
    WRONG_LOCATION = "wrong_location"
    WRONG_SEVERITY = "wrong_severity"
    UNSUPPORTED_TEMPORAL_COMPARISON = "unsupported_temporal_comparison"


SEVERITY_GRADES = ("mild", "moderate", "severe")
LATERALITY_ALTERNATIVES = {"left": ("right",), "right": ("left",), "bilateral": ("left", "right")}
TEMPORAL_PHRASES = ("increased since the prior study", "decreased since the prior study",
                    "new since the prior study", "unchanged from the prior study")


@dataclass(frozen=True)
class SyntheticError:
    claim: ClinicalClaim
    error_type: ErrorType
    source_claim: ClinicalClaim
    changed_field: str
    seed: int
    generator_version: str = GENERATOR_VERSION
    provenance: str = PROVENANCE

    def to_dict(self) -> dict[str, Any]:
        return {"claim": self.claim.to_dict(), "error_type": self.error_type.value,
                "source_claim": self.source_claim.to_dict(), "changed_field": self.changed_field,
                "seed": self.seed, "generator_version": self.generator_version, "provenance": self.provenance}


def _rng(seed: int, claim: ClinicalClaim, error_type: ErrorType) -> random.Random:
    key = json.dumps([seed, claim.to_dict(), error_type.value], sort_keys=True, default=str)
    return random.Random(int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:16], 16))


def _norm(text: str | None) -> str:
    return normalize_answer(text)


def _replace(claim: ClinicalClaim, **changes: Any) -> ClinicalClaim:
    return dataclasses.replace(claim, supporting_evidence=[], source_text=None,
                               extraction_method=PROVENANCE, **changes)


def perturb(claim: ClinicalClaim, error_type: ErrorType | str, *, seed: int = 0,
            finding_vocabulary: Sequence[str] = (), location_vocabulary: Sequence[str] = (),
            reference_findings: Iterable[str] = ()) -> SyntheticError | None:
    """Inject one error of ``error_type`` into ``claim``; None when it does not apply."""
    et = ErrorType(error_type)
    rng = _rng(seed, claim, et)
    changed: ClinicalClaim | None = None
    field_name = ""

    if et is ErrorType.FALSE_POSITIVE_FINDING:
        excluded = {_norm(f) for f in reference_findings} | {_norm(claim.finding)}
        candidates = sorted({f for f in finding_vocabulary if _norm(f) not in excluded})
        if candidates:
            changed = ClinicalClaim(finding=rng.choice(candidates), present=True, extraction_method=PROVENANCE)
            field_name = "finding"
    elif et is ErrorType.WRONG_NEGATION:
        changed, field_name = _replace(claim, present=not claim.present), "present"
    elif et is ErrorType.WRONG_LATERALITY:
        options = LATERALITY_ALTERNATIVES.get((claim.laterality or "").lower())
        if options:
            changed, field_name = _replace(claim, laterality=rng.choice(options)), "laterality"
    elif et is ErrorType.WRONG_LOCATION:
        if claim.anatomical_location is not None:
            candidates = sorted({loc for loc in location_vocabulary if _norm(loc) != _norm(claim.anatomical_location)})
            if candidates:
                changed, field_name = _replace(claim, anatomical_location=rng.choice(candidates)), "anatomical_location"
    elif et is ErrorType.WRONG_SEVERITY:
        current = (claim.severity or "").lower()
        if claim.present and current in SEVERITY_GRADES:
            changed = _replace(claim, severity=rng.choice([g for g in SEVERITY_GRADES if g != current]))
            field_name = "severity"
    elif et is ErrorType.UNSUPPORTED_TEMPORAL_COMPARISON:
        if claim.temporal_comparison is None:
            changed = _replace(claim, temporal_comparison=rng.choice(TEMPORAL_PHRASES))
            field_name = "temporal_comparison"

    if changed is None:
        return None
    return SyntheticError(claim=changed, error_type=et, source_claim=claim, changed_field=field_name, seed=seed)


def generate_errors(claims: Sequence[ClinicalClaim], error_types: Iterable[ErrorType | str] = tuple(ErrorType), *,
                    seed: int = 0, finding_vocabulary: Sequence[str] = (),
                    location_vocabulary: Sequence[str] = ()) -> list[SyntheticError]:
    """All applicable single-error perturbations of the reference-supported ``claims``."""
    types = [ErrorType(t) for t in error_types]
    reference = [c.finding for c in claims]
    out: list[SyntheticError] = []
    for claim in claims:
        for et in types:
            err = perturb(claim, et, seed=seed, finding_vocabulary=finding_vocabulary,
                          location_vocabulary=location_vocabulary, reference_findings=reference)
            if err is not None:
                out.append(err)
    return out


def split_by_provenance(records: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group error records by provenance; refuse records without one, so pools never mix silently."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        prov = rec.get("provenance")
        if not prov:
            raise ValueError("error record without provenance: synthetic and natural errors must stay separate")
        groups.setdefault(prov, []).append(rec)
    return groups


def render_claim(claim: ClinicalClaim) -> str:
    """A plain template sentence for a claim (for synthetic text; not a report generator)."""
    if not claim.present:
        text = f"No {claim.finding}"
    else:
        text = "There is " + " ".join(w for w in (claim.severity, claim.laterality, claim.finding) if w)
    if claim.anatomical_location:
        text += f" in the {claim.anatomical_location}"
    if claim.temporal_comparison:
        text += f", {claim.temporal_comparison}"
    return text + "."
