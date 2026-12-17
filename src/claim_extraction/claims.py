"""Claim representations.

``ClinicalClaim`` is the general, extensible representation required by the
project plan (finding, location, laterality, severity, negation, uncertainty,
temporal comparison, supporting evidence). Attributes that an extractor cannot
determine stay ``None`` - they are never guessed.

``QuestionItem`` / ``AbnormalityClaim`` are the narrow units of the first
research pilot: a closed yes/no radiology question whose abnormality polarity
is known from rules on the question text, and a model assertion of that
abnormality.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from typing import Any

from .abnormality_polarity import Polarity


@dataclass
class ClinicalClaim:
    finding: str
    present: bool = True                       # False = the claim asserts absence (negation)
    anatomical_location: str | None = None
    laterality: str | None = None              # left | right | bilateral | None (unknown)
    severity: str | None = None
    uncertainty: str | None = None             # hedging expression, if any ("possible", "likely")
    temporal_comparison: str | None = None     # e.g. "increased since prior"
    supporting_evidence: list[str] = field(default_factory=list)
    source_text: str | None = None
    extraction_method: str = "unspecified"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class QuestionItem:
    """A polarity-classified closed yes/no question from the pilot question pool."""
    item_id: str
    dataset_name: str
    official_split: str
    partition: str
    case_group: str
    local_image_path: str
    organ: str | None
    question: str
    polarity: str
    polarity_rule: str
    polarity_matched: str | None
    reference_answer: str                      # canonical "yes" / "no"
    question_type: str | None = None
    phrase_type: str | None = None
    modality: str | None = None                # source-stated modality (SLAKE); None for older pools

    @property
    def abnormal_answer(self) -> str:
        ans = Polarity(self.polarity).abnormal_answer
        if ans is None:
            raise ValueError(f"item {self.item_id} has non-usable polarity {self.polarity}")
        return ans

    @property
    def reference_asserts_abnormality(self) -> bool:
        return self.reference_answer == self.abnormal_answer

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "QuestionItem":
        return cls(**d)


def tie_key(item_id: str) -> float:
    """Deterministic pseudo-random tie-breaker in [0, 1) derived from an item id."""
    return int(hashlib.sha256(item_id.encode("utf-8")).hexdigest()[:12], 16) / 16**12


@dataclass
class AbnormalityClaim:
    """The model asserted the abnormality of ``item`` at look L1."""
    item: QuestionItem
    z: dict[str, float]                        # look id -> log-odds of asserting the abnormality
    costs: dict[str, dict[str, float | None]]  # look id -> cost record
    clinical: ClinicalClaim | None = None

    @property
    def supported(self) -> bool:
        return self.item.reference_asserts_abnormality

    @property
    def error(self) -> int:
        """1 if the claim is unsupported by the reference (the pilot's error type)."""
        return 0 if self.supported else 1
