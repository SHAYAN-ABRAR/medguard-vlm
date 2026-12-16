"""Answer normalization for closed-ended VQA scoring.

Deliberately simple and documented: lower-casing, punctuation removal,
article removal and a closed yes/no canonicalization. Free-text answers need a
semantic comparison and are not scored by exact match in the pilot.
"""

from __future__ import annotations

import re
import string

_ARTICLES = {"a", "an", "the"}
_PUNCT = re.compile(f"[{re.escape(string.punctuation.replace('-', ''))}]")
YES_TOKENS = {"yes", "yeah", "yep", "true", "correct", "affirmative"}
NO_TOKENS = {"no", "nope", "false", "incorrect", "negative", "not"}


def normalize_answer(text: str | None) -> str:
    if text is None:
        return ""
    t = text.strip().lower()
    t = _PUNCT.sub(" ", t)
    tokens = [tok for tok in t.split() if tok not in _ARTICLES]
    return " ".join(tokens)


def canonical_yes_no(text: str | None) -> str | None:
    """Return "yes"/"no" if the answer commits to one, else None.

    Uses only the first token after normalization ("Yes, there is ..." -> yes;
    "No." -> no). Hedged or other answers return None (= unparseable).
    """
    norm = normalize_answer(text)
    if not norm:
        return None
    first = norm.split()[0]
    if first in YES_TOKENS:
        return "yes"
    if first in NO_TOKENS:
        return "no"
    return None


def is_yes_no_reference(reference: str | None) -> bool:
    return normalize_answer(reference) in {"yes", "no"}


def closed_answer_correct(prediction: str | None, reference: str | None) -> bool | None:
    """Correctness for closed questions; None if the reference is not yes/no."""
    if not is_yes_no_reference(reference):
        return None
    return canonical_yes_no(prediction) == normalize_answer(reference)
