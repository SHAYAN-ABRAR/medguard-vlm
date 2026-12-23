"""Matched pairs of real chest X-rays for one yes/no question (Sprint 5, tasks 3 and 6).

A pair is two different films and the same question about one finding: the reference says the
finding is present in one film and explicitly absent in the other. A label that is missing,
uncertain or disputed makes the film ineligible for that question; it never counts as "absent".

Matching makes the two films alike in everything known about them except the finding. It does not
make the finding the only difference, so a pair is not evidence of a causal effect of the finding.

Works on public file layouts and artificial data here. On real data it runs only in the
researcher's own authorized terminal, and nothing in this module prints.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from ..claim_extraction.abnormality_polarity import Polarity, classify_question
from ..preprocessing.text import canonical_yes_no
from .adapters._tabular import find_ci, pick, read_csv, to_float
from .fresh_data import ABNORMALITY_CONTENT, _group
from .schema import MedicalSample
from .splits import assert_no_official_test
from .validation import near_duplicate_pairs

# VinDr-CXR's 22 local findings. The six global labels are overall impressions that follow from the findings, so they are not matched on.
VINDR_LOCAL = ("Aortic enlargement", "Atelectasis", "Cardiomegaly", "Calcification", "Clavicle fracture", "Consolidation", "Edema", "Emphysema",
               "Enlarged PA", "ILD", "Infiltration", "Lung cavity", "Lung cyst", "Lung Opacity", "Mediastinal shift", "Nodule/Mass", "Pulmonary fibrosis",
               "Pneumothorax", "Pleural thickening", "Pleural effusion", "Rib fracture", "Other lesion")
FORBIDDEN = 1e6                                        # far above any real matching cost
Question = tuple[str, str]                             # (label the answer comes from, exact question text)


@dataclass
class Film:
    group: str                                         # pseudonymous patient key; image key where the provider removed patient IDs
    path: str                                          # relative to the dataset folder
    answers: dict[Question, str]                       # "yes" or "no"; a question the film is not eligible for is absent
    profile: dict[str, float]                          # label -> how strongly it was reported (0 to 1); used for matching only
    traits: dict[str, Any] = field(default_factory=dict)   # view, sex, age, size; None or absent = unknown


def vindr_films(raw_dir: Path, findings: dict[str, str], ask: str, readers: int = 3) -> tuple[list[Film], dict[str, int]]:
    """VinDr-CXR official TRAINING labels, one row per film and reader. Eligible: every reader wrote the same explicit 0 or 1."""
    path = find_ci(Path(raw_dir), "annotations/image_labels_train.csv")
    if path is None:
        raise FileNotFoundError("annotations/image_labels_train.csv")
    rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in read_csv(path):
        absent = [c for c in (*findings, *VINDR_LOCAL) if c.lower() not in {k.lower() for k in row}] if not rows else []
        if absent:
            raise KeyError(f"no column for {absent}; check the label names here and in the configuration against the file header")
        rows[pick(row, "image_id")].append(row)
    films, dropped = [], Counter()
    for image, marks in rows.items():
        complete = len(marks) == readers == len({pick(r, "rad_id") for r in marks})
        answers = {}
        for label, phrase in findings.items():
            votes = [to_float(pick(r, label)) for r in marks]
            if not complete:
                dropped["not read by exactly three readers"] += 1
            elif None in votes:
                dropped["a reader left the label empty"] += 1
            elif len(set(votes)) > 1:
                dropped["readers disagree"] += 1
            else:
                answers[(label, ask.format(finding=phrase))] = {1.0: "yes", 0.0: "no"}[votes[0]]
        if answers:
            films.append(Film("image_" + hashlib.sha256(f"vindr_cxr:{image}".encode()).hexdigest()[:16], f"train/{image}.dicom", answers,
                              {c: sum(to_float(pick(r, c)) or 0 for r in marks) / readers for c in VINDR_LOCAL}))
    return films, dict(dropped)


def mimic_films(samples: Iterable[MedicalSample], labels_dir: Path, findings: dict[str, str]) -> tuple[list[Film], dict[str, int]]:
    """MIMIC-Ext-MIMIC-CXR-VQA questions about one listed finding, on frontal films.

    Eligible: the dataset's answer, CheXpert and NegBio all state the same thing explicitly for the
    study. All three are read from the report by software, so these are weaker labels than VinDr's.
    The question is the dataset's own template with its arguments filled in, because the released
    wordings are paraphrased and rarely repeat exactly."""
    samples = list(samples)
    assert_no_official_test(samples)

    def table(name: str, key: str) -> dict[str, dict[str, str]]:
        path = find_ci(Path(labels_dir), f"mimic-cxr-2.0.0-{name}.csv.gz", f"mimic-cxr-2.0.0-{name}.csv")
        if path is None:
            raise FileNotFoundError(f"mimic-cxr-2.0.0-{name}.csv.gz")
        return {pick(r, key): r for r in read_csv(path)}

    chexpert, negbio, meta = table("chexpert", "study_id"), table("negbio", "study_id"), table("metadata", "dicom_id")
    films, dropped = {}, Counter()
    for s in samples:
        arguments = s.extra.get("template_arguments") or {}
        attribute = list((arguments.get("attribute") or {}).values())
        if s.answer_type != "closed" or s.extra.get("content_type") not in ABNORMALITY_CONTENT or len(attribute) != 1 or attribute[0] not in findings:
            dropped["not a yes/no question about one listed finding"] += 1
            continue
        text = s.extra.get("template") or ""
        for kind, values in arguments.items():
            text = text.replace("${" + kind + "}", str(values.get("0", "")))
        if "${" in text or classify_question(text).polarity is not Polarity.YES_IS_ABNORMAL:
            dropped["the filled-in template does not ask whether the finding is present"] += 1
            continue
        label, answer = findings[attribute[0]], canonical_yes_no(s.reference_answer)
        stated = [to_float(pick(t.get(s.study_id, {}), label)) for t in (chexpert, negbio)]
        view = pick(meta.get(s.image_id, {}), "ViewPosition")
        if stated != [1.0 if answer == "yes" else 0.0] * 2:
            dropped["the report labels do not state the same answer explicitly"] += 1
        elif view not in ("PA", "AP"):
            dropped["not a frontal view"] += 1
        else:
            if s.image_id not in films:
                width, height = (to_float(pick(meta[s.image_id], c)) for c in ("Columns", "Rows"))
                others = {c: {1.0: 1.0, -1.0: 0.5}.get(to_float(v), 0.0) for c, v in chexpert[s.study_id].items() if c not in ("subject_id", "study_id")}
                films[s.image_id] = Film(_group(s), s.local_image_path, {}, others, {"view": view, **size_traits(width, height)})
            films[s.image_id].answers[(label, text)] = answer
    return list(films.values()), dict(dropped)


def size_traits(width: float | None, height: float | None) -> dict[str, float | None]:
    return {"width": width, "height": height, "log_aspect": float(np.log(width / height)) if width and height else None}


def dicom_traits(path: Path) -> dict[str, Any]:
    """Header fields VinDr-CXR kept. The hospital is not among them; stored bits and polarity are the only hint of the scanner."""
    import pydicom

    ds = pydicom.dcmread(path, stop_before_pixels=True)
    age = str(ds.get("PatientAge") or "").strip().upper().rstrip("Y")
    return {"sex": str(ds.get("PatientSex") or "").strip().upper() or None, "age": float(age) if age.isdigit() and int(age) > 0 else None,
            "bits": int(ds.BitsStored), "photometric": str(ds.PhotometricInterpretation), **size_traits(float(ds.Columns), float(ds.Rows))}


def one_film_per_patient(films: list[Film], seed: int) -> list[Film]:
    order = sorted(films, key=lambda f: f.path)
    return sorted({order[i].group: order[i] for i in np.random.default_rng(seed).permutation(len(order))}.values(), key=lambda f: f.path)


def drop_near_duplicates(films: list[Film], hashes: dict[str, str], bits: int) -> list[Film]:
    """Keep the first film of every near-duplicate pair, so that no two films left are within ``bits`` of each other."""
    films, gone = sorted(films, key=lambda f: f.path), set()
    for i, j, _ in sorted(near_duplicate_pairs([hashes[f.path] for f in films], bits)):
        if i not in gone:
            gone.add(j)
    return [f for i, f in enumerate(films) if i not in gone]


def _cost(yes: list[Film], no: list[Film], label: str, rules: dict[str, Any]) -> np.ndarray:
    """Distance in the other findings and the numeric traits; FORBIDDEN outside the limits. Unknown matches only unknown."""
    others = sorted({c for f in yes + no for c in f.profile} - {label})
    cost = cdist(*(np.array([[f.profile.get(c, 0.0) for c in others] + [0.0] for f in side]) for side in (yes, no)), "cityblock")
    bad = cost > rules["other_findings_max"] + 1e-9
    for name in rules["exact"]:
        a, b = (np.array([str(f.traits.get(name)) for f in side]) for side in (yes, no))
        bad |= a[:, None] != b[None, :]
    for name, limit in rules["calipers"].items():
        a, b = (np.array([np.nan if f.traits.get(name) is None else f.traits[name] for f in side], dtype=float) for side in (yes, no))
        gap = np.abs(a[:, None] - b[None, :])
        bad |= (np.isnan(a)[:, None] != np.isnan(b)[None, :]) | (gap > limit + 1e-9)
        cost += np.nan_to_num(gap) / limit
    return np.where(bad, FORBIDDEN, cost)


def match_pairs(films: list[Film], rules: dict[str, Any], seed: int, cap: int | None = None) -> list[dict[str, Any]]:
    """As many pairs as the limits allow, closest first in total cost; at most ``cap`` per question, each film once overall.

    Expects one film per patient. Questions with the fewest positive films choose first."""
    films, rng, used, pairs = sorted(films, key=lambda f: f.path), np.random.default_rng(seed), set(), []
    positives = Counter(q for f in films for q, a in f.answers.items() if a == "yes")
    for q in sorted(positives, key=lambda k: (positives[k], k)):
        yes, no = ([f for f in films if f.answers.get(q) == a and f.group not in used] for a in ("yes", "no"))
        if not yes or not no:
            continue
        cost = _cost(yes, no, q[0], rules)
        found = [(yes[i], no[j]) for i, j in zip(*linear_sum_assignment(cost)) if cost[i, j] < FORBIDDEN]
        for k in rng.permutation(len(found))[:cap]:
            pairs.append({"finding": q[0], "question": q[1], "yes": found[k][0], "no": found[k][1]})
            used |= {f.group for f in found[k]}
    return pairs


def draw_unmatched(films: list[Film], n: int, seed: int) -> list[dict[str, Any]]:
    """A random sample with one randomly chosen eligible question per film, so answers keep the source's own mix."""
    films, rng = sorted(films, key=lambda f: f.path), np.random.default_rng(seed)
    out = []
    for i in rng.permutation(len(films))[:n]:
        asked = sorted(films[i].answers)
        q = asked[rng.integers(len(asked))]
        out.append({"finding": q[0], "question": q[1], "answer": films[i].answers[q], "film": films[i]})
    return out


def stored(entry: dict[str, Any]) -> dict[str, Any]:
    """A pair or an unmatched question as it is written to a locked pool file."""
    return {k: {"group": v.group, "path": v.path, "traits": v.traits} if isinstance(v, Film) else v for k, v in entry.items()}


def balance(pairs: list[dict[str, Any]]) -> dict[str, float]:
    """Difference between the "yes" and the "no" films of a stored pool, per trait: standardised means for numbers, share of films for categories."""
    out = {}
    for name in sorted({t for p in pairs for side in ("yes", "no") for t in p[side]["traits"]}):
        a, b = ([p[side]["traits"].get(name) for p in pairs] for side in ("yes", "no"))
        known = [v for v in a + b if v is not None]
        if known and all(isinstance(v, (int, float)) for v in known):
            x, y = (np.array([v for v in side if v is not None], dtype=float) for side in (a, b))
            spread = np.sqrt((x.var() + y.var()) / 2) if len(x) and len(y) else 0.0
            out[name] = float((x.mean() - y.mean()) / spread) if spread else 0.0
        else:
            out[name] = max(abs(a.count(v) - b.count(v)) for v in set(a + b)) / len(pairs)
    return out
