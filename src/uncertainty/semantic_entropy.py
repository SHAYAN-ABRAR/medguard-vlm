"""Discrete semantic entropy (baseline B2) over sampled answers.

Definition. Sample N answers to the same question and group them into meaning
clusters. Estimate each cluster's probability by its relative frequency, then
take the Shannon entropy of that distribution. This is the "discrete" variant of
semantic entropy, which needs no token probabilities (Farquhar et al., Nature
2024). Wienholt et al. (Eur Radiol 2026) applied it to radiology VLMs with 15
samples at temperature 1.0, using log base 10.

Clustering decides what the score means, so it is explicit:

* Closed yes/no questions use ``cluster_closed_answers``. Answers are grouped
  by the polarity they commit to (``canonical_yes_no``). Answers that commit to
  neither form one "unparsed" cluster by default; ``unparsed="singletons"``
  treats each as its own meaning instead (a higher-entropy, more cautious
  choice).
* Open-ended answers use ``cluster_by_equivalence``. An answer joins the first
  cluster whose representative it is *mutually* equivalent to (bidirectional
  entailment; Kuhn et al., ICLR 2023). The equivalence judge is injected and must
  be a LOCAL model for this project. Wienholt et al. used the same hosted GPT
  model as judge, which this project does not use. ``normalized_exact_match``
  exists only as a weak default for tests. Results clustered with it must not be
  reported as entailment-based semantic entropy.

Budgets. ``entropy_at_budgets`` scores the first k samples of ONE sample
sequence for each budget k (default 2/3/5/10/15). Budgets are therefore nested:
a larger budget adds samples and never redraws them, and budget k costs k
generations. Greedy clustering assigns sample i using only samples before it,
so truncating the cluster ids equals re-clustering the prefix.

Log base. The base rescales the score but never changes a ranking, so selective
risk at matched coverage is unaffected. Entropy thresholds, however, do not
transfer across bases, budgets or numbers of possible clusters: 0.3 and 0.6
were 1/4 and 1/2 of log10(15) in Wienholt et al.

Caveat for claim-level use. Semantic entropy measures inconsistency, not
support for a particular claim. If the greedy answer asserts an abnormality
and all samples deny it, the entropy is 0 ("confident") even though the claim is
contradicted. ``claim_agreement`` (the share of samples that repeat the claimed
answer) is offered as a variant for that case. It is NOT the published B2
score, and results using it must be labelled as a variant.

Nothing here has been run on study data yet: the module is unit-tested only.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Sequence

from ..preprocessing.text import canonical_yes_no, normalize_answer

DEFAULT_BUDGETS: tuple[int, ...] = (2, 3, 5, 10, 15)
UNPARSED = "unparsed"

Equivalence = Callable[[str, str], bool]


def discrete_semantic_entropy(cluster_ids: Sequence[Hashable], base: float = math.e) -> float:
    """Entropy of the empirical cluster distribution of the sampled answers."""
    n = len(cluster_ids)
    if n == 0:
        raise ValueError("discrete semantic entropy needs at least one sampled answer")
    if base <= 1:
        raise ValueError("log base must be > 1")
    h = -sum((c / n) * math.log(c / n) for c in Counter(cluster_ids).values())
    return max(0.0, h / math.log(base))


def max_entropy(n_clusters: int, base: float = math.e) -> float:
    """Largest attainable entropy with ``n_clusters`` equally frequent clusters."""
    if n_clusters < 1:
        raise ValueError("n_clusters must be >= 1")
    return math.log(n_clusters) / math.log(base)


def cluster_closed_answers(answers: Iterable[str | None], unparsed: str = "single_cluster") -> list[str]:
    """Cluster yes/no answers by committed polarity ("yes", "no"; else unparsed)."""
    if unparsed not in ("single_cluster", "singletons"):
        raise ValueError("unparsed must be 'single_cluster' or 'singletons'")
    ids: list[str] = []
    for i, answer in enumerate(answers):
        label = canonical_yes_no(answer)
        if label is None:
            label = UNPARSED if unparsed == "single_cluster" else f"{UNPARSED}:{i}"
        ids.append(label)
    return ids


def normalized_exact_match(a: str, b: str) -> bool:
    """Weak equivalence for tests: identical after lower-casing and stripping punctuation and articles."""
    return normalize_answer(a) == normalize_answer(b)


def cluster_by_equivalence(answers: Sequence[str], equivalent: Equivalence) -> list[int]:
    """Greedy bidirectional clustering: join the first cluster whose representative is mutually equivalent."""
    representatives: list[str] = []
    ids: list[int] = []
    for answer in answers:
        for k, rep in enumerate(representatives):
            if equivalent(answer, rep) and equivalent(rep, answer):
                ids.append(k)
                break
        else:
            representatives.append(answer)
            ids.append(len(representatives) - 1)
    return ids


def entropy_at_budgets(cluster_ids: Sequence[Hashable], budgets: Sequence[int] = DEFAULT_BUDGETS,
                       base: float = math.e) -> dict[int, float]:
    """Entropy of the first k samples for each budget k (nested prefixes of one sample sequence)."""
    out: dict[int, float] = {}
    for k in budgets:
        if k < 1:
            raise ValueError("budgets must be >= 1")
        if k > len(cluster_ids):
            raise ValueError(f"budget {k} exceeds the {len(cluster_ids)} samples available")
        out[k] = discrete_semantic_entropy(cluster_ids[:k], base=base)
    return out


def claim_agreement(cluster_ids: Sequence[Hashable], claimed: Hashable) -> float:
    """Share of samples in the claimed answer's cluster (variant; not the published B2 score)."""
    if not cluster_ids:
        raise ValueError("claim agreement needs at least one sampled answer")
    return sum(1 for c in cluster_ids if c == claimed) / len(cluster_ids)
