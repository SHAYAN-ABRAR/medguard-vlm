"""Adaptive evidence acquisition: a generic policy interface and an offline simulator (Sprint 2, task 7).

Offline: every operation was run on every development claim beforehand, and a policy only
decides which results it would have paid for. Every learned part (logistic models over
acquired evidence, utility estimates, predictive models of unseen evidence) is fitted on
the training folds of grouped cross-fitting, so no claim is scored with its own label.

Policies (all exploratory; none is claimed to be new or better):
  random, fixed order, cost-guided (cheapest first), confidence-guided (keep acquiring in a
  fixed order while the claim is uncertain), utility-guided (largest estimated reduction
  in misclassification risk min(p, 1-p) per unit cost, from a Gaussian model of the unseen
  score given the acquired ones), and redundancy-penalized utility.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression

BASE = "L1"
CostFn = Callable[[str, frozenset], float]       # cost of acquiring op given what is already acquired


def grouped_folds(groups: np.ndarray, k: int, seed: int) -> list[np.ndarray]:
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    return [np.where(np.isin(groups, part))[0] for part in np.array_split(uniq, k)]


@dataclass
class FoldModels:
    """Models fitted on one training fold, cached by feature subset."""
    X: dict[str, np.ndarray]
    y: np.ndarray
    train: np.ndarray
    _lr: dict = field(default_factory=dict)
    _reg: dict = field(default_factory=dict)

    def _rows(self, cols: list[str]) -> np.ndarray:
        ok = np.all([np.isfinite(self.X[c][self.train]) for c in cols], axis=0)
        return self.train[ok]

    def p_error(self, subset: frozenset, x: dict[str, float]) -> float:
        cols = sorted(subset)
        if subset not in self._lr:
            rows = self._rows(cols)
            self._lr[subset] = LogisticRegression().fit(np.column_stack([self.X[c][rows] for c in cols]), self.y[rows])
        return float(self._lr[subset].predict_proba(np.array([[x[c] for c in cols]]))[0, 1])

    def predictive(self, subset: frozenset, op: str) -> tuple[LinearRegression, float]:
        key = (subset, op)
        if key not in self._reg:
            cols = sorted(subset)
            rows = self._rows(cols + [op])
            Z = np.column_stack([self.X[c][rows] for c in cols])
            reg = LinearRegression().fit(Z, self.X[op][rows])
            self._reg[key] = (reg, float(np.std(self.X[op][rows] - reg.predict(Z), ddof=1)))
        return self._reg[key]


@dataclass
class Context:
    models: FoldModels
    x: dict[str, float]                           # this claim's scores (NaN = op unavailable)
    ops: list[str]
    cost: CostFn
    rng: np.random.Generator
    corr: dict[tuple[str, str], float]           # |Spearman| on the training fold

    def affordable(self, acquired: frozenset, budget_left: float) -> list[str]:
        return [o for o in self.ops if o not in acquired and np.isfinite(self.x[o])
                and self.cost(o, acquired) <= budget_left + 1e-12]

    def risk(self, subset: frozenset) -> float:
        p = self.models.p_error(subset, self.x)
        return min(p, 1 - p)

    def expected_risk_after(self, subset: frozenset, op: str, draws: int = 32) -> float:
        reg, sd = self.models.predictive(subset, op)
        mu = float(reg.predict(np.array([[self.x[c] for c in sorted(subset)]]))[0])
        new = subset | {op}
        z = mu + sd * np.random.default_rng(0).standard_normal(draws)   # fixed draws: deterministic policy
        ps = [self.models.p_error(new, {**self.x, op: float(v)}) for v in z]
        return float(np.mean([min(p, 1 - p) for p in ps]))


class Policy:
    name = "abstract"

    def next_op(self, acquired: frozenset, budget_left: float, ctx: Context) -> str | None:
        raise NotImplementedError


class RandomPolicy(Policy):
    name = "random"

    def next_op(self, acquired, budget_left, ctx):
        options = ctx.affordable(acquired, budget_left)
        return str(ctx.rng.choice(options)) if options else None


class FixedOrderPolicy(Policy):
    def __init__(self, order: list[str], name: str = "fixed_order") -> None:
        self.order, self.name = order, name

    def next_op(self, acquired, budget_left, ctx):
        options = ctx.affordable(acquired, budget_left)
        return next((o for o in self.order if o in options), None)


class CostGuidedPolicy(Policy):
    name = "cost_guided"

    def next_op(self, acquired, budget_left, ctx):
        options = ctx.affordable(acquired, budget_left)
        return min(options, key=lambda o: (ctx.cost(o, acquired), o)) if options else None


class ConfidenceGuidedPolicy(FixedOrderPolicy):
    """Fixed order, but only while the claim's current misclassification risk is at least ``tau``."""

    def __init__(self, order: list[str], tau: float) -> None:
        super().__init__(order, f"confidence_guided(tau={tau:g})")
        self.tau = tau

    def next_op(self, acquired, budget_left, ctx):
        return super().next_op(acquired, budget_left, ctx) if ctx.risk(acquired) >= self.tau else None


class UtilityGuidedPolicy(Policy):
    """Largest estimated risk reduction per unit cost; stop when it falls below ``min_gain_per_cost``."""

    def __init__(self, min_gain_per_cost: float = 0.0, redundancy_penalty: float = 0.0) -> None:
        self.min_gain, self.penalty = min_gain_per_cost, redundancy_penalty
        self.name = (("redundancy_penalized" if redundancy_penalty else "utility_guided")
                     + f"(min_gain={min_gain_per_cost:g})")

    def next_op(self, acquired, budget_left, ctx):
        now, best, best_val = ctx.risk(acquired), None, self.min_gain
        for o in ctx.affordable(acquired, budget_left):
            gain = now - ctx.expected_risk_after(acquired, o)
            if self.penalty:
                gain *= 1 - self.penalty * max(ctx.corr.get((o, a), 0.0) for a in acquired)
            val = gain / max(ctx.cost(o, acquired), 1e-9)
            if val > best_val:
                best, best_val = o, val
        return best


def simulate(policy: Policy, X: dict[str, np.ndarray], y: np.ndarray, groups: np.ndarray, cost: CostFn,
             budget: float, k: int = 5, seed: int = 0) -> dict:
    """Cross-fitted P(error) per claim after the policy's acquisitions, and the cost it spent."""
    from scipy.stats import spearmanr

    ops = [o for o in X if o != BASE]
    n = len(y)
    p_err, spent, n_ops = np.full(n, np.nan), np.zeros(n), np.zeros(n, dtype=int)
    rng = np.random.default_rng(seed)
    for test in grouped_folds(groups, k, seed):
        train = np.setdiff1d(np.arange(n), test)
        models = FoldModels(X, y, train)
        corr = {}
        for a in X:
            for b in X:
                ok = np.isfinite(X[a][train]) & np.isfinite(X[b][train])
                corr[(a, b)] = abs(float(spearmanr(X[a][train][ok], X[b][train][ok])[0])) if ok.sum() > 2 else 0.0
        for i in test:
            ctx = Context(models, {o: float(X[o][i]) for o in X}, ops, cost, rng, corr)
            acquired = frozenset({BASE})
            spent[i] = cost(BASE, frozenset())
            while (op := policy.next_op(acquired, budget - spent[i], ctx)) is not None:
                spent[i] += cost(op, acquired)
                acquired = acquired | {op}
            p_err[i] = models.p_error(acquired, ctx.x)
            n_ops[i] = len(acquired)
    return {"policy": policy.name, "budget": budget, "p_error": p_err, "cost": spent, "n_ops": n_ops}
