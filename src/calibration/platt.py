"""Platt scaling (logistic recalibration of a scalar score).

p(y=1 | x) = sigmoid(a * x + b), fitted by Newton-Raphson on the cross-entropy
with Platt's (1999) smoothed targets t+ = (N+ + 1)/(N+ + 2), t- = 1/(N- + 2),
which keeps the fit finite on separable or single-class data. A tiny ridge on
the slope (1e-6) only guards numerical stability.

Reference: Platt JC. Probabilistic outputs for support vector machines and
comparisons to regularized likelihood methods. In: Smola AJ, Bartlett P,
Schoelkopf B, Schuurmans D (eds). Advances in Large Margin Classifiers. MIT
Press; 1999.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _sigmoid(v: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * v))   # numerically stable


@dataclass
class PlattScaler:
    a: float = 1.0
    b: float = 0.0
    n_fit: int = 0
    converged: bool = False

    def fit(self, x: np.ndarray, y: np.ndarray, max_iter: int = 100, tol: float = 1e-10,
            ridge: float = 1e-6) -> "PlattScaler":
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if x.shape != y.shape or x.ndim != 1:
            raise ValueError("x and y must be 1-D arrays of equal length")
        if x.size == 0:
            raise ValueError("cannot fit Platt scaling on zero samples")
        if not np.all(np.isfinite(x)):
            raise ValueError("non-finite scores")
        n_pos = float(y.sum())
        n_neg = float(y.size - n_pos)
        t = np.where(y > 0.5, (n_pos + 1.0) / (n_pos + 2.0), 1.0 / (n_neg + 2.0))
        a, b = 0.0, float(np.log((n_pos + 1.0) / (n_neg + 1.0)))

        def loss(a_: float, b_: float) -> float:
            f = a_ * x + b_
            # cross-entropy with soft targets: sum log(1+e^f) - t f  (stable form)
            return float(np.sum(np.logaddexp(0.0, f) - t * f) + 0.5 * ridge * a_ * a_)

        cur = loss(a, b)
        self.converged = False
        for _ in range(max_iter):
            p = _sigmoid(a * x + b)
            g_a = float(np.sum((p - t) * x) + ridge * a)
            g_b = float(np.sum(p - t))
            w = p * (1.0 - p)
            h_aa = float(np.sum(w * x * x) + ridge)
            h_ab = float(np.sum(w * x))
            h_bb = float(np.sum(w)) + 1e-12
            det = h_aa * h_bb - h_ab * h_ab
            if det <= 1e-18:
                break
            da = (h_bb * g_a - h_ab * g_b) / det
            db = (h_aa * g_b - h_ab * g_a) / det
            step = 1.0
            while step > 1e-8:
                na, nb = a - step * da, b - step * db
                new = loss(na, nb)
                if new <= cur + 1e-12:
                    break
                step *= 0.5
            a, b = na, nb
            improvement = cur - new
            cur = new
            if abs(da) * step < tol and abs(db) * step < tol or improvement < tol:
                self.converged = True
                break
        self.a, self.b, self.n_fit = float(a), float(b), int(x.size)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return _sigmoid(self.a * np.asarray(x, dtype=float) + self.b)

    def to_dict(self) -> dict[str, float | int | bool]:
        return {"a": self.a, "b": self.b, "n_fit": self.n_fit, "converged": self.converged}
