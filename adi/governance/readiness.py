"""Experimental, advisory zero-order Sugeno network with five normalized inputs."""

from __future__ import annotations

from itertools import product

import numpy as np

# Index 0 = weak, 1 = adequate. Consequents follow this lexicographic order.
RULES = np.array(list(product((0, 1), repeat=5)), dtype=bool)
FEATURES = ("coverage", "quality", "agreement", "stability", "margin_adequacy")


def _activations(x: np.ndarray) -> np.ndarray:
    if (
        x.ndim != 2
        or x.shape[1] != len(FEATURES)
        or not np.isfinite(x).all()
        or ((x < 0) | (x > 1)).any()
    ):
        raise ValueError("Expected five finite readiness inputs in [0,1] per example")
    # Complementary linear shoulders, product AND. All 32 strengths sum to one.
    return np.prod(np.where(RULES, x[:, None, :], 1 - x[:, None, :]), axis=2)


class ReadinessNetwork:
    """Learn a monotone rule table offline. The release policy never uses this prediction."""

    def __init__(self):
        # At the corners, all strong -> 1, one weak -> 0.5, two or more weak -> 0.
        self.consequents = np.maximum(0, (RULES.sum(axis=1) - 3) / 2)

    def predict(self, features) -> np.ndarray:
        a = _activations(np.asarray(features, dtype=float))
        return np.clip(np.einsum("ij,j->i", a, self.consequents), 0, 1)

    def fit(self, features, targets, *, epochs: int = 200) -> ReadinessNetwork:
        """Fit singleton consequents by full-batch projected gradient descent."""
        a = _activations(np.asarray(features, dtype=float))
        y = np.asarray(targets, dtype=float)
        if (
            not len(a)
            or y.shape != (len(a),)
            or not np.isfinite(y).all()
            or ((y < 0) | (y > 1)).any()
            or epochs < 1
        ):
            raise ValueError("Provide one target in [0,1] per training example and positive epochs")
        for _ in range(epochs):
            residual = np.einsum("ij,j->i", a, self.consequents) - y
            gradient = np.einsum("ij,i->j", a, residual) / len(a)
            table = np.clip(self.consequents - gradient, 0, 1).reshape((2,) * len(FEATURES))
            # Enforce monotonicity on all adjacent Boolean corners.
            for axis in range(len(FEATURES)):
                table = np.maximum.accumulate(table, axis=axis)
            self.consequents = table.ravel()
        return self
