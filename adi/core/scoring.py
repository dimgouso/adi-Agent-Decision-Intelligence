"""One scoring path for decisions, weight perturbations and scenario replay."""

from __future__ import annotations

import numpy as np

from adi.core.explain import evaluate_constraints
from adi.core.fuzzy import build_normalized_matrix
from adi.core.mcda import build_confidence_matrix, score_options
from adi.core.policy import ConstraintPriorityMode, Policy
from adi.core.uncertainty import apply_confidence_adjustment
from adi.schemas.decision_request import DecisionRequest


class PreparedDecision:
    """Cache only quantities that do not depend on weights."""

    def __init__(self, request: DecisionRequest, policy: Policy):
        self.policy = policy
        self.criteria = request.criteria
        if policy.fixed_ideals and (
            not policy.topsis_enabled
            or any(not (c.bounds or c.fuzzy_set or c.fuzzy_set_definitions) for c in self.criteria)
        ):
            raise ValueError(
                "fixed_ideals requires TOPSIS and bounds or fuzzy scales on every criterion"
            )
        self.reports = {}
        self.options = []
        self.excluded = []
        self.warnings = []
        penalties = []
        mode = policy.constraint_priority_mode
        for opt in request.options:
            excluded, reports = evaluate_constraints(opt, request.constraints, mode)
            self.reports[opt.name] = reports
            if excluded:
                self.excluded.append(opt)
                continue
            self.options.append(opt)
            violations = [r for r in reports if not r.satisfied]
            count = sum(not r.hard or mode == ConstraintPriorityMode.PENALIZE for r in violations)
            factor = (1 - policy.soft_constraint_penalty) ** count
            penalties.append(factor)
            if violations:
                self.warnings.append(
                    f"Option '{opt.name}' violates {len(violations)} constraint(s). "
                    f"Score multiplier {factor:.3f} under mode {mode.value}."
                )
        self.penalties = np.array(penalties)
        self.matrix, self.names, self.keys, self.normalized = build_normalized_matrix(
            self.criteria, self.options
        )
        self.confidence = build_confidence_matrix(self.options, self.criteria)
        # Each deficit is linear in its weight. Cache the coefficients across draws.
        self.deficits = np.where(
            np.isnan(self.matrix),
            policy.missingness_penalty_factor,
            policy.uncertainty_penalty_factor * (1 - self.confidence),
        )

    def evaluate(self, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.options:
            return np.array([]), np.array([]), np.array([])
        raw, adjusted = score_options(self.matrix, weights, self.policy, self.confidence)
        confidence = np.clip(1 - self.deficits @ weights, 0, 1)
        factor = 0.0 if self.policy.use_cell_confidence else self.policy.uncertainty_penalty_factor
        final = apply_confidence_adjustment(adjusted, confidence, factor) * self.penalties
        return raw, confidence, final

    def scores(self, weights: np.ndarray) -> np.ndarray:
        return self.evaluate(weights)[2]
