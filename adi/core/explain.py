"""ADI Explain module — contributions, constraint reports, and counterfactuals.

Every decision output must be fully explainable. This module generates:
1. Per-criterion contribution breakdown for each option
2. Constraint satisfaction reports
3. Counterfactual analysis: "what would change if criterion X differed?"
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from adi.core.policy import ConstraintPriorityMode
from adi.schemas.decision_output import (
    ConstraintReport,
    CounterfactualItem,
    CriterionContribution,
)
from adi.schemas.decision_request import (
    Constraint,
    ConstraintType,
    Criterion,
    Option,
)


def compute_criterion_contributions(
    option: Option,
    criteria: list[Criterion],
    normalized_weights: np.ndarray,
    normalized_values: dict[str, float | None],
    final_score: float,
    use_cell_confidence: bool = False,
    topsis_enabled: bool = False,
) -> list[CriterionContribution]:
    """
    Describe the weighted inputs to aggregation. TOPSIS distances are non-additive.
    """
    from adi.core.uncertainty import compute_evidence_quality

    contributions = []
    missing_fill = 0.5 if topsis_enabled else 0.0
    for criterion, weight in zip(criteria, normalized_weights):
        raw_val = option.get_value(criterion.name)
        norm_val = normalized_values.get(criterion.name)
        missing = raw_val is None
        eq = compute_evidence_quality(option, criterion)
        weighted_score = weight * (norm_val if norm_val is not None else missing_fill)
        if use_cell_confidence:
            weighted_score *= eq
        contributions.append(
            CriterionContribution(
                criterion_name=criterion.name,
                raw_value=raw_val,
                normalized_value=norm_val,
                weighted_score=weighted_score,
                contribution_pct=0.0,
                evidence_quality=eq,
                missing=missing,
            )
        )

    total = sum(c.weighted_score for c in contributions)
    if total > 0:
        for c in contributions:
            c.contribution_pct = 100 * c.weighted_score / total
    return contributions


def evaluate_constraints(
    option: Option,
    constraints: list[Constraint],
    priority_mode: ConstraintPriorityMode = ConstraintPriorityMode.ELIMINATE,
) -> tuple[bool, list[ConstraintReport]]:
    """
    Evaluate all constraints for one option.

    priority_mode controls how hard constraint violations are handled at the policy level:
    - ELIMINATE: violators are removed from ranking entirely (default)
    - PENALIZE: violations are recorded but option is not eliminated (score penalized by caller)
    - WARN: violations are noted only; no score effect

    Returns:
        is_eliminated: True only when mode=ELIMINATE and a hard constraint is violated
        reports: list of ConstraintReport (one per applicable constraint)
    """
    reports = []
    is_eliminated = False

    for constraint in constraints:
        applicable, satisfied, detail = _check_single_constraint(option, constraint)
        if not applicable:
            continue

        if not satisfied and constraint.hard and priority_mode == ConstraintPriorityMode.ELIMINATE:
            is_eliminated = True

        reports.append(
            ConstraintReport(
                constraint_type=constraint.constraint_type.value,
                satisfied=satisfied,
                hard=constraint.hard,
                detail=detail,
            )
        )

    return is_eliminated, reports


def _check_single_constraint(
    option: Option,
    constraint: Constraint,
) -> tuple[bool, bool, str]:
    """
    Returns (applicable, satisfied, detail).
    applicable=False means this constraint doesn't target this option.
    """
    ct = constraint.constraint_type

    if ct == ConstraintType.MUST_INCLUDE:
        if constraint.option_name != option.name:
            return False, True, ""
        return True, True, f"Option '{option.name}' explicitly included"

    if ct == ConstraintType.MUST_EXCLUDE:
        if constraint.option_name != option.name:
            return False, True, ""
        return True, False, f"Option '{option.name}' must be excluded"

    if ct in (ConstraintType.MIN_VALUE, ConstraintType.MAX_VALUE):
        if constraint.option_name and constraint.option_name != option.name:
            return False, True, ""
        if not constraint.criterion_name or constraint.threshold is None:
            return False, True, ""

        raw = option.get_value(constraint.criterion_name)
        if raw is None:
            return (
                True,
                False,
                (f"Missing value for '{constraint.criterion_name}' — cannot satisfy constraint"),
            )

        if ct == ConstraintType.MIN_VALUE:
            satisfied = raw >= constraint.threshold
            detail = (
                f"{constraint.criterion_name}={raw:.3f} "
                f">= {constraint.threshold:.3f}: {'OK' if satisfied else 'FAIL'}"
            )
        else:
            satisfied = raw <= constraint.threshold
            detail = (
                f"{constraint.criterion_name}={raw:.3f} "
                f"<= {constraint.threshold:.3f}: {'OK' if satisfied else 'FAIL'}"
            )
        return True, satisfied, detail

    return False, True, ""


def compute_counterfactuals(
    option: Option,
    current_rank: int,
    replay_rank: Callable[[Option], int | None],
    perturbation_pct: float = 20.0,
) -> list[CounterfactualItem]:
    """Report feasible changes after replaying the complete scoring policy."""
    items = []
    for i, value in enumerate(option.values):
        if value.value is None or value.value == 0:
            continue
        for direction, sign in (("increase", 1), ("decrease", -1)):
            raw = value.value + sign * abs(value.value) * (perturbation_pct / 100)
            if not np.isfinite(raw):
                continue
            values = option.values.copy()
            values[i] = value.model_copy(update={"value": raw})
            new_rank = replay_rank(option.model_copy(update={"values": values}))
            if new_rank is not None and new_rank != current_rank:
                items.append(
                    CounterfactualItem(
                        criterion_name=value.criterion_name,
                        direction=direction,
                        delta_pct=perturbation_pct,
                        new_rank=new_rank,
                        rank_change=current_rank - new_rank,
                    )
                )
    return items
