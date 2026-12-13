"""Bayesian updates on finite preference hypotheses and observable scenarios."""

from typing import Literal

from adi.robust.models import Plan, Query


def _condition(
    plan: Plan, axis: Literal["profiles", "worlds"], likelihood: dict[str, float]
) -> Plan:
    data = plan.model_dump()
    prior = data[axis]
    if prior.keys() != likelihood.keys() or not all(0 <= v <= 1 for v in likelihood.values()):
        raise ValueError("Supply one likelihood in [0,1] per hypothesis")
    weights = {k: v["probability"] * likelihood[k] for k, v in prior.items()}
    total = sum(weights.values())
    if not total:
        raise ValueError("Observation contradicts every hypothesis")
    data[axis] = {k: {**prior[k], "probability": w / total} for k, w in weights.items() if w > 0}
    return Plan.model_validate(data)


def answer(plan: Plan, query: Query, *, at_least: bool, error_rate: float = 0) -> Plan:
    """Condition on whether the criterion weight is at least the proposed threshold."""
    if (
        query.criterion not in plan.curves
        or not 0 <= error_rate < 0.5
        or type(at_least) is not bool
    ):
        raise ValueError("Invalid answer, query or error probability")
    return _condition(
        plan,
        "profiles",
        {
            name: 1 - error_rate
            if (p.weights[query.criterion] >= query.threshold) == at_least
            else error_rate
            for name, p in plan.profiles.items()
        },
    )


def observe(plan: Plan, likelihood: dict[str, float]) -> Plan:
    """Incorporate an outcome via its host-supplied likelihood under each world."""
    return _condition(plan, "worlds", likelihood)
