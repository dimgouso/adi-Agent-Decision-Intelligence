"""One-cell sensitivity probes and a conditional value of perfect information."""

from __future__ import annotations

import numpy as np

from adi.core.policy import Policy, PolicyStrategy
from adi.core.scoring import PreparedDecision
from adi.core.uncertainty import rank_keys
from adi.governance.models import EvidenceCheck, GovernanceConfig, InformationPriority, Probe
from adi.schemas.decision_output import DecisionOutput
from adi.schemas.decision_request import DecisionRequest, OptionValue


def _probe(request, policy, weights, option, key, value):
    changed = request.model_copy(deep=True)
    target = next(o for o in changed.options if o.name == option)
    cell = next((v for v in target.values if v.criterion_name == key), None)
    if cell:
        cell.value = value
        cell.confidence = 1.0
    else:
        target.values.append(OptionValue(criterion_name=key, value=value, confidence=1.0))
    prepared = PreparedDecision(changed, policy)
    scores = prepared.scores(weights)
    keys = rank_keys(scores)
    leaders = [name for name, score in zip(prepared.names, keys) if score == keys.max()]
    return leaders, dict(zip(prepared.names, scores))


def priorities(
    request: DecisionRequest,
    config: GovernanceConfig,
    checks: list[EvidenceCheck],
    result: DecisionOutput,
    policy: Policy,
) -> list[InformationPriority]:
    """Resolve the probed input with certainty, holding all other inputs fixed."""
    questions = {(q.option, q.criterion): q for q in config.questions}
    criteria = {c.name: c for c in request.criteria}
    weights = np.array([result.effective_weights[c] for c in criteria])
    anchors = all(c.bounds or c.fuzzy_set or c.fuzzy_set_definitions for c in request.criteria)
    comparable = (
        anchors and policy.strategy == PolicyStrategy.BALANCED and not policy.topsis_enabled
    )
    active = {r.option_name for r in result.top_n}
    findings = []
    for check in checks:
        name, key = check.option, check.criterion
        question = questions.get((name, key))
        if check.status == "supported" and not question:
            continue
        if question:
            trials = [(x.value, x.probability) for x in question.outcomes]
            explanation = "Discrete scenarios. EVPI requires fixed-scale balanced weighted sums and unchanged eligibility."
        else:
            values = {
                r.value for r in config.observations if r.option == name and r.criterion == key
            }
            if criteria[key].bounds:
                values.update(criteria[key].bounds)
            trials = [(x, None) for x in sorted(values)]
            explanation = (
                "Observed alternatives and scale endpoints only. No probabilities assumed."
                if trials
                else "Supply plausible values or a measurement range."
            )
        probes = []
        rows = []
        for value, probability in trials:
            leaders, scores = _probe(request, policy, weights, name, key, value)
            probes.append(Probe(value=value, leaders=leaders, probability=probability))
            rows.append(scores)
        evpi = None
        if question and comparable and active and all(set(row) == active for row in rows):
            matrix = np.array([[row[n] for n in sorted(active)] for row in rows])
            p = np.array([x.probability for x in question.outcomes])
            # E[max utility] - max E[utility]. Perfect observation of just this input.
            evpi = max(0.0, float(p @ matrix.max(axis=1) - (p @ matrix).max()))
            explanation = "Expected gain in weighted score units for this measurement alone."
        findings.append(
            InformationPriority(
                option=name,
                criterion=key,
                critical=check.critical,
                probes=probes,
                can_change_leaders=any(set(x.leaders) != set(result.leaders) for x in probes),
                evpi=evpi,
                explanation=explanation,
            )
        )
    return sorted(
        findings,
        key=lambda x: (
            not x.critical,
            not x.can_change_leaders,
            -(x.evpi or 0),
            -result.effective_weights[x.criterion],
            x.option,
            x.criterion,
        ),
    )
