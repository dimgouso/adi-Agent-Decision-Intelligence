"""Evidence gates and advisory diagnostics, separate from ordinary ADI rankings."""

from __future__ import annotations

from statistics import mean

from adi.core.decision_engine import decide
from adi.core.policy import Policy, PolicyRegistry
from adi.governance.evidence import assess, check_totals
from adi.governance.information import priorities
from adi.governance.models import Case, GovernanceReport, Metrics
from adi.governance.readiness import ReadinessNetwork
from adi.schemas.decision_output import DecisionOutput


def evaluate(
    case: Case, frozen_policy: dict | None = None
) -> tuple[DecisionOutput, GovernanceReport]:
    req, cells = assess(case)
    rules = case.config.policy
    if req.profile_id:
        raise ValueError("Provide frozen preferences instead of a mutable profile_id")
    if req.policy_overrides.get("constraint_priority_mode", "eliminate") != "eliminate":
        raise ValueError("Governed decisions require hard constraint elimination")
    if frozen_policy is not None:
        req.policy_overrides = frozen_policy
    result = decide(req, registry=PolicyRegistry())
    policy = Policy.model_validate(result.policy_parameters)
    if policy.constraint_priority_mode != "eliminate":
        raise ValueError("Only strict elimination is supported")
    eligible = {r.option_name for r in result.top_n}
    # Include evidence behind eliminations, even when the remaining candidate is unique.
    checks = [c for c in cells if c.option in eligible or c.critical]
    quality = mean(c.quality for c in checks) if checks else 0.0
    agreements = [c.agreement for c in checks if c.agreement is not None]
    agreement = mean(agreements) if agreements else None
    coverage = sum(c.status == "supported" for c in checks) / len(checks) if checks else 0.0
    top = result.top_n
    margin = top[0].score - top[1].score if len(top) > 1 else None
    if result.status == "tie":
        margin = 0.0
    sampled = result.weight_robustness
    share = (
        sampled.first_place_share[result.best_option] if sampled and result.best_option else None
    )
    stability = result.sensitivity.overall_stability
    winner_stability = result.sensitivity.winner_stability
    local = winner_stability if rules.stability_scope == "winner" else stability
    adequate = (
        min(1.0, margin / rules.min_margin) if rules.min_margin and margin is not None else 1.0
    )
    admissible = bool(top) and all(r.satisfied for r in top[0].constraint_reports if r.hard)
    readiness = None
    if admissible and agreement is not None and result.best_option:
        readiness = float(
            ReadinessNetwork().predict(
                [
                    [
                        coverage,
                        quality,
                        agreement,
                        share if share is not None else local,
                        adequate,
                    ]
                ]
            )[0]
        )
    metrics = Metrics(
        coverage=coverage,
        evidence_quality=quality,
        agreement=agreement,
        local_stability=stability,
        winner_stability=winner_stability,
        stability_scope=rules.stability_scope,
        first_place_share=share,
        margin=margin,
        hard_constraints_passed=admissible,
        fuzzy_readiness=readiness,
    )
    gaps, reviews = check_totals(req, rules.expected_totals), []
    for check in checks:
        if check.independence and check.status == "unsupported":
            gaps.append(
                f"{check.option}/{check.criterion}: independent groups "
                f"{check.supporting_origins}/{check.required_origins}"
            )
        elif (
            check.status == "conflict"
            or (check.independence and check.status == "missing")
            or (check.critical and check.status != "supported")
        ):
            gaps.append(f"{check.option}/{check.criterion}: {check.status}")
    if (checks and coverage < rules.min_coverage) or (not coverage and top):
        gaps.append("Insufficient supported measurements")
    if rules.require_review:
        reviews.append("Policy requires a named reviewer")
    if margin is not None and margin < rules.min_margin:
        reviews.append("Small lead over the runner-up")
    if rules.stability_scope == "winner":
        # A single tie or loss matters even when many criteria dilute its frequency.
        if winner_stability != 1.0:
            reviews.append("Local winner changes or ties")
    elif stability < rules.min_stability:
        reviews.append("Local ranking sensitivity")
    if share is not None and share < rules.min_stability:
        reviews.append("Low first-place share under weight sampling")
    if gaps:
        status, reasons = "request_evidence", gaps
    elif result.status == "infeasible":
        status, reasons = "infeasible", ["No eligible option"]
    elif result.status == "tie":
        status, reasons = "tie", ["Resolve tied preferences"]
    elif reviews:
        status, reasons = "review_required", reviews
    else:
        status, reasons = "recommended", []
    return result, GovernanceReport(
        status=status,
        best_option=result.best_option if status == "recommended" else None,
        policy_version=rules.version,
        reasons=reasons,
        metrics=metrics,
        checks=checks,
        priorities=priorities(req, case.config, checks, result, policy),
    )
