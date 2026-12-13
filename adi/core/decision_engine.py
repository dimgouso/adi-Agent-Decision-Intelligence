"""ADI decision pipeline. Learned profiles are loaded once before analysis."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from adi.schemas.decision_output import FeedbackInput, ProfileUpdate, ScenarioComparison

import numpy as np

from adi.core.explain import (
    compute_counterfactuals,
    compute_criterion_contributions,
)
from adi.core.mcda import build_confidence_matrix
from adi.core.policy import PolicyRegistry, resolve_policy
from adi.core.scoring import PreparedDecision
from adi.core.uncertainty import (
    local_sensitivity,
    rank_keys,
    sample_weights,
)
from adi.schemas.decision_output import (
    DataQualityReport,
    DecisionOutput,
    OptionResult,
)
from adi.schemas.decision_request import DecisionRequest, Option, WeightProfile


def _effective_weights(request: DecisionRequest, criteria: list) -> np.ndarray:
    """Weights from criteria, optionally overridden by request.preferences or profile."""
    base = np.array([c.weight for c in criteria], dtype=float)
    prefs = getattr(request, "preferences", None)
    if prefs and getattr(prefs, "weights", None) and prefs.weights:
        for i, c in enumerate(criteria):
            if c.name in prefs.weights:
                base[i] = prefs.weights[c.name]
    total = base.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Effective weights must have a finite positive sum")
    return base / total


def decide(
    request: DecisionRequest,
    registry: PolicyRegistry | None = None,
) -> DecisionOutput:
    """
    Main decision pipeline.

    Args:
        request: fully validated DecisionRequest
        registry: optional custom PolicyRegistry; defaults to global registry

    Returns:
        DecisionOutput with full ranking, explanations, and audit trail
    """
    warnings: list[str] = []

    # 0. Load learned profile if profile_id set
    if getattr(request, "profile_id", None):
        from adi.core.learning import LearningEngine

        _engine = LearningEngine()
        loaded = _engine.load_profile(request.profile_id)
        if loaded and getattr(loaded, "weights", None):
            prefs = getattr(request, "preferences", None)
            if prefs and getattr(prefs, "weights", None):
                merged = dict(loaded.weights)
                merged.update(prefs.weights)
                request = request.model_copy(update={"preferences": WeightProfile(weights=merged)})
            else:
                request = request.model_copy(update={"preferences": loaded})

    # 1. Resolve policy
    policy = resolve_policy(
        name=request.policy_name,
        overrides=request.policy_overrides or None,
        registry=registry,
    )

    criteria = request.criteria
    options = request.options

    prepared = PreparedDecision(request, policy)
    warnings.extend(prepared.warnings)
    weights = _effective_weights(request, criteria)
    raw, confidences, scores = prepared.evaluate(weights)
    keys = rank_keys(scores)
    order = np.argsort(-keys, kind="stable")
    leaders = [prepared.names[i] for i in order if keys[i] == keys[order[0]]] if len(order) else []
    best_option = leaders[0] if len(leaders) == 1 else None
    if not leaders:
        warnings.append("All options were eliminated by constraints.")
    elif len(leaders) > 1:
        warnings.append("Top scores tie. Resolve preferences before selecting an option.")

    def replay_rank(candidate: Option) -> int | None:
        population = [candidate if o.name == candidate.name else o for o in options]
        replay = PreparedDecision(request.model_copy(update={"options": population}), policy)
        if candidate.name not in replay.names:
            return None
        values = rank_keys(replay.scores(weights))
        target = values[replay.names.index(candidate.name)]
        return 1 + int(np.count_nonzero(values > target))

    option_results = []
    for i in order:
        option = prepared.options[i]
        rank = 1 + int(np.count_nonzero(keys > keys[i]))
        contributions = compute_criterion_contributions(
            option,
            criteria,
            weights,
            prepared.normalized[option.name],
            float(scores[i]),
            use_cell_confidence=policy.use_cell_confidence,
            topsis_enabled=policy.topsis_enabled,
        )
        option_results.append(
            OptionResult(
                option_name=option.name,
                rank=rank,
                score=float(scores[i]),
                raw_score=float(raw[i]),
                confidence=float(confidences[i]),
                criterion_contributions=contributions,
                constraint_reports=prepared.reports[option.name],
                counterfactuals=compute_counterfactuals(option, rank, replay_rank)
                if len(order) > 1
                else [],
            )
        )
    for option in prepared.excluded:
        reports = prepared.reports[option.name]
        option_results.append(
            OptionResult(
                option_name=option.name,
                rank=len(option_results) + 1,
                score=0,
                raw_score=0,
                confidence=0,
                eliminated=True,
                elimination_reason=_first_elimination_reason(reports),
                constraint_reports=reports,
            )
        )

    if len(order) < 2:
        warnings.append("Fewer than 2 eligible options. Local sensitivity skipped.")
    sensitivity = local_sensitivity(
        weights, prepared.keys, prepared.names, policy.sensitivity_perturbation_pct, prepared.scores
    )
    sampled = None
    if request.weight_sampling and len(order):
        sampled = sample_weights(
            request.weight_sampling, weights, prepared.keys, prepared.names, prepared.scores
        )
    overall_confidence = float(np.mean(confidences)) if len(order) else 0.0
    confidence_matrix = (
        build_confidence_matrix(options, criteria) if prepared.excluded else prepared.confidence
    )
    # Data quality report from confidence matrix
    n_crit = len(criteria)
    n_opt = len(options)
    total_cells = n_opt * n_crit
    mean_conf = float(np.mean(confidence_matrix)) if total_cells > 0 else 0.0
    low_conf_list: list[dict[str, str | float]] = []
    missing_list: list[dict[str, str]] = []
    for i, opt in enumerate(options):
        for j, c in enumerate(criteria):
            conf = float(confidence_matrix[i, j])
            if opt.get_value(c.name) is None:
                missing_list.append({"option": opt.name, "criterion": c.name})
            elif conf < 0.5:
                low_conf_list.append({"option": opt.name, "criterion": c.name, "confidence": conf})
    deficit = sum(1.0 - confidence_matrix[i, j] for i in range(n_opt) for j in range(n_crit))
    confidence_impact = min(deficit / total_cells, 1.0) if total_cells > 0 else 0.0
    data_quality = DataQualityReport(
        mean_confidence=round(mean_conf, 4),
        low_confidence_features=low_conf_list,
        missing_features=missing_list,
        confidence_impact=round(confidence_impact, 4),
    )

    return DecisionOutput(
        best_option=best_option,
        status="infeasible" if not leaders else "tie" if len(leaders) > 1 else "ranked",
        leaders=leaders,
        effective_weights=dict(zip(prepared.keys, weights.tolist())),
        weight_robustness=sampled,
        ranking=option_results,
        overall_confidence=overall_confidence,
        policy_applied=policy.name,
        policy_parameters=policy.to_audit_dict(),
        sensitivity=sensitivity,
        warnings=warnings,
        context=request.context,
        data_quality=data_quality,
    )


def _first_elimination_reason(constraint_reports: list) -> str:
    for r in constraint_reports:
        if not r.satisfied and r.hard:
            return r.detail
    return ""


def what_if(
    request: DecisionRequest,
    changes: dict[str, Any],
    registry: PolicyRegistry | None = None,
) -> DecisionOutput:
    """Run a what-if analysis with modified inputs (dot-notation paths)."""
    from adi.core.scenarios import what_if as _what_if

    return _what_if(request, changes, lambda r: decide(r, registry))


def compare(
    request: DecisionRequest,
    scenarios: list[dict[str, Any]],
    registry: PolicyRegistry | None = None,
) -> "ScenarioComparison":
    """Compare multiple what-if scenarios; returns ScenarioComparison."""
    from adi.core.scenarios import compare_scenarios

    return compare_scenarios(request, scenarios, lambda r: decide(r, registry))


def feedback(
    feedback_input: "FeedbackInput",
    decision: DecisionOutput,
    request: DecisionRequest,
    registry: PolicyRegistry | None = None,
) -> "ProfileUpdate":
    """Process feedback and update the learning profile. Returns ProfileUpdate."""
    from adi.core.learning import LearningEngine
    from adi.schemas.decision_output import ProfileUpdate  # needed at runtime for construction

    if decision.best_option is None:
        raise ValueError("Feedback requires a unique eligible winner")
    if feedback_input.action == "override" and feedback_input.chosen_option not in {
        r.option_name for r in decision.top_n
    }:
        raise ValueError("Override requires an eligible option")
    engine = LearningEngine()
    update = engine.process_feedback(feedback_input, decision, request)
    profile_id = request.profile_id or "default"
    engine.update_profile(profile_id, update, initial_weights=decision.effective_weights)
    raw = engine._load_raw_profile(profile_id)
    return ProfileUpdate(
        profile_id=profile_id,
        weight_adjustments=update.weight_adjustments,
        fuzzy_adjustments=update.fuzzy_adjustments,
        feedback_count=raw.feedback_count if raw else 0,
    )
