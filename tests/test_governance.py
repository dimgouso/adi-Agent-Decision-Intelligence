"""Governance release gates, verification, sensitivity, and reproducibility."""

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from adi import decide
from adi.governance import (
    Case,
    DecisionRecord,
    Observation,
    Question,
    ReadinessNetwork,
    govern,
    review,
)
from adi.schemas.decision_request import Constraint, EvidenceItem

EXAMPLE = Path(__file__).parents[1] / "examples" / "governed.json"


@pytest.fixture
def case():
    item = Case.model_validate_json(EXAMPLE.read_bytes())
    item.request.weight_sampling = None
    item.config.observations.append(
        Observation(
            option="Atlas",
            criterion="quality",
            source="qa",
            revision="1",
            origin="lab",
            value=96,
            quality=0.9,
        )
    )
    return item


def evaluate(case):
    return govern(case.request, case.config)


def test_no_sources_even_when_llm_proclaims_certainty(case):
    case.config.observations.clear()
    for option in case.request.options:
        for cell in option.values:
            cell.confidence = 1
            cell.evidence = [EvidenceItem(source="made-up", quality=1)]
    before = case.model_dump()
    assert decide(case.request).overall_confidence == 1
    out = evaluate(case)
    assert case.model_dump() == before
    assert out.report.metrics.coverage == out.report.metrics.evidence_quality == 0
    assert out.report.metrics.agreement is None
    assert out.report.status == "request_evidence"
    assert out.public_result()["best_option"] is None
    assert "ranking" not in out.public_result()
    with pytest.raises(ValueError):
        review(out, reviewer="X", reason="wrong", action="approve")


def test_complete_supported_winner(case):
    out = evaluate(case)
    assert out.report.best_option == "Atlas"
    assert out.report.status == "recommended"
    assert out.report.metrics.coverage == out.report.metrics.agreement == 1
    assert out.report.metrics.margin == pytest.approx(0.04989)
    assert out.report.metrics.fuzzy_readiness > 0.9
    assert out.ranking == decide(case.request)
    assert out.replay()


def test_original_example_needs_evidence_and_has_conditional_value():
    example = Case.model_validate_json(EXAMPLE.read_bytes())
    out = evaluate(example)
    assert out.report.status == "request_evidence"
    assert out.report.metrics.coverage == pytest.approx(5 / 6)
    probe = out.report.priorities[0]
    assert probe.criterion == "quality" and probe.option == "Atlas"
    assert [r.leaders for r in probe.probes] == [["Beacon"], ["Atlas"]]
    # At 88 Atlas scores .52, at 96 it scores .63. Beacon scores .578724.
    assert probe.evpi == pytest.approx((0.63 - 0.578724) / 2)
    assert out.replay()


def test_missing_numeric_cell_can_be_investigated(case):
    case.request.options[0].values.pop(0)
    out = evaluate(case)
    assert out.report.status == "request_evidence"
    assert out.report.priorities[0].evpi == pytest.approx(0.025638)
    assert out.report.checks[0].status == "missing"


def test_conflicting_sources_and_tolerances(case):
    case.config.policy.min_coverage = 0
    case.config.policy.critical_criteria = []
    alternative = case.config.observations[-1].model_copy(
        update=dict(source="qa-2", origin="other", value=95.8)
    )
    case.config.observations.append(alternative)
    out = evaluate(case)
    assert out.report.status == "request_evidence"
    assert out.report.checks[0].agreement == 0.5
    assert out.report.checks[0].status == "conflict"
    case.config.policy.tolerances = {"quality": 0.25}
    assert evaluate(case).report.status == "recommended"


def test_origin_and_revision_not_double_counted(case):
    case.config.policy.min_origins = 2
    case.config.observations.append(
        case.config.observations[-1].model_copy(update=dict(revision="2", quality=0.5))
    )
    check = evaluate(case).report.checks[0]
    assert check.status == "unsupported"
    assert check.supporting_origins == 1
    assert check.quality == 0.5
    case.config.observations.append(case.config.observations[-1])
    with pytest.raises(ValidationError, match="Duplicate observation"):
        evaluate(case)


def test_tolerance_never_relaxes_hard_threshold(case):
    case.config.policy.tolerances = {"cost": 100}
    case.config.observations[0].value = 121
    out = evaluate(case)
    assert out.report.status == "request_evidence"
    assert out.report.checks[1].status == "conflict"


def test_unsupported_exclusion_blocks_recommendation(case):
    case.config.policy.min_coverage = 0
    case.config.observations = [
        o for o in case.config.observations if not (o.option == "Cedar" and o.criterion == "cost")
    ]
    report = evaluate(case).report
    assert report.best_option is None
    assert "Cedar/cost: unsupported" in report.reasons
    cost = next(q for q in report.priorities if q.criterion == "cost")
    assert cost.evpi is None and cost.can_change_leaders


def test_gate_for_weak_measurement(case):
    case.config.observations[-1].quality = 0.3
    assert evaluate(case).report.checks[0].status == "weak"
    assert evaluate(case).report.status == "request_evidence"


@pytest.mark.parametrize("mode", ["warn", "penalize"])
def test_governed_requests_cannot_weaken_hard_constraints(case, mode):
    case.request.policy_overrides["constraint_priority_mode"] = mode
    with pytest.raises(ValueError, match="elimination"):
        evaluate(case)


def test_unfreezable_profile(case):
    case.request.profile_id = "changing"
    with pytest.raises(ValueError, match="frozen"):
        evaluate(case)


@pytest.mark.parametrize("mode", ["relative", "topsis", "risk", "eligibility"])
def test_no_cardinal_value_for_incomparable_outcomes(case, mode):
    if mode == "relative":
        case.request.criteria[0].bounds = None
    if mode == "topsis":
        case.request.policy_overrides = {"topsis_enabled": True}
    if mode == "risk":
        case.request.policy_name = "risk_averse"
    if mode == "eligibility":
        case.request.constraints.append(
            Constraint(constraint_type="min_value", criterion_name="quality", threshold=90)
        )
    assert evaluate(case).report.priorities[0].evpi is None


def test_voi_orders_competing_questions(case):
    case.config.questions.insert(
        0,
        Question(
            option="Beacon",
            criterion="cost",
            outcomes=[dict(value=88, probability=0.5), dict(value=89, probability=0.5)],
        ),
    )
    first, second = evaluate(case).report.priorities
    assert first.option == "Atlas" and first.evpi > 0
    assert second.evpi == pytest.approx(0)
    with pytest.raises(ValidationError, match="sum to one"):
        Question(
            option="B", criterion="x", outcomes=[dict(value=i, probability=0.3) for i in [1, 2]]
        )


def test_undocumented_probabilities_are_never_inferred(case):
    case.config.questions = []
    case.config.observations.pop()
    p = evaluate(case).report.priorities[0]
    assert p.evpi is None and p.can_change_leaders
    assert all(x.probability is None for x in p.probes)


@pytest.mark.parametrize("action,expected", [("approve", "Atlas"), ("reject", None)])
def test_review_chain_and_new_record(case, tmp_path, action, expected):
    case.config.policy.require_review = True
    pending = evaluate(case)
    assert pending.report.status == "review_required" and pending.report.best_option is None
    pending.save(tmp_path / "pending.json")
    with pytest.raises(FileExistsError):
        pending.save(tmp_path / "pending.json")
    old = DecisionRecord.model_validate_json((tmp_path / "pending.json").read_bytes())
    assert old.verify(pending.digest)
    revised = review(old, reviewer="Analyst", reason="Checked inputs", action=action)
    assert revised.public_result()["best_option"] == expected
    assert revised.review.parent_digest == pending.digest and revised.replay()
    assert old.review is None
    assert not revised.verify(pending.digest)
    with pytest.raises(ValueError):
        review(revised, reviewer="Analyst", reason="Again", action="approve")
    revised.review.reason = "changed"
    assert not revised.verify()


@pytest.mark.parametrize("change", ["input", "source", "policy", "rank", "report"])
def test_tampering_breaks_receipt(case, change):
    record = evaluate(case)
    if change == "input":
        record.case.request.options[0].values[0].value = 100
    if change == "source":
        record.case.config.observations[0].revision = "2"
    if change == "policy":
        record.case.config.policy.version = "changed"
    if change == "rank":
        record.ranking.best_option = "Cedar"
    if change == "report":
        record.report.best_option = "Cedar"
    assert not record.verify() and not record.replay()
    with pytest.raises(ValueError):
        record.public_result()


@pytest.mark.parametrize("scope", ["ranking", "winner"])
def test_ties_and_infeasibility_never_released(case, scope):
    case.config.policy.stability_scope = scope
    for c in case.request.criteria:
        c.weight = 0.5
    tie = evaluate(case).report
    assert tie.status == "tie" and tie.best_option is None
    case.request.constraints[0].threshold = 0
    out = evaluate(case).report
    assert out.status == "infeasible" and out.best_option is None
    assert not out.metrics.hard_constraints_passed


@pytest.mark.parametrize("scope", ["ranking", "winner"])
def test_sampled_instability_triggers_review(case, scope):
    case.config.policy.stability_scope = scope
    case.request.weight_sampling = Case.model_validate_json(
        EXAMPLE.read_bytes()
    ).request.weight_sampling
    out = evaluate(case).report
    assert out.metrics.local_stability == 1 and out.metrics.first_place_share < 0.8
    assert out.status == "review_required" and out.best_option is None


def test_advisory_network_is_monotone_and_trainable():
    rng = np.random.default_rng(42)
    x = rng.random((120, 5))
    y = np.mean(x, axis=1)
    net = ReadinessNetwork()
    before = np.mean((net.predict(x) - y) ** 2)
    net.fit(x, y)
    assert np.mean((net.predict(x) - y) ** 2) < before
    for i in range(5):
        higher = x.copy()
        higher[:, i] = 1
        assert np.all(net.predict(higher) >= net.predict(x) - 1e-12)
    with pytest.raises(ValueError):
        net.predict([[-1] * 5])


def test_required_origins_apply_to_specific_criteria_even_when_coverage_relaxed(case):
    case.config.policy.min_coverage = 0.1
    case.config.policy.critical_criteria = []
    case.config.policy.required_origins = {"quality": 2}
    assert evaluate(case).report.status == "request_evidence"
    quality = [r for r in case.config.observations if r.criterion == "quality"]
    for row in quality:
        case.config.observations.append(
            row.model_copy(update={"origin": "second", "source": "second-" + row.source})
        )
    assert evaluate(case).report.status == "recommended"
    case.config.observations[-1].value = 0
    assert evaluate(case).report.status == "request_evidence"


def test_repeated_tiny_benchmark():
    from examples.governance_benchmark import experiment

    rows, independent = experiment(n=4)
    assert len(rows) == 16
    assert all(r[2] == "request_evidence" for r in rows if r[0] in ("missing", "conflict"))
    assert independent["wrong_register", "request_evidence"] == 4


def test_scope_changes_gate_without_changing_scores_or_releasing_private_details():
    from examples.winner_stability import panel_case

    case = panel_case()
    original = evaluate(case)
    assert original.report.status == "review_required"
    assert original.report.metrics.local_stability == 0
    assert original.report.metrics.winner_stability == 1
    assert original.report.metrics.stability_scope == "ranking"
    assert original.ranking.sensitivity.unstable_pairs == [("Beacon", "Cedar")]
    case.config.policy.stability_scope = "winner"
    current = evaluate(case)
    assert current.ranking == original.ranking
    assert current.report.status == "recommended" and current.report.best_option == "Atlas"
    assert current.report.metrics.fuzzy_readiness > original.report.metrics.fuzzy_readiness
    assert current.schema_version == 3 and current.replay()
    assert current.public_result()["metrics"]["stability_scope"] == "winner"
    case.config.policy.require_review = True
    assert evaluate(case).report.status == "review_required"
    case.config.policy.require_review = False
    case.config.policy.min_margin = 1
    assert evaluate(case).report.status == "review_required"


def test_winner_scope_requires_every_local_check_even_if_minimum_is_low(case):
    case.config.policy.stability_scope = "winner"
    case.config.policy.min_stability = 0
    case.config.policy.min_margin = 0
    case.request.criteria[0].weight = 0.51
    case.request.criteria[1].weight = 0.49
    out = evaluate(case)
    assert out.report.reasons == ["Local winner changes or ties"]
    assert out.ranking.sensitivity.winner_changes
    assert out.report.metrics.winner_stability == 0.5
    assert out.report.status == "review_required"
    assert out.public_result()["best_option"] is None
    assert "winner_changes" not in out.public_result()["metrics"]


@pytest.mark.parametrize("field", ["scope", "totals", "sensitivity", "metric"])
def test_winner_audit_fields_are_bound_to_receipt(case, field):
    case.config.policy.stability_scope = "winner"
    record = evaluate(case)
    if field == "scope":
        record.case.config.policy.stability_scope = "ranking"
    if field == "totals":
        record.case.config.policy.expected_totals["quality"] = 100
    if field == "sensitivity":
        record.ranking.sensitivity.winner_checks += 1
    if field == "metric":
        record.report.metrics.winner_stability = 0
    assert not record.verify() and not record.replay()


def test_v1_receipt_from_previous_engine_remains_reviewable(tmp_path):
    fixture = Path(__file__).parent / "fixtures" / "governance-v1.json"
    old = DecisionRecord.model_validate_json(fixture.read_bytes())
    assert old.verify("94bb4cda8ece21ab846bba065c1ff90514815b7b9a2695837f4f21a7f49f57d5")
    assert old.replay()
    revised = review(old, reviewer="Tester", action="approve", reason="Historical decision")
    revised.save(tmp_path / "approved.json")
    saved = (tmp_path / "approved.json").read_bytes()
    assert b"winner_stability" not in saved and b"expected_totals" not in saved
    assert DecisionRecord.model_validate_json(saved).replay()
    old.case.config.policy.stability_scope = "winner"
    assert not old.verify()
    old.case.config.policy.stability_scope = "ranking"
    old.ranking.sensitivity.winner_stability = 1.0
    assert not old.verify()


def test_totals_cover_excluded_options_and_cannot_be_waived_by_low_coverage(case):
    case.config.policy.stability_scope = "winner"
    case.config.policy.min_coverage = 0
    case.config.policy.critical_criteria = []
    case.config.policy.expected_totals = {"quality": 96 + 76 + 99}
    assert evaluate(case).report.status == "recommended"
    excluded = case.request.options[-1]
    excluded.values[0].value = 98
    out = evaluate(case)
    assert out.report.reasons == ["quality: total differs from policy"]
    assert out.report.status == "request_evidence"
    assert out.report.best_option is None and out.replay()
    excluded.values.pop(0)
    assert evaluate(case).report.reasons == ["quality: incomplete total"]


def test_totals_catch_shared_error_and_do_not_waive_mismatched_register():
    from examples.winner_stability import panel_case

    case = panel_case()
    case.config.policy.stability_scope = "winner"
    case.request.options[0].values[0].value = 0
    case.config.observations[0].value = 0
    out = evaluate(case)
    assert out.report.metrics.coverage == 1
    assert out.report.status == "request_evidence"
    assert out.report.reasons == ["panel_a: total differs from policy"]
    case.request.options[0].values[0].value = 60
    assert "Atlas/panel_a: conflict" in evaluate(case).report.reasons


def test_decimal_total_and_policy_validation(case):
    from adi.governance.evidence import check_totals

    for opt, v in zip(case.request.options, [0.1, 0.2, 0.0], strict=True):
        opt.values[0].value = v
    assert not check_totals(case.request, {"quality": 0.3})
    assert check_totals(case.request, {"quality": 0.30000001})
    case.config.policy.expected_totals = {"unknown": 1}
    with pytest.raises(ValidationError, match="Unknown governance criterion"):
        evaluate(case)


def test_independent_register_can_catch_a_total_preserving_swap():
    from examples.winner_stability import panel_case

    case = panel_case()
    case.config.policy.stability_scope = "winner"
    # Simulate another register recorded before the two identities were mixed up.
    second = [
        o.model_copy(update={"origin": "auditor", "source": "auditor"})
        for o in case.config.observations
    ]
    first, other = case.request.options[:2]
    first.values, other.values = other.values, first.values
    for obs in case.config.observations:
        option = next(o for o in case.request.options if o.name == obs.option)
        obs.value = option.get_value(obs.criterion)
    assert evaluate(case).report.best_option == "Beacon"
    case.config.policy.min_origins = 2
    assert evaluate(case).report.status == "request_evidence"
    case.config.observations.extend(second)
    report = evaluate(case).report
    assert report.status == "request_evidence" and report.best_option is None
    assert "Atlas/panel_a: conflict" in report.reasons
