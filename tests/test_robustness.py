"""Regression cases plus independent checks of the local and sampled analyses."""

import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from adi import (
    DecisionRequest,
    WeightProfile,
    WeightSampling,
    call_adi_tool,
    compare,
    decide,
    what_if,
)
from adi.core.fuzzy import trapezoidal_membership, triangular_membership
from adi.schemas.decision_request import Criterion, Option, OptionValue


def tradeoff(weight=0.51, **kwargs):
    return DecisionRequest(
        criteria=[dict(name="x", weight=weight), dict(name="y", weight=1 - weight)],
        options=[point("A", 2, 1), point("B", 1, 2)],
        **kwargs,
    )


def point(name, x, y):
    return Option(
        name=name,
        values=[OptionValue(criterion_name="x", value=x), OptionValue(criterion_name="y", value=y)],
    )


@pytest.mark.parametrize("topsis", [False, True])
def test_exclusion_precedes_normalization(topsis):
    req = tradeoff(0.6, policy_overrides={"topsis_enabled": topsis})
    original = decide(req)
    payload = req.model_dump()
    payload["options"].append(point("Z", 100, 0))
    payload["constraints"] = [dict(constraint_type="must_exclude", option_name="Z")]
    result = decide(DecisionRequest.model_validate(payload))
    assert result.best_option == original.best_option == "A"
    assert result.top_n == original.top_n
    assert result.sensitivity == original.sensitivity
    assert result.ranking[-1].eliminated


def test_infeasible_never_recommends_or_learns():
    from adi import FeedbackInput, feedback

    req = tradeoff(
        constraints=[dict(constraint_type="min_value", criterion_name="x", threshold=10)],
        weight_sampling={},
    )
    out = decide(req)
    assert out.best_option is None and out.status == "infeasible"
    assert out.leaders == out.top_n == []
    assert out.weight_robustness is None
    assert out.overall_confidence == out.sensitivity.overall_stability == 0
    assert compare(req, [{"options.A.value.x": 12}]).robust_options == []
    with pytest.raises(ValueError, match="unique"):
        feedback(FeedbackInput(action="accept"), out, req)


def test_one_survivor():
    req = tradeoff(
        constraints=[dict(constraint_type="min_value", criterion_name="x", threshold=2)],
        weight_sampling={"samples": 5},
    )
    out = decide(req)
    assert out.best_option == "A"
    assert out.weight_robustness.first_place_share == {"A": 1}
    assert compare(req, [{"criteria.x": 0.1}]).robust_options == ["A"]


def test_two_of_four_shifts_preserve_order():
    s = decide(tradeoff()).sensitivity
    assert s.overall_stability == 0.5
    assert s.unstable_pairs == [("A", "B")]
    assert s.weight_sensitivity == {"x": 0.5, "y": 0.5}


@pytest.mark.parametrize("policy", ["balanced", "risk_averse", "exploratory"])
@pytest.mark.parametrize("topsis", [False, True])
@pytest.mark.parametrize("cell", [False, True])
def test_sensitivity_matches_four_independent_decisions(policy, topsis, cell):
    req = tradeoff(
        0.55,
        policy_name=policy,
        policy_overrides={
            "topsis_enabled": topsis,
            "use_cell_confidence": cell,
            "sensitivity_perturbation_pct": 25,
        },
        constraints=[
            dict(constraint_type="max_value", criterion_name="x", threshold=1.5, hard=False)
        ],
    )
    req.options.append(point("C", 1.3, 1.8))
    req.options[0].values[0].confidence = 0.3
    req.options[1].values[0].value = None

    def order(out):
        return {r.option_name: r.rank for r in out.top_n}

    base = decide(req)
    flips = {}
    winner_changes = {}
    for c in req.criteria:
        changed = 0
        for direction, multiplier in [("decrease", 0.75), ("increase", 1.25)]:
            other = what_if(req, {f"criteria.{c.name}.weight": c.weight * multiplier})
            changed += order(other) != order(base)
            if base.best_option and other.best_option != base.best_option:
                winner_changes[c.name, direction] = other.leaders
        flips[c.name] = changed / 2
    assert {
        (c.criterion_name, c.direction): c.leaders for c in base.sensitivity.winner_changes
    } == winner_changes
    expected = 1 - len(winner_changes) / 4 if base.best_option else None
    assert base.sensitivity.winner_stability == expected
    assert base.sensitivity.weight_sensitivity == flips
    assert base.sensitivity.overall_stability == 1 - sum(flips.values()) / 2


def test_all_tied_top_share_is_split_and_order_independent():
    req = tradeoff(weight_sampling={"samples": 15}, policy_overrides={"topsis_enabled": True})
    req.options = [point(n, 2, 2) for n in "ABC"]
    with np.errstate(all="raise"):
        out = decide(req)
    assert out.status == "tie" and out.best_option is None
    assert set(out.leaders) == set("ABC")
    assert [r.rank for r in out.ranking] == [1, 1, 1]
    report = out.weight_robustness
    assert report.tied_first_share == 1
    assert not report.example_winning_weights
    assert report.first_place_share == pytest.approx(dict.fromkeys("ABC", 1 / 3))
    assert report.mean_rank == dict.fromkeys("ABC", 2)
    req.options.reverse()
    assert decide(req).weight_robustness == report
    assert compare(req, [{"criteria.x": 0.3}]).robust_options == list("ABC")


def test_exact_uniform_weight_integral_and_replay():
    # Dirichlet(1,1) makes w_x uniform. A wins iff w_x > 1/2.
    req = tradeoff(0.5, weight_sampling=WeightSampling(samples=4000, seed=5, concentration=2))
    report = decide(req).weight_robustness
    assert report == decide(req).weight_robustness
    assert report.first_place_share["A"] == pytest.approx(0.5, abs=0.035)
    assert sum(report.mean_rank.values()) == pytest.approx(3)
    assert sum(report.first_place_share.values()) == pytest.approx(1)
    assert set(report.example_winning_weights) == {"A", "B"}
    for winner, w in report.example_winning_weights.items():
        assert sum(w.values()) == pytest.approx(1)
        assert decide(tradeoff(preferences=WeightProfile(weights=w))).best_option == winner


def test_zero_preference_stays_zero():
    req = tradeoff(weight_sampling={"samples": 20}, preferences={"weights": {"x": 0}})
    out = decide(req)
    assert out.weight_robustness.first_place_share == {"A": 0, "B": 1}
    assert out.weight_robustness.example_winning_weights["B"] == {"x": 0, "y": 1}
    assert what_if(req, {"criteria.x.weight": 1}).best_option == "A"
    assert decide(req) == out


@pytest.mark.parametrize("topsis", [False, True])
def test_fixed_references_preserve_scores_when_outlier_is_added(topsis):
    req = tradeoff(policy_overrides={"topsis_enabled": topsis, "fixed_ideals": topsis})
    for c in req.criteria:
        c.bounds = (0, 3)
    base = decide(req)
    req.options.append(point("Z", 100, -1))
    after = decide(req)
    scores = {r.option_name: r.score for r in after.top_n}
    for r in base.top_n:
        assert r.score == pytest.approx(scores[r.option_name])


def test_reject_fixed_ideals_without_scales():
    with pytest.raises(ValueError, match="fixed_ideals"):
        decide(tradeoff(policy_overrides={"topsis_enabled": True, "fixed_ideals": True}))


@pytest.mark.parametrize(
    "fuzzy",
    [
        dict(fuzzy_set=dict(low=(0, 0, 50), medium=(0, 50, 100), high=(50, 100, 100))),
        dict(
            fuzzy_set_definitions=[
                dict(name="low", params=[0, 0, 50]),
                dict(name="high", params=[50, 100, 100]),
            ]
        ),
    ],
)
def test_fuzzy_scale_and_cost_direction(fuzzy):
    req = DecisionRequest(
        criteria=[Criterion(name="price", weight=1, direction="cost", **fuzzy)],
        options=[
            dict(name=str(v), values=[dict(criterion_name="price", value=v, confidence=1)])
            for v in (0, 100)
        ],
    )
    out = decide(req)
    assert out.best_option == "0"
    assert 0 <= out.ranking[1].raw_score < out.ranking[0].raw_score <= 1
    assert triangular_membership(0, 0, 0, 1) == 1
    assert triangular_membership(1, 0, 1, 1) == 1
    assert trapezoidal_membership(0, 0, 0, 1, 1) == 1


@pytest.mark.parametrize(
    "change",
    [
        {"options": [point("A", 1, 2), point("A", 3, 4)]},
        {"criteria": [dict(name="x", weight=1), dict(name="x", weight=1)]},
        {"criteria": [dict(name="x", weight=1, bounds=[10, 1])]},
        {
            "options": [
                dict(name="C", values=[dict(criterion_name="x", value=1)] * 2),
                point("A", 1, 2),
            ]
        },
        {"constraints": [dict(constraint_type="max_value", criterion_name="x")]},
        {"preferences": {"weights": {"x": -1}}},
        {"weight_sampling": {"samples": 10001}},
        {"weight_sampling": {"concentration": 0}},
    ],
)
def test_invalid_inputs_rejected(change):
    with pytest.raises(ValidationError):
        DecisionRequest.model_validate(tradeoff().model_dump() | change)


def test_agent_demo_and_counterfactual_replay():
    data = json.loads((Path(__file__).parents[1] / "examples" / "supplier.json").read_text())
    data["weight_sampling"]["samples"] = 80
    data["policy_overrides"] = {
        "topsis_enabled": True,
        "fixed_ideals": True,
        "use_cell_confidence": True,
    }
    result = call_adi_tool(data)
    json.dumps(result, allow_nan=False)
    assert result["status"] == "ranked"
    assert "Cedar" not in result["weight_robustness"]["first_place_share"]
    req = DecisionRequest.model_validate(data)
    req.weight_sampling = None
    checks = 0
    for row in decide(req).top_n:
        opt = next(o for o in req.options if o.name == row.option_name)
        for cf in row.counterfactuals:
            value = opt.get_value(cf.criterion_name)
            change = abs(value) * cf.delta_pct / 100 * (1 if cf.direction == "increase" else -1)
            alternate = what_if(
                req, {f"options.{opt.name}.value.{cf.criterion_name}": value + change}
            )
            assert next(r.rank for r in alternate.top_n if r.option_name == opt.name) == cf.new_rank
            checks += 1
    assert checks > 0


def test_exploratory_respects_hard_limits_by_default():
    req = tradeoff(
        0.9,
        policy_name="exploratory",
        constraints=[dict(constraint_type="must_exclude", option_name="A")],
    )
    assert decide(req).best_option == "B"
    req.policy_overrides = {"constraint_priority_mode": "penalize", "soft_constraint_penalty": 0.5}
    assert decide(req).ranking[0].score == pytest.approx(0.9 * 0.995 * 0.5)


def test_unknown_policy_override_is_not_silently_ignored():
    with pytest.raises(ValueError, match="Unknown policy"):
        decide(tradeoff(policy_overrides={"topsis_enable": True}))


def test_cached_confidences_agree_with_scalar_reference():
    from adi.core.policy import Policy
    from adi.core.scoring import PreparedDecision
    from adi.core.uncertainty import compute_all_confidences

    req = tradeoff()
    req.options[0].values[0].value = None
    req.options[1].values[1].confidence = 0.25
    policy = Policy.risk_averse()
    prepared = PreparedDecision(req, policy)
    for w in np.random.default_rng(7).dirichlet([1, 1], size=20):
        expected = compute_all_confidences(req.options, req.criteria, w, policy)
        np.testing.assert_allclose(prepared.evaluate(w)[1], expected)


def test_supplier_demo_matches_exact_beta_tail():
    from math import comb

    req = DecisionRequest.model_validate_json(
        (Path(__file__).parents[1] / "examples" / "supplier.json").read_text()
    )
    out = decide(req)
    # P(Beta(11,9)>0.5) = P(Binomial(19,0.5)<=10)
    exact = sum(comb(19, k) for k in range(11)) / 2**19
    assert out.best_option == "Atlas"
    assert out.sensitivity.overall_stability == 1.0
    assert out.weight_robustness.first_place_share["Atlas"] == pytest.approx(exact, abs=0.03)


def test_local_winner_changes_include_ties_and_direction():
    # A leads 11:10. Raising y by 10% ties, lowering x by 10% gives B the lead.
    req = tradeoff(11 / 21)
    s = decide(req).sensitivity
    assert s.winner_stability == 0.5
    assert s.winner_checks == 4
    assert [(c.criterion_name, c.direction, c.leaders) for c in s.winner_changes] == [
        ("x", "decrease", ["B"]),
        ("y", "increase", ["A", "B"]),
    ]
    req.preferences = WeightProfile(weights={"y": 0})
    s = decide(req).sensitivity
    assert s.winner_stability == 1 and s.winner_checks == 2 and not s.winner_changes


@pytest.mark.parametrize("threshold,expected", [(1, None), (2, 1.0), (3, None)])
def test_unique_winner_required_for_local_stability(threshold, expected):
    out = decide(
        tradeoff(
            0.5,
            constraints=[
                dict(constraint_type="min_value", criterion_name="x", threshold=threshold)
            ],
        )
    )
    assert out.sensitivity.winner_stability == expected
    assert out.sensitivity.winner_checks == 0
    assert not out.sensitivity.winner_changes


def test_legacy_tuple_keeps_per_weight_entries_for_a_single_row():
    from adi.core.uncertainty import robustness_check

    assert robustness_check(np.array([[1.0, 0.0]]), np.array([0.6, 0.4]), ["A"]) == (
        1.0,
        [],
        {"0": 0.0, "1": 0.0},
    )
