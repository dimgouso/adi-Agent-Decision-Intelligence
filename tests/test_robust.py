"""Public behavior and independent numerical oracles for the robust engine."""

import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from adi.core.mcda import score_options
from adi.core.policy import Policy
from adi.robust import Plan, analyze, answer, guarded, observe
from benchmarks.routing import run
from examples.robust_agent import app, case, plan as agent_plan

ROOT = Path(__file__).parents[1]


@pytest.fixture
def plan():
    return Plan.model_validate_json((ROOT / "examples/regret.json").read_bytes())


def test_minimax_and_witness(plan):
    result = analyze(plan)
    assert result.best_option == "Beacon"
    assert result.regret == pytest.approx(dict(Atlas=0.48, Beacon=0.18, Cedar=0.4))
    assert result.witnesses["Beacon"] == ("baseline", "quality", "Cedar")
    assert result.expected_utility["Atlas"] == pytest.approx(0.73)
    assert result.world_evpi == 0


def test_active_split_bayes(plan):
    plan.regret_budget = 0.1
    r = analyze(plan)
    assert r.action == "ASK" and r.best_option is None
    assert (r.query.criterion, r.query.threshold, r.query.worst_after) == ("economy", 0.5, 0)
    assert r.query.expected_gain == pytest.approx(0.4 * 0.95 + 0.35 * 0.98 + 0.25 * 0.85 - 0.8)
    for yes, name in [(True, "Atlas"), (False, "Cedar")]:
        assert analyze(answer(plan, r.query, at_least=yes)).best_option == name
    posterior = answer(plan, r.query, at_least=True, error_rate=0.1)
    assert posterior.profiles["economy"].probability == pytest.approx(0.36 / 0.42)
    assert analyze(posterior).regret == r.regret
    plan.question_cost = 0.2
    assert analyze(plan).action == "ABSTAIN"
    with pytest.raises(ValueError):
        answer(plan, r.query, at_least=1)


def simple(a, b):
    return Plan(
        curves={"cost": [(0, 1), (10, 0)]},
        profiles={"p": dict(probability=1, weights={"cost": 1})},
        worlds={"w": dict(probability=1, values={"a": {"cost": a}, "b": {"cost": b}})},
        regret_budget=0.01,
    )


def test_interval_and_missing():
    p = simple([1, 8], [6, 9])
    r = analyze(p)
    assert r.action == "VERIFY" and r.world_evpi is None and r.expected_utility is None
    assert r.regret == pytest.approx(dict(a=0.2, b=0.8))
    assert analyze(simple(None, 5)).gaps == ["w/a/cost"]
    assert analyze(simple(2, 2)).action == "ABSTAIN"
    p.limits = {"cost": (None, 8)}
    r = analyze(p)
    assert r.infeasible == ["b"] and r.regret == {"a": 0}
    p.limits = {"cost": (None, 7)}
    assert analyze(p).action == "ABSTAIN"


def test_reveal_world_and_update():
    p = simple(0, 10)
    p.worlds["w"].probability = 0.75
    p.worlds["other"] = simple(10, 0).worlds["w"]
    p.worlds["other"].probability = 0.25
    r = analyze(p)
    assert r.action == "VERIFY" and r.world_worst_after == 0
    assert r.world_evpi == pytest.approx(0.25)
    assert analyze(observe(p, {"w": 0, "other": 1})).best_option == "b"
    for likelihood in ({}, {"other": 0, "w": 0}, {"other": 1, "w": -1}):
        with pytest.raises(ValueError):
            observe(p, likelihood)
    p.verification_cost = 1
    assert analyze(p).action == "ABSTAIN"


def test_fixed_scale_and_pareto():
    p = simple(1, [2, 4])
    r = analyze(p)
    assert r.dominated_by == {"b": ["a"]}
    p.worlds["w"].values["c"] = {"cost": 10}
    out = analyze(p)
    assert out.best_option == "a"
    assert all(out.regret[k] == v for k, v in r.regret.items())


def test_regret_matches_corner_enumeration():
    rng = np.random.default_rng(42)
    for _ in range(10):
        box = np.sort(rng.random((3, 2, 2)), axis=-1)
        p = Plan(
            curves={k: [(0, 0), (1, 1)] for k in "xy"},
            profiles={
                str(w): dict(probability=0.5, weights={"x": w, "y": 1 - w}) for w in (0.3, 0.9)
            },
            worlds={
                "w": dict(
                    probability=1,
                    values={
                        n: dict(zip("xy", row.tolist(), strict=True))
                        for n, row in zip("abc", box, strict=True)
                    },
                )
            },
            regret_budget=1,
        )
        scores = np.array(list(product(*box.reshape(-1, 2)))).reshape(-1, 3, 2) @ np.array(
            [[0.3, 0.9], [0.7, 0.1]]
        )
        actual = (scores.max(axis=1, keepdims=True) - scores).max(axis=(0, 2))
        np.testing.assert_allclose(list(analyze(p).regret.values()), actual)


@pytest.mark.parametrize("a", [float("nan"), -1, [4, 2], 11])
def test_bad_input(a):
    with pytest.raises(ValidationError):
        simple(a, 5)


def test_bad_spec(plan):
    for k, v in [
        ("curves", dict(cost=[(0, 0), (5, 1), (10, 0)])),
        ("limits", dict(cost=(None, None))),
        ("profiles", {}),
    ]:
        with pytest.raises(ValidationError):
            Plan.model_validate({**plan.model_dump(), k: v})
    plan.profiles["quality"].probability = 0.001
    with pytest.raises(ValidationError):
        analyze(plan)


@pytest.mark.parametrize("policy", [Policy.risk_averse(), Policy.exploratory(), Policy.balanced()])
def test_dominance_grid(policy):
    grid = np.array(list(product(range(11), repeat=2))) / 10
    pairs = (grid[:, None, :] >= grid).all(axis=2) & (grid[:, None, :] > grid).any(axis=2)
    assert pairs.sum() == 4235
    for use_topsis in (True, False):
        test = policy.model_copy(update={"topsis_enabled": use_topsis, "fixed_ideals": True})
        _, score = score_options(grid, np.array([0.5, 0.5]), test)
        assert np.all((score[:, None] > score)[pairs])


def test_guarded_interface():
    client = TestClient(app)

    def post(a):
        return client.post("/robust", json={"answers": a})

    q = post([]).json()
    assert q["action"] == "ASK" and q["best_option"] is None
    assert post([True]).json()["action"] == "ABSTAIN"
    assert post([False]).json()["best_option"] == "Atlas"
    assert post([False, True]).status_code == post([1]).status_code == 422
    assert client.post("/robust", json={"answers": [], "plan": {}}).status_code == 422
    assert post([]).json()["plan_digest"] == q["plan_digest"]
    assert client.post("/decide").status_code == 404


def test_evidence_overrides_optimization():
    empty = case.model_copy(deep=True)
    empty.config.observations.clear()
    r = guarded(agent_plan, empty, baseline="current")
    assert r["action"] == "VERIFY" and r["best_option"] is None and "query" not in r
    p = agent_plan.model_copy(deep=True)
    p.worlds["current"].values["Atlas"]["quality"] = 99
    with pytest.raises(ValueError, match="baseline"):
        guarded(p, case, baseline="current")


def test_held_out_experiment():
    summary, rows = run()
    assert summary == json.loads((ROOT / "benchmarks/results/routing.json").read_bytes())
    assert len(rows) == 17 * 3 * 8
    assert sum(s["rows"] for s in summary.values()) == 206
    for s in summary.values():
        assert s["methods"]["active"]["coverage"] == 1
        assert (
            s["methods"]["active"]["conditional"]["regret"]
            == s["methods"]["known_weight"]["conditional"]["regret"]
        )
