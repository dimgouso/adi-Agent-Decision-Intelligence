"""Provenance, corroboration, host boundaries and receipt compatibility."""

import json
from pathlib import Path
from random import Random

import pytest
from pydantic import ValidationError

from adi.governance import Case, DecisionRecord, SourceLineage, govern, review
from adi.governance.lineage import group_origins
from adi.interfaces.governed import call_governed_tool
from examples.source_independence import observer_sheet, syndicated_case


def evaluate(case):
    return govern(case.request, case.config)


@pytest.mark.parametrize(
    "graph,error",
    [
        ({"a": ["a"]}, "acyclic"),
        ({"a": ["b"], "b": ["c"], "c": ["a"]}, "acyclic"),
        ({"a": ["b"]}, "Undeclared parent"),
        ({"a": [], "b": ["a", "a"]}, "Duplicate parent"),
        ({"a": [], " a": ["a"]}, "whitespace"),
    ],
)
def test_invalid_graph_rejected(graph, error):
    with pytest.raises(ValidationError, match=error):
        SourceLineage(parents=graph)


def test_claim_origin_references_are_validated():
    with pytest.raises(ValidationError, match="Undeclared claim"):
        SourceLineage(parents={}, claim_origins={"panel_a": "unknown"})
    case = syndicated_case()
    case.config.lineage.claim_origins = {"misspelled": "wire"}
    with pytest.raises(ValidationError, match="Unknown claim criterion"):
        evaluate(case)


def test_two_publishers_are_one_group_and_one_vote_on_quality():
    case = syndicated_case()
    case.config.observations[0].quality = 0.8
    before = case.model_dump()
    linked = evaluate(case)
    assert case.model_dump() == before
    assert linked.report.status == "request_evidence"
    assert linked.report.best_option is None
    assert "Atlas/panel_a: independent groups 1/2" in linked.report.reasons
    check = linked.report.checks[0]
    assert check.independence.distinct_origins == 2
    assert check.supporting_origins == check.independence.lineage_groups == 1
    assert check.independence.claim_checked is False
    assert check.quality == 0.8
    case.config.observations.extend(observer_sheet())
    with_observer = evaluate(case)
    assert with_observer.report.best_option == "Atlas"
    check = with_observer.report.checks[0]
    assert check.supporting_origins == 2 and check.quality == pytest.approx(0.9)
    case.config.observations.reverse()
    reordered = evaluate(case)
    assert reordered.ranking == with_observer.ranking
    assert reordered.report.metrics == with_observer.report.metrics


def test_conflicting_copy_removes_whole_group_even_with_independent_support():
    case = syndicated_case()
    case.config.observations.extend(observer_sheet())
    case.config.observations[0].value = 61
    record = evaluate(case)
    check = record.report.checks[0]
    assert check.status == "conflict" and check.supporting_origins == 1
    assert check.agreement == 0.5
    with pytest.raises(ValueError):
        review(record, reviewer="Tester", action="approve", reason="Cannot waive conflict")


def test_unknown_origin_and_relaxed_coverage_cannot_waive_group_requirement():
    case = syndicated_case()
    case.config.policy.min_coverage = 0
    del case.config.lineage.parents["publisher"]
    case.config.observations.extend(observer_sheet()[1:])
    report = evaluate(case).report
    check = report.checks[0]
    assert check.independence.unknown_origins == 1
    assert check.supporting_origins == 1
    assert report.metrics.coverage == pytest.approx(5 / 6)
    assert report.status == "request_evidence"
    case.request.options[0].values.pop(0)
    case.config.policy.expected_totals.clear()
    assert "Atlas/panel_a: missing" in evaluate(case).report.reasons


def test_same_claim_is_excluded_but_cannot_hide_a_contradiction():
    case = syndicated_case()
    case.config.policy.min_origins = 1
    case.config.lineage.claim_origins = {"panel_a": "panel_b"}
    # publisher combines both panels. Its overlap links the complete group.
    check = evaluate(case).report.checks[0]
    assert check.independence.claim_checked and check.independence.claim_linked_groups == 1
    assert check.supporting_origins == 0 and check.quality == 0
    assert check.independence.lineage_groups == 1 and check.agreement is None
    case.config.observations.extend(observer_sheet())
    assert evaluate(case).report.best_option == "Atlas"
    case.config.observations[0].value = 61
    result = evaluate(case).report
    assert result.status == "request_evidence"
    assert result.checks[0].independence.excluded_conflict
    assert result.checks[0].status == "conflict"


def test_bridge_is_local_to_the_origins_present_for_this_cell():
    roots = SourceLineage(
        parents={"x": [], "y": [], "z": [], "xy": ["x", "y"], "yz": ["y", "z"]}
    ).roots()
    separate, _ = group_origins({"x", "z"}, roots, None)
    assert separate == {"x": "x", "z": "z"}
    linked, counts = group_origins({"x", "xy", "yz", "z"}, roots, None)
    assert len(set(linked.values())) == counts.lineage_groups == 1
    blocked, counts = group_origins({"x", "xy", "yz", "z"}, roots, "z")
    assert not blocked and counts.claim_linked_groups == 1


def test_grouping_matches_pairwise_overlap_closure():
    rng = Random(82)
    for _ in range(100):
        roots = {str(i): frozenset(rng.sample(range(16), rng.randint(1, 3))) for i in range(10)}
        groups, _ = group_origins(set(roots), roots, None)
        for node in roots:
            reached = {node}
            for _ in range(len(roots)):
                more = {n for n in roots if any(roots[n] & roots[r] for r in reached)}
                if more == reached:
                    break
                reached = more
            assert reached == {n for n in roots if groups[n] == groups[node]}


def test_deep_lineage_is_iterative():
    graph = {"0": [], **{str(i): [str(i - 1)] for i in range(1, 1200)}}
    assert SourceLineage(parents=graph).roots()["1199"] == {"0"}


def test_agent_cannot_set_lineage_or_read_private_graph():
    case = syndicated_case()
    payload = {
        "measurements": [
            dict(option=o.name, criterion=v.criterion_name, value=v.value)
            for o in case.request.options
            for v in o.values
        ]
    }
    result = call_governed_tool(case, payload)
    assert result["checks"][0]["independence"]["lineage_groups"] == 1
    assert "wire" not in json.dumps(result)
    with pytest.raises(ValidationError):
        call_governed_tool(case, payload | {"lineage": {"parents": {}}})


def test_v3_receipt_binds_graph_and_diagnostics(tmp_path):
    case = syndicated_case()
    case.config.observations.extend(observer_sheet())
    case.config.policy.require_review = True
    record = evaluate(Case.model_validate_json(case.model_dump_json()))
    assert record.schema_version == 3
    path = tmp_path / "receipt.json"
    record.save(path)
    saved = DecisionRecord.model_validate_json(path.read_bytes())
    assert saved.verify(record.digest) and saved.replay()
    approved = review(saved, reviewer="Test", action="approve", reason="Reviewed")
    assert approved.replay() and approved.public_result()["best_option"] == "Atlas"
    saved.case.config.lineage.parents["publisher"] = []
    assert not saved.verify() and not saved.replay()
    record.report.checks[0].independence.lineage_groups += 1
    assert not record.verify()


@pytest.mark.parametrize("version", [1, 2])
def test_old_receipts_do_not_accept_unsigned_lineage(version, tmp_path):
    fixture = Path(__file__).parent / "fixtures" / f"governance-v{version}.json"
    old = DecisionRecord.model_validate_json(fixture.read_bytes())
    assert old.replay()
    if version == 2:
        assert old.verify("153d09cd75919956cf51fb0e31dd765a3c28d0ed65f2d1f41573e50813a8172d")
    revised = review(old, reviewer="Tester", action="approve", reason="Checked")
    path = tmp_path / "historical.json"
    revised.save(path)
    assert b"lineage" not in path.read_bytes() and b"independence" not in path.read_bytes()
    assert DecisionRecord.model_validate_json(path.read_bytes()).replay()
    old.case.config.lineage = SourceLineage(parents={})
    assert not old.verify()
    revised.report.checks[0].independence = (
        evaluate(syndicated_case()).report.checks[0].independence
    )
    assert not revised.verify()


def test_host_can_distinguish_unknown_from_no_shared_roots():
    lineage = syndicated_case().config.lineage
    assert lineage.shared_roots("wire", "publisher") == ["panel_a", "panel_b"]
    assert lineage.shared_roots("panel_a", "publisher") == ["panel_a"]
    assert lineage.shared_roots("publisher", "observer") == []
    assert lineage.shared_roots("unregistered", "publisher") is None
