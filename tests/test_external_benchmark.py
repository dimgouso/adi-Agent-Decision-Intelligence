"""Offline checks for the benchmark protocol and the checked-in measurements."""

import csv
import json
from collections import defaultdict
from statistics import mean

import numpy as np
import pytest

from benchmarks import sources
from benchmarks.problems import YEARS, voting_problem

RESULTS = sources.HERE / "results"


def rows(name):
    with (RESULTS / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def summary():
    return json.loads((RESULTS / "summary.json").read_text())


def test_holdout_excludes_home_entry_and_both_channels():
    entries = {
        "C": {"jury": {"A": 1, "B": 4}, "public": {"A": 12, "B": 6, "WLD": 1}},
        "A": {"jury": {"C": 1, "B": 2}, "public": {"C": 3, "B": 4, "WLD": 0}},
        "B": {"jury": {"A": 2, "C": 3}, "public": {"A": 10, "C": 5, "WLD": 0}},
    }
    fold = voting_problem(2026, entries, "A")
    assert fold.alternatives == ["B", "C"]
    np.testing.assert_array_equal(fold.matrix, [[3, 5], [4, 7]])
    np.testing.assert_array_equal(fold.reference, [10, 12])
    entries["B"]["jury"]["A"] = 12
    entries["B"]["public"]["A"] = 0
    changed = voting_problem(2026, entries, "A")
    np.testing.assert_array_equal(fold.matrix, changed.matrix)
    np.testing.assert_array_equal(changed.reference, [0, 12])


def test_altered_cache_is_rejected(monkeypatch, tmp_path):
    item = sources.MANIFEST[0]
    target = tmp_path / item["repo"] / item["path"]
    target.parent.mkdir(parents=True)
    target.write_bytes(b"unexpected content")
    monkeypatch.setattr(sources, "CACHE", tmp_path)
    with pytest.raises(ValueError, match="Digest mismatch"):
        sources.verify()


def test_reference_comparisons_cover_all_cases():
    data = rows("parity")
    report = summary()
    assert len({r["case"] for r in data}) == len(data) == report["problems"] == 405
    assert sum(int(r["options"]) for r in data) == report["alternatives_including_repeats"]
    assert len(report["max_error"]) == 4
    for method, error in report["max_error"].items():
        assert max(float(r[method]) for r in data) == error <= 1e-12


def test_recompute_held_out_metrics_from_per_country_rows():
    report = summary()
    grouped = defaultdict(list)
    for row in rows("orders"):
        if row["group"] == "held_out":
            grouped[row["method"], int(row["year"])].append(row)
    annual = {(r["method"], int(r["year"])): r for r in rows("yearly")}
    assert set(annual) == set(grouped)
    for method, averages in report["by_ballot"].items():
        all_rows = [r for y in YEARS for r in grouped[method, y]]
        assert len({r["case"] for r in all_rows}) == len(all_rows) == report["held_out_n"] == 393
        for key, value in averages.items():
            assert mean(float(r[key]) for r in all_rows) == pytest.approx(value)
            for y in YEARS:
                year = annual[method, y]
                assert int(year["n"]) == len(grouped[method, y])
                assert mean(float(r[key]) for r in grouped[method, y]) == pytest.approx(
                    float(year[key])
                )
            assert mean(float(annual[method, y][key]) for y in YEARS) == pytest.approx(
                report["by_final"][method][key]
            )


def test_stress_controls_are_paired():
    archives = summary()["archives"]
    assert sum(a["compared"] for a in archives) == 5448
    for case in archives:
        assert case["disagreements"] == 0
        stress = case["stress"]
        for mode in ("missing", "zero"):
            assert stress[mode]["trials"] == stress[mode]["request_evidence"]
            assert stress[mode]["wrong_release"] == 0
        for key in ("trials", "changed_core_winner"):
            assert stress["shared_zero"][key] == stress["zero"][key]


def test_top_k_ties_receive_fractional_credit():
    pytest.importorskip("scipy")
    from benchmarks.run import metrics

    result = metrics(np.array([5, 5, 2, 2]), np.array([4, 3, 2, 1]))
    assert result["top1"] == 0.5
    assert result["top3"] == pytest.approx(2.5 / 3)


def test_winner_scope_and_total_checks_include_the_failure_control():
    archives = summary()["archives"]
    for entry in archives:
        assert entry["clean_winner_stable"]
        for name in ("winner_scope", "winner_with_totals"):
            result = entry[name]
            assert result["clean_winner_stability"] == 1
            assert result["clean_status"] == "recommended"
            for mode, counts in result["stress"].items():
                assert counts["trials"] == entry["stress"][mode]["trials"]
                if mode in ("missing", "zero") or (
                    mode == "shared_zero" and name == "winner_with_totals"
                ):
                    assert counts["trials"] == counts["request_evidence"]
                    assert counts["wrong_release"] == 0
            assert result["stress"]["shared_swap"]["wrong_release"] == 1


def test_lineage_controls_distinguish_abstention_from_conflict_detection():
    for archive in summary()["archives"]:
        outcomes = archive["lineage"]
        for scenario in ("linked_copies", "unknown_copy", "same_claim"):
            for trial in ("clean", "swap"):
                row = outcomes[scenario][trial]
                assert row["status"] == "request_evidence"
                assert row["unsupported_cells"] > 0 and row["conflicting_cells"] == 0
                assert row["wrong_release"] == 0
        for scenario in ("labels_only", "incorrect_metadata"):
            assert outcomes[scenario]["swap"]["wrong_release"] == 1
        auditor = outcomes["with_auditor"]
        assert auditor["clean"]["status"] == "recommended"
        assert auditor["clean"]["wrong_release"] == 0
        assert auditor["swap"]["status"] == "request_evidence"
        assert auditor["swap"]["conflicting_cells"] == 4
        assert auditor["swap"]["wrong_release"] == 0
