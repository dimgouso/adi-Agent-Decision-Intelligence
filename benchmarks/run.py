"""Numerical parity, external orders, held-out ballots and measurement stress tests."""

from __future__ import annotations

import csv
import json
import os
import platform
import sys
import warnings
from collections import Counter, defaultdict

import numpy as np
import scipy
from scipy.stats import kendalltau

from adi import decide
from adi.core.mcda import topsis_score
from adi.governance import GovernanceConfig, govern
from benchmarks.problems import YEARS, ballots, heptathlon, mirror, renovation, voting_problem
from benchmarks.sources import CACHE, HERE, MANIFEST, verify

RESULTS = HERE / "results"


def external_methods():
    """Load unmodified scoring modules from verified source commits in a fresh process."""
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["MPLCONFIGDIR"] = str(HERE / ".mpl")
    os.environ["XDG_CACHE_HOME"] = str(HERE / ".mpl")
    sys.path[:0] = [str(CACHE / "kotbaton/pymcdm"), str(CACHE / "Valdecy/pyDecision")]
    from pyDecision.algorithm.saw import saw_method
    from pyDecision.algorithm.topsis import topsis_method
    from pymcdm.methods.topsis import TOPSIS
    from pymcdm.methods.wsm import WSM
    from pymcdm.normalizations import minmax_normalization

    for module in (TOPSIS, WSM, topsis_method, saw_method, minmax_normalization):
        path = sys.modules[module.__module__].__file__
        if not path.startswith(str(CACHE) + os.sep):
            raise RuntimeError(f"Unpinned import: {path}")
    return TOPSIS(), WSM(normalization_function=minmax_normalization), topsis_method, saw_method


def metrics(values, reference):
    """Expected top-k overlap under uniform tie breaking, and Kendall tau-b."""
    values = np.round(values, 12)

    def inclusion(x, k):
        boundary = np.sort(x)[-k]
        return (x > boundary).astype(float) + (x == boundary) * (
            (k - (x > boundary).sum()) / (x == boundary).sum()
        )

    return dict(
        top1=float(np.dot(inclusion(values, 1), inclusion(reference, 1))),
        top3=float(np.dot(inclusion(values, 3), inclusion(reference, 3)) / 3),
        tau=float(kendalltau(values, reference, variant="b").statistic),
    )


def compare(problem, external):
    pm_top, pm_sum, py_top, py_sum = external
    x, w, d = problem.matrix, problem.weights, problem.directions
    if np.any(np.ptp(x, axis=0) == 0):
        raise ValueError("Constant column needs an explicit common convention")
    kinds = ["max" if direction == 1 else "min" for direction in d]

    # Compare public ADI outputs after aligning by ID, never by returned rank.
    def score(topsis):
        result = decide(problem.request(topsis))
        aligned = {item.option_name: item.score for item in result.top_n}
        return np.array([aligned[n] for n in problem.alternatives])

    weighted, top = score(False), score(True)
    with warnings.catch_warnings():
        # Keep dominated options in all implementations for exactly the same choice set.
        warnings.filterwarnings(
            "ignore", message="Alternatives with indices .* are dom.*", category=UserWarning
        )
        pm1 = pm_sum(x, w, d)
        pm2 = pm_top(x, w, d)
    oriented = np.where(d == 1, x - x.min(axis=0), x.max(axis=0) - x)
    # pyDecision SAW divides benefit columns by their maximum, so translate the origin first.
    py1 = py_sum(oriented, ["max"] * len(w), w, graph=False, verbose=False)[:, 1]
    py2 = py_top(x, w, kinds, graph=False, verbose=False)
    # pyDecision TOPSIS uses vector normalization. Match it at ADI's kernel boundary.
    unit = x / np.linalg.norm(x, axis=0)
    vector = topsis_score(np.where(d == 1, unit, 1 - unit), w)
    errors = {}
    for name, a, b in [
        ("pymcdm_WSM", weighted, pm1),
        ("pymcdm_TOP", top, pm2),
        ("pyDecision_SAW", weighted, py1),
        ("pyDecision_vector_TOP", vector, py2),
    ]:
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)
        errors[name] = float(np.max(np.abs(a - b)))
    return {"ADI_WSM": weighted, "ADI_TOPSIS": top, "vector_TOPSIS": py2}, errors


def summarize(rows):
    return {key: float(np.mean([r[key] for r in rows])) for key in ("top1", "top3", "tau")}


def paired_by_final(yearly):
    """Resample entire finals together, preserving shared voters and choice sets within each."""
    rows = {(r["method"], r["year"]): r for r in yearly}
    seed = 20261213
    draws = np.random.default_rng(seed).integers(0, len(YEARS), size=(10000, len(YEARS)))
    report = {"seed": seed, "draws": len(draws), "baseline": "public_only"}
    for method in ("ADI_WSM", "ADI_TOPSIS"):
        report[method] = {}
        for metric in ("top1", "top3", "tau"):
            delta = np.array(
                [rows[method, y][metric] - rows["public_only", y][metric] for y in YEARS]
            )
            report[method][metric] = {
                "mean_difference": float(delta.mean()),
                "wins": int((delta > 1e-12).sum()),
                "ties": int((np.abs(delta) <= 1e-12).sum()),
                "percentiles_2.5_97.5": np.percentile(
                    delta[draws].mean(axis=1), [2.5, 97.5]
                ).tolist(),
            }
    return report


def lineage_trials(base, swapped, original, corrupted, policy, reference):
    """Simulate provenance labels separately from the two actual vote archives."""
    parents = {
        "sheet": [],
        "mirror": ["sheet"],
        "feed": ["sheet"],
        "reprint": ["feed"],
    }
    scenarios = {
        "labels_only": None,
        "linked_copies": dict(parents=parents),
        "unknown_copy": dict(parents={"mirror": []}),
        "incorrect_metadata": dict(parents={"mirror": [], "reprint": []}),
        "with_auditor": dict(parents={**parents, "auditor": []}),
        "same_claim": dict(
            parents=parents,
            claim_origins={"jury": "sheet", "public": "sheet"},
        ),
    }
    # This is a frozen control copy, not a third archival source.
    auditor = [
        o.model_copy(update={"origin": "auditor", "source": "simulated-audit"})
        for o in original.observations
    ]
    outcomes = {}
    for trial, request, evidence in [
        ("clean", base, original),
        ("swap", swapped, corrupted),
    ]:
        copies = [
            o.model_copy(update={"origin": "reprint", "source": "simulated-reprint"})
            for o in evidence.observations
        ]
        for name, lineage in scenarios.items():
            observations = [*evidence.observations, *copies]
            if name == "with_auditor":
                observations.extend(auditor)
            config = GovernanceConfig(
                policy=policy.model_copy(
                    update={
                        "min_origins": 1 if name == "same_claim" else 2,
                        "version": f"lineage-{name}-1",
                    }
                ),
                observations=observations,
                lineage=lineage,
            )
            report = govern(request, config).report
            outcomes.setdefault(name, {})[trial] = dict(
                status=report.status,
                conflicting_cells=sum(c.status == "conflict" for c in report.checks),
                unsupported_cells=sum(c.status == "unsupported" for c in report.checks),
                wrong_release=int(report.best_option not in (None, reference)),
            )
    return outcomes


def governance_stress(year, entries):
    number, disagreements, totals = mirror(year, entries)
    problem = voting_problem(year, entries)
    base = problem.request()
    reference = decide(base).best_option
    if reference is None:
        raise ValueError("A unique baseline is required for the switch count")
    revision = next(item["commit"] for item in MANIFEST if item["path"] == f"data/votes_{year}.csv")
    cfg = GovernanceConfig(
        policy={"version": "cross-archive-1"},
        observations=[
            dict(
                option=n,
                criterion=k,
                source=f"votes-{year}",
                revision=revision,
                origin="mirror",
                quality=1,
                value=value,
            )
            for (n, k), value in totals.items()
        ],
    )

    # One 58-point allocation per ballot. Determine ballot counts from the roster,
    # before perturbing the request or the register. Never total the claims to set policy.
    expected = {
        kind: 58 * len({v for entry in entries.values() for v in entry[kind]})
        for kind in ("jury", "public")
    }
    policies = {
        "ranking": cfg.policy,
        "winner": cfg.policy.model_copy(
            update={"version": "cross-archive-winner-1", "stability_scope": "winner"}
        ),
    }
    policies["winner_with_totals"] = policies["winner"].model_copy(
        update={"version": "cross-archive-totals-1", "expected_totals": expected}
    )
    counts = {scope: defaultdict(Counter) for scope in policies}
    positions = {(o.option, o.criterion): i for i, o in enumerate(cfg.observations)}

    def evaluate_all(request, evidence):
        return {
            scope: govern(request, evidence.model_copy(update={"policy": policy}))
            for scope, policy in policies.items()
        }

    clean = evaluate_all(base, cfg)
    unmodified = clean["ranking"]

    def tally(mode, request, evidence, core_winner):
        for scope, record in evaluate_all(request, evidence).items():
            report = record.report
            row = counts[scope][mode]
            row["trials"] += 1
            row[report.status] += 1
            row["changed_core_winner"] += int(core_winner != reference)
            row["wrong_release"] += int(report.best_option not in (None, reference))

    for i, option in enumerate(base.options):
        for j, cell in enumerate(option.values):
            for mode, value in [("missing", None), ("zero", 0.0)]:
                if cell.value == value:
                    continue
                request = base.model_copy(deep=True)
                request.options[i].values[j].value = value
                winner = decide(request).best_option
                tally(mode, request, cfg, winner)
                if mode == "zero":
                    # Negative control: the same transcription error reaches the register.
                    shared = cfg.model_copy(deep=True)
                    shared.observations[positions[option.name, cell.criterion_name]].value = 0.0
                    tally("shared_zero", request, shared, winner)
    # Deliberate negative control: swap the two top entries' complete records in both
    # copies. Totals and pairwise agreement survive this identity error.
    swapped = base.model_copy(deep=True)
    shared = cfg.model_copy(deep=True)
    first, second = [o.option_name for o in unmodified.ranking.top_n[:2]]
    options = {o.name: o for o in swapped.options}
    options[first].values, options[second].values = options[second].values, options[first].values
    for name in (first, second):
        for cell in options[name].values:
            shared.observations[positions[name, cell.criterion_name]].value = cell.value
    tally("shared_swap", swapped, shared, decide(swapped).best_option)

    def comparison(scope):
        report = clean[scope].report
        return dict(
            clean_status=report.status,
            clean_reasons=report.reasons,
            clean_winner_stability=report.metrics.winner_stability,
            stress=counts[scope],
        )

    return dict(
        year=year,
        compared=number,
        disagreements=disagreements,
        clean_status=unmodified.report.status,
        clean_reference=reference,
        clean_coverage=unmodified.report.metrics.coverage,
        clean_reasons=unmodified.report.reasons,
        clean_margin=unmodified.report.metrics.margin,
        clean_local_stability=unmodified.report.metrics.local_stability,
        clean_winner_stable=not any(
            reference in pair for pair in unmodified.ranking.sensitivity.unstable_pairs
        ),
        stress=counts["ranking"],
        winner_scope=comparison("winner"),
        expected_totals=expected,
        winner_with_totals=comparison("winner_with_totals"),
        lineage=lineage_trials(
            base, swapped, cfg, shared, policies["winner_with_totals"], reference
        ),
    )


def main():
    verify()
    external = external_methods()
    results = []
    parity = []
    archive = []

    def record(problem, group, year="", country=""):
        scores, errors = compare(problem, external)
        parity.append(dict(case=problem.name, options=len(problem.alternatives), **errors))
        if group == "held_out":
            scores.update(
                public_only=problem.matrix[:, 1],
                jury_only=problem.matrix[:, 0],
                raw_sum=problem.matrix.sum(axis=1),
            )

        def winners(a):
            return "|".join(
                name for name, v in zip(problem.alternatives, a, strict=True) if v == a.max()
            )

        for method, s in scores.items():
            results.append(
                dict(
                    group=group,
                    case=problem.name,
                    year=year,
                    country=country,
                    method=method,
                    predicted=winners(np.round(s, 12)),
                    target=winners(problem.reference),
                    **metrics(s, problem.reference),
                )
            )

    record(renovation(), "external")
    record(heptathlon(), "external")
    for year in YEARS:
        entries, voters = ballots(year)
        record(voting_problem(year, entries), "combined", year)
        for voter in voters:
            record(voting_problem(year, entries, voter), "held_out", year, voter)
        if year >= 2024:
            archive.append(governance_stress(year, entries))
        print(f"{year} complete, {len(voters)} voting countries", flush=True)
    by_method = defaultdict(list)
    by_year = defaultdict(list)
    for row in results:
        if row["group"] == "held_out":
            by_method[row["method"]].append(row)
            by_year[row["method"], row["year"]].append(row)
    yearly = [
        dict(method=m, year=y, n=len(rows), **summarize(rows))
        for (m, y), rows in sorted(by_year.items())
    ]
    summary = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "problems": len(parity),
        "alternatives_including_repeats": sum(r["options"] for r in parity),
        "max_error": {k: max(r[k] for r in parity) for k in list(parity[0])[2:]},
        "held_out_n": len(by_method["ADI_WSM"]),
        "by_ballot": {m: summarize(rows) for m, rows in by_method.items()},
        "by_final": {m: summarize([r for r in yearly if r["method"] == m]) for m in by_method},
        "paired_by_final": paired_by_final(yearly),
        "aggregate_leader_matches": {
            m: sum(r["top1"] for r in results if r["method"] == m and r["group"] == "combined")
            for m in ("ADI_WSM", "ADI_TOPSIS", "vector_TOPSIS")
        },
        "archives": archive,
    }
    RESULTS.mkdir(exist_ok=True)
    for file, rows in [("orders", results), ("parity", parity), ("yearly", yearly)]:
        with (RESULTS / f"{file}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    report = json.dumps(summary, indent=2, allow_nan=False)
    (RESULTS / "summary.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
