"""Published decision matrices, voting records and country-held-out targets."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from adi import DecisionRequest
from benchmarks.sources import CACHE

YEARS = (2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026)


def read_csv(path: Path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@dataclass
class Problem:
    name: str
    alternatives: list[str]
    criteria: list[str]
    matrix: np.ndarray
    weights: np.ndarray
    directions: np.ndarray
    reference: np.ndarray

    def request(self, topsis=False):
        return DecisionRequest(
            options=[
                dict(
                    name=name,
                    values=[
                        dict(criterion_name=c, value=float(x), confidence=1.0)
                        for c, x in zip(self.criteria, row, strict=True)
                    ],
                )
                for name, row in zip(self.alternatives, self.matrix, strict=True)
            ],
            criteria=[
                dict(name=c, weight=float(w), direction="benefit" if d == 1 else "cost")
                for c, w, d in zip(self.criteria, self.weights, self.directions, strict=True)
            ],
            policy_overrides={"topsis_enabled": topsis},
        )


def renovation():
    folder = CACHE / "pleonardas/mcdm-renovation-ranking"
    data = read_csv(folder / "data/decision_matrix.csv")
    ranks = read_csv(folder / "data/expert_ranks.csv")
    ref = {
        row[""]: -int(row["Value"])
        for row in read_csv(folder / "tests/expected/final__topsis_rank.csv")
    }
    names = list(ref)
    x = np.array([[float(c[a]) for c in data] for a in names])
    weights = np.array([float(c["Weight_qj"]) for c in data])
    votes = np.array([[int(row[c["Criterion"]]) for c in data] for row in ranks])
    np.testing.assert_array_equal(np.sort(votes, axis=1), np.tile(np.arange(1, 10), (10, 1)))
    np.testing.assert_allclose(votes.sum(axis=0) / votes.sum(), weights, rtol=0, atol=1e-14)
    return Problem(
        "renovation",
        names,
        [c["English"] for c in data],
        x,
        weights,
        np.array([1 if c["MinMax"] == "Max" else -1 for c in data]),
        np.array([ref[n] for n in names]),
    )


def heptathlon():
    rows = read_csv(CACHE / "vincentarelbundock/Rdatasets/csv/HSAUR/heptathlon.csv")
    events = list(rows[0])[1:-1]
    return Problem(
        "heptathlon",
        [r["rownames"] for r in rows],
        events,
        np.array([[float(r[e]) for e in events] for r in rows]),
        np.ones(7) / 7,
        np.array([-1 if e in ("hurdles", "run200m", "run800m") else 1 for e in events]),
        np.array([int(r["score"]) for r in rows]),
    )


def ballots(year):
    source = CACHE / f"EurovisionAPI/dataset/data/senior/{year}/rounds/final.json"
    performances = json.loads(source.read_text())["performances"]
    voters = {
        v for p in performances for s in p["scores"] if s["name"] == "public" for v in s["votes"]
    }
    entries = {}
    for p in performances:
        scores = {s["name"]: s for s in p["scores"]}
        # The only national ballot absent from this entry is its own. Never use final place.
        (country,) = voters - set(scores["public"]["votes"])
        if country in entries or country == "WLD":
            raise ValueError("Invalid entry identifier")
        if scores["total"]["points"] != scores["public"]["points"] + scores["jury"]["points"]:
            raise ValueError("Inconsistent totals")
        entries[country] = {}
        for kind in ("jury", "public"):
            record = scores[kind]
            votes = record["votes"]
            expected = voters - {country} - ({"WLD"} if kind == "jury" else set())
            if set(votes) != expected or sum(votes.values()) != record["points"]:
                raise ValueError("Incomplete vote breakdown")
            entries[country][kind] = votes
    for v in voters - {"WLD"}:
        for kind in ("jury", "public"):
            points = sorted(row[kind][v] for n, row in entries.items() if n != v and row[kind][v])
            if points != [1, 2, 3, 4, 5, 6, 7, 8, 10, 12]:
                raise ValueError(f"Unexpected ballot in {year} {v} {kind}")
    return entries, sorted(voters - {"WLD"})


def voting_problem(year, entries, held_out=None):
    names = sorted(set(entries) - {held_out})
    matrix = np.array(
        [
            [
                sum(val for voter, val in entries[n][kind].items() if voter != held_out)
                for kind in ("jury", "public")
            ]
            for n in names
        ],
        dtype=float,
    )
    if held_out is None:
        target = matrix.sum(axis=1)
    else:
        target = np.array([entries[n]["public"][held_out] for n in names])
    return Problem(
        str(year) if held_out is None else f"{year}-{held_out}",
        names,
        ["jury", "public"],
        matrix,
        np.array([0.5, 0.5]),
        np.array([1, 1]),
        target,
    )


def mirror(year, entries):
    """Align the two archives by year, round, voter, recipient and channel."""
    rows = read_csv(CACHE / f"fortify-flowerdewt/eurovision-maps/data/votes_{year}.csv")
    values = {}
    for r in rows:
        if r["round"] != "final" or int(r["year"]) != year:
            continue
        n, v = r["to_country_id"].upper(), r["from_country_id"].upper()
        for kind, field in (("public", "tele_points"), ("jury", "jury_points")):
            if n == v or (v == "WLD" and kind == "jury"):
                if int(r[field] or 0) != 0:
                    raise ValueError("Unexpected structural vote")
                continue
            if (n, v, kind) in values:
                raise ValueError("Duplicate mirror row")
            values[n, v, kind] = int(r[field])
    original = {
        (n, v, k): score
        for n, row in entries.items()
        for k, votes in row.items()
        for v, score in votes.items()
    }
    if original.keys() != values.keys():
        raise ValueError(f"Misaligned archives {year}")
    return (
        len(values),
        sum(values[key] != original[key] for key in values),
        {
            (n, k): sum(values[n, v, k] for v in votes)
            for n, row in entries.items()
            for k, votes in row.items()
        },
    )
