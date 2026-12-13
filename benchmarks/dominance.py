"""Reproduce the two-criterion Pareto audit through the public governance API."""

import json
from collections import Counter
from itertools import combinations, product
from pathlib import Path

from adi import DecisionRequest
from adi.governance import GovernanceConfig, govern


def audit():
    rows = {}
    for policy in ("balanced", "risk_averse", "exploratory"):
        counts = Counter(cases=0, weaker_first=0, ties=0, weaker_released=0)
        for low, high in combinations(product(range(11), repeat=2), 2):
            if low[1] > high[1]:
                continue
            request = DecisionRequest(
                policy_name=policy,
                criteria=[dict(name=k, weight=0.5, bounds=(0, 10)) for k in "xy"],
                options=[
                    dict(
                        name=n,
                        values=[
                            dict(criterion_name=k, value=v, confidence=1)
                            for k, v in zip("xy", pair, strict=True)
                        ],
                    )
                    for n, pair in (("A", high), ("B", low))
                ],
            )
            register = GovernanceConfig(
                policy=dict(version="grid-1"),
                observations=[
                    dict(
                        option=o.name,
                        criterion=c.criterion_name,
                        value=c.value,
                        quality=1,
                        origin="lab",
                        source="lab",
                        revision="1",
                    )
                    for o in request.options
                    for c in o.values
                ],
            )
            record = govern(request, register)
            counts["cases"] += 1
            counts["weaker_first"] += int(record.ranking.best_option == "B")
            counts["ties"] += int(record.ranking.status == "tie")
            counts["weaker_released"] += int(record.report.best_option == "B")
        rows[policy] = dict(counts)
    return rows


if __name__ == "__main__":
    result = json.dumps(audit(), indent=2)
    print(result)
    Path(__file__).with_name("results").joinpath("dominance.json").write_text(result + "\n")
