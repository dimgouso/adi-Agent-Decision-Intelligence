"""Finite preference hypotheses and joint scenarios on fixed utility scales."""

import itertools
from typing import Annotated, Literal

from pydantic import Field, FiniteFloat, model_validator

from adi.governance.models import Contract, Label, Unit

Mass = Annotated[float, Field(gt=0, le=1)]
Reading = FiniteFloat | tuple[FiniteFloat, FiniteFloat] | None


class World(Contract):
    values: dict[Label, dict[Label, Reading]] = Field(min_length=1)
    probability: Mass


class Preference(Contract):
    weights: dict[Label, Unit]
    probability: Mass


class Plan(Contract):
    """Fixed utility knots, uncertain readings and positive prior masses."""

    curves: dict[Label, list[tuple[FiniteFloat, Unit]]] = Field(min_length=1)
    worlds: dict[Label, World] = Field(min_length=1)
    profiles: dict[Label, Preference] = Field(min_length=1)
    limits: dict[Label, tuple[FiniteFloat | None, FiniteFloat | None]] = Field(default_factory=dict)
    regret_budget: Unit
    question_cost: Unit = 0
    verification_cost: Unit = 0

    @model_validator(mode="after")
    def consistent(self):
        for table in (self.profiles, self.worlds):
            if abs(sum(v.probability for v in table.values()) - 1) > 1e-10:
                raise ValueError("Probabilities must sum to one")
        for p in self.profiles.values():
            if p.weights.keys() != self.curves.keys() or abs(sum(p.weights.values()) - 1) > 1e-10:
                raise ValueError("Provide normalized weights for every criterion")
        for knots in self.curves.values():
            if len(knots) < 2 or any(x >= y for (x, _), (y, _) in itertools.pairwise(knots)):
                raise ValueError("Utility knots need strictly increasing inputs")
            u = [y for _, y in knots]
            if u != sorted(u) and u != sorted(u, reverse=True):
                raise ValueError("Utility curves must be monotone")
        for k, (lo, hi) in self.limits.items():
            if (
                k not in self.curves
                or (lo is None and hi is None)
                or (lo is not None and hi is not None and hi < lo)
            ):
                raise ValueError("Invalid hard limit")
        names = next(iter(self.worlds.values())).values.keys()
        for world in self.worlds.values():
            if world.values.keys() != names:
                raise ValueError("Scenarios must share the same alternatives")
            for row in world.values.values():
                if row.keys() != self.curves.keys():
                    raise ValueError("Specify every criterion, using null for missing data")
                for k, v in row.items():
                    if v is None:
                        continue
                    a, b = v if isinstance(v, tuple) else (v, v)
                    knots = self.curves[k]
                    if not knots[0][0] <= a <= b <= knots[-1][0]:
                        raise ValueError(
                            f"Reading outside fixed scale or reversed interval for {k}"
                        )
        return self


class Query(Contract):
    criterion: str
    threshold: Unit
    worst_after: float
    expected_gain: float | None


class Result(Contract):
    action: Literal["DECIDE", "ASK", "VERIFY", "ABSTAIN"]
    reason: str
    best_option: str | None = None
    regret: dict[str, float] = Field(default_factory=dict)
    witnesses: dict[str, tuple[str, str, str]] = Field(default_factory=dict)
    dominated_by: dict[str, list[str]] = Field(default_factory=dict)
    infeasible: list[str] = Field(default_factory=list)
    query: Query | None = None
    world_evpi: float | None = None
    world_worst_after: float | None = None
    expected_utility: dict[str, float] | None = None
    gaps: list[str] = Field(default_factory=list)
