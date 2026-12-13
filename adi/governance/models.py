"""Contracts for evidence supplied by the host and decisions released to callers."""

from graphlib import CycleError, TopologicalSorter
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StringConstraints,
    field_validator,
    model_validator,
)

from adi.schemas.decision_request import DecisionRequest

Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Unit = Annotated[float, Field(ge=0, le=1)]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Observation(Contract):
    """An independently registered measurement in the same units as the request."""

    option: Label
    criterion: Label
    source: Label
    revision: Label
    origin: Label  # documents from a common provider count once
    value: FiniteFloat
    quality: Unit


class Outcome(Contract):
    value: FiniteFloat
    probability: float = Field(gt=0, le=1)


class Question(Contract):
    option: Label
    criterion: Label
    outcomes: list[Outcome] = Field(min_length=2, max_length=64)

    @model_validator(mode="after")
    def check_distribution(self):
        if abs(sum(x.probability for x in self.outcomes) - 1) > 1e-10:
            raise ValueError("Outcome probabilities must sum to one")
        if len({x.value for x in self.outcomes}) != len(self.outcomes):
            raise ValueError("Outcome values must be distinct")
        return self


StabilityScope = Literal["ranking", "winner"]


class GovernancePolicy(Contract):
    version: Label
    min_coverage: Unit = 1.0
    min_quality: Unit = 0.7
    min_origins: int = Field(default=1, ge=1)
    required_origins: dict[Label, Annotated[int, Field(ge=1)]] = Field(default_factory=dict)
    min_margin: Unit = 0.02
    min_stability: Unit = 0.8
    stability_scope: StabilityScope = "ranking"
    expected_totals: dict[Label, FiniteFloat] = Field(default_factory=dict)
    require_review: bool = False
    critical_criteria: list[Label] = Field(default_factory=list)
    tolerances: dict[Label, Annotated[FiniteFloat, Field(ge=0)]] = Field(default_factory=dict)


class SourceLineage(Contract):
    """Host-declared dependencies. Only explicit leaves are primary origins."""

    parents: dict[Label, list[Label]]
    claim_origins: dict[Label, Label] = Field(default_factory=dict)

    @field_validator("parents", "claim_origins", mode="before")
    @classmethod
    def unambiguous_keys(cls, value):
        # Prevent two distinct keys from collapsing into one during label validation.
        if isinstance(value, dict) and any(isinstance(k, str) and k != k.strip() for k in value):
            raise ValueError("Lineage keys cannot contain surrounding whitespace")
        return value

    @model_validator(mode="after")
    def validate_graph(self):
        for name, parents in self.parents.items():
            if len(parents) != len(set(parents)):
                raise ValueError(f"Duplicate parent for {name}")
            if not set(parents) <= self.parents.keys():
                raise ValueError(f"Undeclared parent for {name}")
        if not set(self.claim_origins.values()) <= self.parents.keys():
            raise ValueError("Undeclared claim origin")
        try:
            TopologicalSorter(self.parents).prepare()
        except CycleError as exc:
            raise ValueError("Source lineage must be acyclic") from exc
        return self

    def roots(self) -> dict[str, frozenset[str]]:
        """Resolve transitive dependencies once per assessment, without recursion."""
        roots = {}
        for node in TopologicalSorter(self.parents).static_order():
            parents = self.parents[node]
            roots[node] = (
                frozenset().union(*(roots[p] for p in parents)) if parents else frozenset([node])
            )
        return roots

    def shared_roots(self, first: str, second: str) -> list[str] | None:
        """List declared common inputs. None means at least one origin is unknown."""
        roots = self.roots()
        if first not in roots or second not in roots:
            return None
        return sorted(roots[first] & roots[second])


class GovernanceConfig(Contract):
    policy: GovernancePolicy
    lineage: SourceLineage | None = None
    observations: list[Observation] = Field(default_factory=list)
    questions: list[Question] = Field(default_factory=list)

    @model_validator(mode="after")
    def unique_entries(self):
        keys = {(x.option, x.criterion, x.source, x.revision) for x in self.observations}
        if len(keys) != len(self.observations):
            raise ValueError("Duplicate observation for source and revision")
        if len({(x.source, x.origin) for x in self.observations}) != len(
            {x.source for x in self.observations}
        ):
            raise ValueError("A source must have a consistent origin")
        if len({(q.option, q.criterion) for q in self.questions}) != len(self.questions):
            raise ValueError("Duplicate question")
        return self


class Case(Contract):
    request: DecisionRequest
    config: GovernanceConfig

    @model_validator(mode="after")
    def check_references(self):
        names = {o.name for o in self.request.options}
        keys = {c.name for c in self.request.criteria}
        policy = self.config.policy
        if (
            not (
                set(policy.critical_criteria)
                | set(policy.tolerances)
                | set(policy.required_origins)
                | set(policy.expected_totals)
            )
            <= keys
        ):
            raise ValueError("Unknown governance criterion")
        if self.config.lineage and not self.config.lineage.claim_origins.keys() <= keys:
            raise ValueError("Unknown claim criterion")
        for entry in [*self.config.observations, *self.config.questions]:
            if entry.option not in names or entry.criterion not in keys:
                raise ValueError(f"Unknown evidence target {entry.option}/{entry.criterion}")
        return self


class IndependenceCheck(Contract):
    """Counts for one cell. Private lineage identifiers stay in the host configuration."""

    distinct_origins: int
    unknown_origins: int
    lineage_groups: int
    claim_checked: bool
    claim_linked_groups: int
    excluded_conflict: bool = False


class EvidenceCheck(Contract):
    option: str
    criterion: str
    critical: bool
    status: Literal["missing", "unsupported", "conflict", "weak", "supported"]
    sources: list[tuple[str, str]]
    independence: IndependenceCheck | None = None
    supporting_origins: int
    required_origins: int
    quality: Unit
    agreement: Unit | None


class Metrics(Contract):
    evidence_quality: Unit
    coverage: Unit
    agreement: Unit | None
    local_stability: Unit
    winner_stability: Unit | None = None
    stability_scope: StabilityScope = "ranking"
    first_place_share: Unit | None
    margin: float | None
    hard_constraints_passed: bool
    fuzzy_readiness: Unit | None


class Probe(Contract):
    value: float
    leaders: list[str]
    probability: Unit | None = None


class InformationPriority(Contract):
    option: str
    criterion: str
    critical: bool
    probes: list[Probe]
    can_change_leaders: bool
    evpi: float | None = None
    explanation: str


class GovernanceReport(Contract):
    status: Literal["recommended", "request_evidence", "review_required", "infeasible", "tie"]
    best_option: str | None
    policy_version: str
    reasons: list[str]
    metrics: Metrics
    checks: list[EvidenceCheck]
    priorities: list[InformationPriority]
