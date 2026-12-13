"""ADI DecisionRequest schema — the strict input contract."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, FiniteFloat, field_validator, model_validator


class CriterionDirection(str, Enum):
    """Benefit criteria: higher raw value is better. Cost: lower is better."""

    BENEFIT = "benefit"
    COST = "cost"


class FuzzySet(BaseModel):
    """Triangular or trapezoidal fuzzy set defining linguistic terms."""

    low: tuple[FiniteFloat, FiniteFloat, FiniteFloat] = Field(description="(a, b, c) triangular")
    medium: tuple[FiniteFloat, FiniteFloat, FiniteFloat] = Field(description="(a, b, c) triangular")
    high: tuple[FiniteFloat, FiniteFloat, FiniteFloat] = Field(description="(a, b, c) triangular")

    @model_validator(mode="after")
    def ordered_triangles(self) -> "FuzzySet":
        for a, b, c in (self.low, self.medium, self.high):
            if not a <= b <= c:
                raise ValueError("Triangle parameters must be ordered")
        return self


class FuzzySetDefinition(BaseModel):
    """Single fuzzy membership function (for confidence-aware fuzzification)."""

    name: str = Field(description="Label: 'low', 'medium', 'high', etc.")
    type: str = Field(
        default="triangular",
        description="'triangular', 'trapezoidal', or 'gaussian'",
    )
    params: list[FiniteFloat] = Field(
        description="triangular=[a,b,c], trapezoidal=[a,b,c,d], gaussian=[mean,sigma]",
    )

    @model_validator(mode="after")
    def valid_shape(self) -> "FuzzySetDefinition":
        sizes = {"triangular": 3, "trapezoidal": 4, "gaussian": 2}
        if sizes.get(self.type) != len(self.params):
            raise ValueError("Unknown membership function or wrong number of parameters")
        if self.type == "gaussian":
            if self.params[1] <= 0:
                raise ValueError("Gaussian sigma must be positive")
        elif sorted(self.params) != self.params:
            raise ValueError("Membership function parameters must be ordered")
        return self


class Criterion(BaseModel):
    """A single evaluation criterion with weight, direction, and optional fuzzy config."""

    name: str = Field(min_length=1, max_length=64)
    weight: float = Field(gt=0.0, le=1.0, description="Relative importance weight (0–1]")
    direction: CriterionDirection = CriterionDirection.BENEFIT
    fuzzy_set: FuzzySet | None = None
    fuzzy_set_definitions: list[FuzzySetDefinition] | None = Field(
        default=None,
        description="Optional list of MFs for confidence-aware fuzzification (overrides fuzzy_set when set)",
    )
    description: str = ""
    bounds: tuple[FiniteFloat, FiniteFloat] | None = Field(
        default=None,
        description="Fixed raw min/max for linear normalization. Values outside are clipped.",
    )

    @model_validator(mode="after")
    def validate_scale(self) -> "Criterion":
        if self.bounds is not None:
            if self.bounds[0] >= self.bounds[1]:
                raise ValueError("bounds must be strictly increasing")
            if self.fuzzy_set or self.fuzzy_set_definitions:
                raise ValueError("Fuzzy criteria derive their scale from the membership functions")
        definitions = self.fuzzy_set_definitions or []
        if len({f.name for f in definitions}) != len(definitions):
            raise ValueError("Fuzzy labels must be unique")
        return self


class EvidenceItem(BaseModel):
    """A piece of evidence attached to an option's criterion value."""

    source: str = Field(description="Citation, URL, DOI, or internal ref")
    quality: float = Field(ge=0.0, le=1.0, default=0.5, description="Evidence quality score (0–1)")
    note: str = ""


class OptionValue(BaseModel):
    """The raw value for one criterion of one option."""

    criterion_name: str
    value: FiniteFloat | None = Field(
        default=None, description="Raw numeric value; None means missing"
    )
    confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Explicit confidence for this value (0–1). If None, derived from evidence.",
    )
    evidence: list[EvidenceItem] = Field(default_factory=list)


class Option(BaseModel):
    """A candidate option to be evaluated."""

    name: str = Field(min_length=1, max_length=128)
    values: list[OptionValue] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def get_value(self, criterion_name: str) -> float | None:
        for v in self.values:
            if v.criterion_name == criterion_name:
                return v.value
        return None

    def get_evidence(self, criterion_name: str) -> list[EvidenceItem]:
        for v in self.values:
            if v.criterion_name == criterion_name:
                return v.evidence
        return []

    def get_confidence(self, criterion_name: str) -> float | None:
        """Return explicit confidence for criterion if set, else None (caller may derive from evidence)."""
        for v in self.values:
            if v.criterion_name == criterion_name:
                return v.confidence
        return None


class ConstraintType(str, Enum):
    MUST_INCLUDE = "must_include"  # option must be in result
    MUST_EXCLUDE = "must_exclude"  # option must not be ranked
    MIN_VALUE = "min_value"  # option.criterion must be >= threshold
    MAX_VALUE = "max_value"  # option.criterion must be <= threshold


class Constraint(BaseModel):
    """A hard or soft constraint on the decision."""

    constraint_type: ConstraintType
    option_name: str | None = None
    criterion_name: str | None = None
    threshold: FiniteFloat | None = None
    hard: bool = Field(default=True, description="Hard=eliminates violators; soft=penalizes")

    @model_validator(mode="after")
    def validate_target(self) -> "Constraint":
        if self.constraint_type in (ConstraintType.MIN_VALUE, ConstraintType.MAX_VALUE):
            if not self.criterion_name or self.threshold is None:
                raise ValueError("Threshold constraints require criterion_name and threshold")
        elif not self.option_name:
            raise ValueError("Inclusion and exclusion require option_name")
        return self


class WeightProfile(BaseModel):
    """Learned or explicit weights per criterion (for learning/feedback)."""

    weights: dict[str, FiniteFloat] = Field(default_factory=dict)
    fuzzy_overrides: dict[str, list[dict]] | None = None

    @field_validator("weights")
    @classmethod
    def nonnegative(cls, weights: dict[str, float]) -> dict[str, float]:
        if any(w < 0 for w in weights.values()):
            raise ValueError("Preference weights must be nonnegative")
        return weights


class WeightSampling(BaseModel):
    """Optional weight uncertainty experiment around the effective weights."""

    samples: int = Field(default=1000, ge=1, le=10000)
    concentration: float = Field(default=20, ge=1, le=1_000_000)
    seed: int = Field(default=0, ge=0)


class DecisionRequest(BaseModel):
    """Full input contract for ADI decision engine. No free text passes core."""

    options: list[Option] = Field(min_length=2, description="At least 2 options required")
    criteria: list[Criterion] = Field(min_length=1)
    constraints: list[Constraint] = Field(default_factory=list)
    policy_name: str = Field(
        default="balanced",
        description="Name of the policy strategy to apply",
    )
    policy_overrides: dict[str, Any] = Field(
        default_factory=dict,
        description="Override specific policy parameters inline",
    )
    weight_sampling: WeightSampling | None = None
    profile_id: str | None = Field(
        default=None,
        description="Optional profile ID for loading learned weights",
    )
    preferences: WeightProfile | None = Field(
        default=None,
        description="Explicit weight overrides (e.g. from loaded profile)",
    )
    context: str = Field(
        default="",
        max_length=512,
        description="Optional human-readable context (for logging/explanation only)",
    )

    @field_validator("criteria")
    @classmethod
    def weights_must_be_positive(cls, criteria: list[Criterion]) -> list[Criterion]:
        for c in criteria:
            if c.weight <= 0:
                raise ValueError(f"Criterion '{c.name}' weight must be > 0")
        return criteria

    @model_validator(mode="after")
    def all_option_values_reference_known_criteria(self) -> "DecisionRequest":
        known = {c.name for c in self.criteria}
        if len(known) != len(self.criteria):
            raise ValueError("Criterion names must be unique")
        if len({o.name for o in self.options}) != len(self.options):
            raise ValueError("Option names must be unique")
        for opt in self.options:
            if len({v.criterion_name for v in opt.values}) != len(opt.values):
                raise ValueError(f"Duplicate criterion value for option '{opt.name}'")
            for v in opt.values:
                if v.criterion_name not in known:
                    raise ValueError(
                        f"Option '{opt.name}' references unknown criterion '{v.criterion_name}'"
                    )
        return self

    @model_validator(mode="after")
    def constraint_references_valid(self) -> "DecisionRequest":
        known_options = {o.name for o in self.options}
        known_criteria = {c.name for c in self.criteria}
        for constraint in self.constraints:
            if constraint.option_name and constraint.option_name not in known_options:
                raise ValueError(f"Constraint references unknown option '{constraint.option_name}'")
            if constraint.criterion_name and constraint.criterion_name not in known_criteria:
                raise ValueError(
                    f"Constraint references unknown criterion '{constraint.criterion_name}'"
                )
        return self
