"""Host-bound interface for agents. The caller supplies raw measurements only."""

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StrictStr

from adi.governance import Case, DecisionRecord, govern
from adi.schemas.decision_request import OptionValue


class Measurement(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    option: StrictStr
    criterion: StrictStr
    value: FiniteFloat | None


class Measurements(BaseModel):
    model_config = ConfigDict(extra="forbid")
    measurements: list[Measurement] = Field(min_length=1)


def evaluate_measurements(case: Case, inputs: Measurements) -> DecisionRecord:
    """Host fixes the candidate set, model, bounds, weights, constraints, and evidence register."""
    req = case.request.model_copy(deep=True)
    submitted = {(m.option, m.criterion): m.value for m in inputs.measurements}
    required = {(o.name, c.name) for o in req.options for c in req.criteria}
    if set(submitted) != required or len(inputs.measurements) != len(required):
        raise ValueError(
            "Send one measurement per configured option and criterion. Use null if missing."
        )
    for opt in req.options:
        opt.values = [
            OptionValue(criterion_name=c.name, value=submitted[opt.name, c.name])
            for c in req.criteria
        ]
    return govern(req, case.config)


def tool_spec(case: Case) -> dict:
    schema = Measurements.model_json_schema()
    properties = schema["$defs"]["Measurement"]["properties"]
    properties["option"]["enum"] = [o.name for o in case.request.options]
    properties["criterion"]["enum"] = [c.name for c in case.request.criteria]
    return {
        "name": "adi_govern",
        "description": (
            "Submit one measured value for each option and criterion. Use null for unknowns. "
            "Only recommend a non-null best_option. Report gaps and request human review when indicated."
        ),
        "inputSchema": schema,
    }


def call_governed_tool(case: Case, arguments: dict) -> dict:
    return evaluate_measurements(case, Measurements.model_validate(arguments)).public_result()
