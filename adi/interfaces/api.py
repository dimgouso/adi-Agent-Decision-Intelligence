"""ADI FastAPI REST API."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, StrictBool

from adi import __version__
from adi.governance import Case
from adi.interfaces.governed import Measurements
from adi.robust import Plan, Query, answer, guarded
from adi.schemas.decision_output import DecisionOutput
from adi.schemas.decision_request import DecisionRequest

app = FastAPI(
    title="ADI — Agent Decision Intelligence",
    description="Structured decision making with policy, explainability, and confidence.",
    version=__version__,
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "adi"}


@app.post("/decide", response_model=DecisionOutput)
def decide_endpoint(request: DecisionRequest) -> DecisionOutput:
    """Run the ADI decision pipeline on the provided DecisionRequest."""
    from adi.core.decision_engine import decide

    try:
        return decide(request)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.get("/policies")
def list_policies() -> dict:
    """List all available policies with their parameters."""
    from adi.core.policy import get_default_registry

    registry = get_default_registry()
    result = {}
    for name in registry.list_available():
        policy = registry.get(name)
        result[name] = policy.to_audit_dict()
    return {"policies": result}


@app.get("/policies/{policy_name}")
def get_policy(policy_name: str) -> dict:
    """Get parameters for a specific policy."""
    from adi.core.policy import get_default_registry

    registry = get_default_registry()
    try:
        policy = registry.get(policy_name)
        return policy.to_audit_dict()
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


def create_governed_app(case: Case, *, records: Path | None = None) -> FastAPI:
    """Standalone app. No ungoverned ranking or review endpoints."""
    from adi.interfaces.governed import evaluate_measurements

    governed = FastAPI(title="ADI Governance", version=app.version)
    trusted = case.model_copy(deep=True)

    @governed.post("/govern")
    def assess(inputs: Measurements) -> dict:
        try:
            record = evaluate_measurements(trusted, inputs)
            if records:
                record.save(records / (record.digest + ".json"))
            return record.public_result()
        except OSError as exc:
            raise HTTPException(status_code=500, detail="Unable to preserve record") from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return governed


class Answers(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answers: list[StrictBool]


def create_robust_app(plan: Plan, case: Case, *, baseline: str) -> FastAPI:
    """Stateless host-pinned endpoint. Replay the ordered binary answers on each request."""
    service = FastAPI(title="ADI Robust", version=app.version)
    trusted = plan.model_copy(deep=True)
    evidence = case.model_copy(deep=True)
    guarded(trusted, evidence, baseline=baseline)

    @service.post("/robust")
    def assess(inputs: Answers) -> dict:
        current = trusted
        response = guarded(current, evidence, baseline=baseline)
        for choice in inputs.answers:
            if response["action"] != "ASK":
                raise HTTPException(status_code=422, detail="No outstanding preference question")
            current = answer(current, Query.model_validate(response["query"]), at_least=choice)
            response = guarded(current, evidence, baseline=baseline)
        return response

    return service
