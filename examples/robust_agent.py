"""Start with uvicorn examples.robust_agent:app. All inputs are synthetic."""

from pathlib import Path

from adi.governance import Case, Observation
from adi.interfaces.api import create_robust_app
from adi.robust import Plan

case = Case.model_validate_json(Path(__file__).with_name("governed.json").read_bytes())
case.request.weight_sampling = None
case.config.observations.append(
    Observation(
        option="Atlas",
        criterion="quality",
        source="qa",
        revision="1",
        origin="lab",
        value=96,
        quality=0.9,
    )
)
plan = Plan(
    curves={"quality": [(60, 0), (100, 1)], "cost": [(80, 1), (120, 0), (150, 0)]},
    limits={"cost": (None, 120)},
    worlds={
        "current": dict(
            probability=1,
            values={
                o.name: {v.criterion_name: v.value for v in o.values} for o in case.request.options
            },
        )
    },
    profiles={
        "quality": dict(weights=dict(quality=0.8, cost=0.2), probability=0.5),
        "cost": dict(weights=dict(quality=0.2, cost=0.8), probability=0.5),
    },
    regret_budget=0.05,
)
app = create_robust_app(plan, case, baseline="current")
