"""Agent release requires both robust utility analysis and a verified operating case."""

import hashlib
import json

from adi.governance import Case, govern
from adi.robust.engine import analyze
from adi.robust.models import Plan


def guarded(plan: Plan, case: Case, *, baseline: str) -> dict:
    """Cross-check a host's stress plan against the governed operating point.

    Additional worlds are host assumptions. Require hard thresholds on the
    selected option throughout and agreement with the governed release.
    """
    plan = Plan.model_validate(plan.model_dump())
    payload = json.dumps([baseline, plan.model_dump(mode="json")], sort_keys=True, allow_nan=False)
    plan_digest = hashlib.sha256(payload.encode()).hexdigest()
    result = analyze(plan)
    record = govern(case.request, case.config)
    req = record.case.request
    if baseline not in plan.worlds or set(plan.curves) != {c.name for c in req.criteria}:
        raise ValueError("Baseline or criteria mismatch")
    rows = plan.worlds[baseline].values
    if set(rows) != {o.name for o in req.options}:
        raise ValueError("Alternative mismatch")
    for option in req.options:
        for k, v in rows[option.name].items():
            value = option.get_value(k)
            if value is None or v is None:
                continue
            lo, hi = v if isinstance(v, tuple) else (v, v)
            if not lo <= value <= hi:
                raise ValueError("The baseline must contain the submitted measurements")

    def hold(action, reason):
        return {
            "action": action,
            "reason": reason,
            "best_option": None,
            "plan_digest": plan_digest,
            "case_digest": record.digest,
        }

    if record.report.status == "request_evidence" or any(
        c.status != "supported" for c in record.report.checks
    ):
        return hold("VERIFY", "Check the evidence register")
    if record.report.status == "infeasible":
        return hold("ABSTAIN", "No eligible option")
    if result.action in ("ASK", "VERIFY"):
        reply = hold(result.action, result.reason)
        if result.query:
            reply["query"] = result.query.model_dump()
        return reply
    if (
        record.report.status != "recommended"
        or result.best_option is None
        or result.best_option != record.report.best_option
    ):
        return hold("ABSTAIN", "Require a matching governed recommendation")
    name = result.best_option
    for limit in req.constraints:
        if not limit.hard or limit.option_name not in (None, name):
            continue
        if limit.constraint_type not in ("min_value", "max_value"):
            continue
        for world in plan.worlds.values():
            v = world.values[name][limit.criterion_name]
            lo, hi = v if isinstance(v, tuple) else (v, v)
            if (limit.constraint_type == "min_value" and lo < limit.threshold) or (
                limit.constraint_type == "max_value" and hi > limit.threshold
            ):
                return hold("ABSTAIN", "A scenario violates a hard threshold")
    return {
        "action": "DECIDE",
        "best_option": name,
        "worst_regret": result.regret[name],
        "plan_digest": plan_digest,
        "case_digest": record.digest,
        "reason": result.reason,
    }
