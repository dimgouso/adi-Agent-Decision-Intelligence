"""Compare claims against the caller's independent, versioned register."""

from collections import defaultdict
from fractions import Fraction
from statistics import mean

from adi.governance.lineage import group_origins
from adi.governance.models import Case, EvidenceCheck, Observation
from adi.schemas.decision_request import ConstraintType, DecisionRequest, EvidenceItem


def assess(case: Case) -> tuple[DecisionRequest, list[EvidenceCheck]]:
    """Replace self-assigned confidence with quality derived from matching origins."""
    req = case.request.model_copy(deep=True)
    policy = case.config.policy
    lineage = case.config.lineage
    roots = lineage.roots() if lineage else {}
    register = defaultdict(list)
    for record in case.config.observations:
        register[record.option, record.criterion].append(record)
    checks = []
    for option in req.options:
        values = {v.criterion_name: v for v in option.values}
        for c in req.criteria:
            limits = [
                constraint
                for constraint in req.constraints
                if constraint.hard
                and constraint.criterion_name == c.name
                and constraint.option_name in (None, option.name)
                and constraint.constraint_type
                in (ConstraintType.MIN_VALUE, ConstraintType.MAX_VALUE)
            ]
            critical = (
                c.name in policy.critical_criteria
                or bool(limits)
                or c.name in policy.required_origins
            )
            required = max(policy.min_origins, policy.required_origins.get(c.name, 1))
            cell = values.get(c.name)
            value = cell.value if cell else None
            records = register[option.name, c.name]
            origins = {row.origin for row in records}
            independence = None
            if lineage:
                groups, independence = group_origins(
                    origins, roots, lineage.claim_origins.get(c.name)
                )
            else:
                groups = {origin: origin for origin in origins}
            supports: dict[str, float] = {}
            excluded_conflict = False
            conflicts = set()
            matches: list[Observation] = []
            for row in records:
                if value is None:
                    continue
                # Even a tiny discrepancy can cross a mandatory boundary.
                crossed = any(
                    ((value >= limit.threshold) != (row.value >= limit.threshold))
                    if limit.constraint_type == ConstraintType.MIN_VALUE
                    else ((value <= limit.threshold) != (row.value <= limit.threshold))
                    for limit in limits
                )
                agrees = not crossed and abs(row.value - value) <= policy.tolerances.get(c.name, 0)
                group = groups.get(row.origin)
                if group is None:
                    # An excluded origin cannot corroborate, but disagreement still blocks.
                    excluded_conflict |= not agrees
                elif agrees:
                    supports[group] = min(row.quality, supports.get(group, 1.0))
                    matches.append(row)
                else:
                    conflicts.add(group)
            if independence:
                independence.excluded_conflict = excluded_conflict
            for group in conflicts:
                supports.pop(group, None)
            n = len(supports)
            quality = mean(supports.values()) if n else 0.0
            agreement = n / (n + len(conflicts)) if n or conflicts else None
            if value is None:
                status = "missing"
            elif conflicts or excluded_conflict:
                status = "conflict"
            elif n < required:
                status = "unsupported"
            elif quality < policy.min_quality:
                status = "weak"
            else:
                status = "supported"
            if cell:
                cell.confidence = quality
                cell.evidence = [
                    EvidenceItem(source=r.source, quality=r.quality)
                    for r in matches
                    if groups[r.origin] in supports
                ]
            checks.append(
                EvidenceCheck(
                    option=option.name,
                    criterion=c.name,
                    status=status,
                    critical=critical,
                    sources=[(r.source, r.revision) for r in records],
                    independence=independence,
                    supporting_origins=n,
                    required_origins=required,
                    quality=quality,
                    agreement=agreement,
                )
            )
    return req, checks


def check_totals(request: DecisionRequest, expected_totals: dict[str, float]) -> list[str]:
    """Reconcile complete raw columns, including excluded rows, with trusted totals."""
    gaps = []
    for criterion, expected in expected_totals.items():
        values = [o.get_value(criterion) for o in request.options]
        if None in values:
            gaps.append(f"{criterion}: incomplete total")
        # Use decimal representations of validated inputs, without a rounding allowance.
        elif sum(Fraction(str(v)) for v in values) != Fraction(str(expected)):
            gaps.append(f"{criterion}: total differs from policy")
    return gaps
