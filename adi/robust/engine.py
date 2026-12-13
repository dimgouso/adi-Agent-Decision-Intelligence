"""Exact finite minimax regret with rectangular measurement intervals."""

import numpy as np

from adi.robust.models import Plan, Query, Result

EPS = 1e-12


def _losses(lower, upper):
    """Maximum attainable opportunity loss per world, profile and alternative.

    Compare against a different option. An alternative cannot simultaneously
    realize both its own upper and lower utility.
    """
    loss = np.zeros_like(lower)
    witness = np.broadcast_to(np.arange(lower.shape[-1]), lower.shape).copy()
    for j in range(lower.shape[-1]):
        gap = upper[:, :, j, None] - lower
        gap[:, :, j] = 0
        better = gap > loss
        witness[better] = j
        np.maximum(loss, gap, out=loss)
    return loss, witness


def _question(weights, keys, losses, expected, prior):
    # For every distinct binary split, minimize residual worst-case regret.
    # Prefix/suffix maxima let us score all splits without resolving the problem.
    best = None
    for j, key in enumerate(keys):
        order = np.argsort(weights[:, j], kind="stable")
        x = weights[order, j]
        y = losses[order]
        left = np.minimum.reduce(np.maximum.accumulate(y, axis=0), axis=1)
        right = np.minimum.reduce(np.maximum.accumulate(y[::-1], axis=0), axis=1)[::-1]
        if expected is not None:
            prefix = np.cumsum((expected * prior[:, None])[order], axis=0)
            total = prefix[-1]
        for i in np.flatnonzero(np.diff(x) > EPS):
            residual = float(max(left[i], right[i + 1]))
            gain = None
            if expected is not None:
                gain = max(0.0, float(prefix[i].max() + (total - prefix[i]).max() - total.max()))
            threshold = float((x[i] + x[i + 1]) / 2)
            rank = (round(residual, 12), -round(gain or 0, 12), key, threshold)
            if best is None or rank < best[0]:
                best = (
                    rank,
                    Query(
                        criterion=key, threshold=threshold, worst_after=residual, expected_gain=gain
                    ),
                )
    return best[1] if best else None


def analyze(plan: Plan) -> Result:
    """Host-side diagnostics. For agent release use guarded(), which also checks evidence."""
    plan = Plan.model_validate(plan.model_dump())
    worlds, profiles, keys = map(sorted, (plan.worlds, plan.profiles, plan.curves))
    names = sorted(plan.worlds[worlds[0]].values)
    gaps = []
    excluded = set()
    bounds = np.zeros((len(worlds), len(names), len(keys), 2))
    for w, world in enumerate(worlds):
        for i, name in enumerate(names):
            for j, key in enumerate(keys):
                v = plan.worlds[world].values[name][key]
                if v is None:
                    gaps.append(f"{world}/{name}/{key}")
                    continue
                a, b = v if isinstance(v, tuple) else (v, v)
                lo, hi = plan.limits.get(key, (None, None))
                if (lo is not None and a < lo) or (hi is not None and b > hi):
                    excluded.add(name)
                x, u = zip(*plan.curves[key], strict=True)
                bounds[w, i, j] = sorted(np.interp([a, b], x, u))
    if gaps:
        return Result(action="VERIFY", reason="Missing measurements", gaps=gaps)
    if len(excluded) == len(names):
        return Result(
            action="ABSTAIN", reason="No option meets every hard limit", infeasible=sorted(excluded)
        )
    bounds = bounds[:, [n not in excluded for n in names]]
    names = [n for n in names if n not in excluded]
    weights = np.array([[plan.profiles[p].weights[k] for k in keys] for p in profiles])
    pw = np.array([plan.worlds[w].probability for w in worlds])
    pp = np.array([plan.profiles[p].probability for p in profiles])
    low, high = bounds[..., 0], bounds[..., 1]
    # Only use positive-weight dimensions. A dominates B if A's worst inputs
    # weakly beat B's best throughout, with a strict advantage somewhere.
    active = weights.max(axis=0) > 0
    dominated = {}
    for i, name in enumerate(names):
        delta = (low - high[:, i : i + 1, :])[:, :, active]
        mask = (delta >= 0).all(axis=(0, 2)) & (delta > 0).any(axis=(0, 2))
        if mask.any():
            dominated[name] = [names[j] for j in np.flatnonzero(mask)]
    lower = np.einsum("wnk,pk->wpn", low, weights)
    upper = np.einsum("wnk,pk->wpn", high, weights)
    loss, rival = _losses(lower, upper)
    regret = loss.max(axis=(0, 1))
    candidates = [i for i, n in enumerate(names) if n not in dominated]
    minimum = float(min(regret[candidates]))
    leaders = [names[i] for i in candidates if regret[i] <= minimum + EPS]
    witnesses = {}
    for i, n in enumerate(names):
        w, p = np.unravel_index(loss[:, :, i].argmax(), loss.shape[:2])
        witnesses[n] = (worlds[w], profiles[p], names[rival[w, p, i]])
    expected = eu = evpi = None
    if np.array_equal(low, high):
        expected = np.einsum("w,wpn->pn", pw, lower)
        eu = pp @ expected
        informed = np.einsum("p,wpn->wn", pp, lower).max(axis=1)
        evpi = max(0.0, float(pw @ informed - eu.max()))
    query = _question(weights, keys, loss.max(axis=0), expected, pp)
    after = float(loss.max(axis=1).min(axis=1).max())
    details = {
        "regret": dict(zip(names, regret.tolist(), strict=True)),
        "witnesses": witnesses,
        "dominated_by": dominated,
        "infeasible": sorted(excluded),
        "world_worst_after": after,
        "world_evpi": evpi,
        "expected_utility": None if eu is None else dict(zip(names, eu.tolist(), strict=True)),
    }
    if len(leaders) == 1 and minimum <= plan.regret_budget + EPS:
        return Result(
            action="DECIDE",
            reason="Unique minimax choice within budget",
            best_option=leaders[0],
            **details,
        )
    ask = minimum - query.worst_after - plan.question_cost if query else 0
    verify = minimum - after - plan.verification_cost
    if ask > EPS and ask >= verify:
        return Result(action="ASK", reason="Clarify criterion weight", query=query, **details)
    if verify > EPS:
        return Result(action="VERIFY", reason="Identify the joint scenario", **details)
    if not np.array_equal(low, high) and minimum > plan.regret_budget + EPS:
        return Result(action="VERIFY", reason="Narrow the measurement intervals", **details)
    return Result(
        action="ABSTAIN",
        reason="Unresolved tie"
        if len(leaders) > 1
        else "No cost-effective one-step reduction in worst-case regret",
        **details,
    )
