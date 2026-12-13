"""Conservative dependence groups for the observations of one measurement."""

from collections import defaultdict

from adi.governance.models import IndependenceCheck


def group_origins(
    origins: set[str], roots: dict[str, frozenset[str]], claim: str | None
) -> tuple[dict[str, str], IndependenceCheck]:
    """Map each eligible origin to its group's canonical member.

    Traverse the bipartite graph of observed origins and primary roots. A composite
    observation can join two otherwise disjoint groups, even through several hops.
    Unobserved composites do not link unrelated measurements.
    """
    by_root = defaultdict(set)
    remaining = origins.intersection(roots)
    for origin in remaining:
        for root in roots[origin]:
            by_root[root].add(origin)

    unknown = len(origins) - len(remaining)
    claim_roots = roots[claim] if claim is not None else frozenset()
    eligible = {}
    groups = linked = 0
    while remaining:
        pending = [remaining.pop()]
        members = set()
        shared = False
        while pending:
            current = pending.pop()
            members.add(current)
            for root in roots[current]:
                if root in claim_roots:
                    shared = True
                # Visit each root once, even for many mirrors of the same original.
                for neighbor in by_root.pop(root, ()):
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        pending.append(neighbor)
        groups += 1
        if shared:
            linked += 1
        else:
            eligible.update(dict.fromkeys(members, min(members)))
    return eligible, IndependenceCheck(
        distinct_origins=len(origins),
        unknown_origins=unknown,
        lineage_groups=groups,
        claim_checked=claim is not None,
        claim_linked_groups=linked,
    )
