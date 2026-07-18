"""Greedy budget allocation (Section 5.2, Equation 2).

B_i = floor(B * w_i / sum_j w_j), with w_i = |nf[A_i]| / cost(f_{A_i}).
Rounding remainders are distributed by largest fractional remainder. Allocation
is observable (inputs are the just-computed probe sizes and static costs),
anytime, and deterministic given the probe-query results.
"""

from __future__ import annotations


def allocate_budget(sizes: dict[str, int], costs: dict[str, float], B: int) -> dict[str, int]:
    weights = {
        a: (sizes[a] / costs[a]) if sizes[a] > 0 else 0.0
        for a in sizes
    }
    total_w = sum(weights.values())
    if total_w <= 0 or B <= 0:
        return {a: 0 for a in sizes}

    raw = {a: B * weights[a] / total_w for a in sizes}
    floors = {a: int(raw[a]) for a in sizes}
    # cap each B_i at |nf[A_i]| (cannot enrich more cells than exist)
    floors = {a: min(floors[a], sizes[a]) for a in sizes}

    used = sum(floors.values())
    remaining = B - used
    if remaining <= 0:
        return floors

    # distribute remaining by largest fractional remainder, respecting caps
    remainders = sorted(
        sizes.keys(),
        key=lambda a: (raw[a] - int(raw[a])),
        reverse=True,
    )
    i = 0
    guard = 0
    while remaining > 0 and guard < 10 * (len(sizes) + 1):
        a = remainders[i % len(remainders)]
        if floors[a] < sizes[a]:
            floors[a] += 1
            remaining -= 1
        i += 1
        guard += 1
    return floors


def allocate_round_robin(sizes: dict[str, int], costs: dict[str, float], B: int) -> dict[str, int]:
    """Cost-blind round-robin baseline: split the budget B equally across the
    attributes that still have pending cells, ignoring value-per-cost. Used to
    show the greedy allocation (Equation 2) converges in fewer iterations / at
    lower total cost when attributes differ sharply in cost and selectivity."""
    out = {a: 0 for a in sizes}
    pending = [a for a in sizes if sizes[a] > 0]
    if not pending or B <= 0:
        return out
    target = min(B, sum(sizes[a] for a in pending))  # total we can place
    i = 0
    given = 0
    while given < target:
        a = pending[i % len(pending)]
        if out[a] < sizes[a]:
            out[a] += 1
            given += 1
        i += 1
    return out
