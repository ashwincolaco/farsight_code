"""Budget allocation (Section 5.2).

An allocator is called once per loop iteration as ``allocator(sizes, costs, B)``
with the just-computed probe sizes |nf[A_i]| and the static costs cost(f_{A_i}),
and returns the cells to enrich per attribute. All allocators here read only
those inputs (and, for rate rank, their own past calls); none can change the
answer, only how many cells the loop buys.

  RateRankAllocator      rate rank, the default (a fresh instance per run).
  RateRankPerCostAllocator  rate rank ranked by release rate per unit cost.
  allocate_budget        proportional, Equation 1: B_i proportional to
                         |nf[A_i]| / cost(f_{A_i}).
  allocate_round_robin   cost-blind even split, for comparison.
"""

from __future__ import annotations


class RateRankAllocator:
    """Rate rank: each batch goes to the attribute with the highest observed
    release rate.

    The release rate of A is the drop in the OTHER attributes' probe sizes per
    cell enriched on A, computed from consecutive probe sizes and this
    allocator's own past allocations; nothing is estimated. After an iteration
    that enriched cells on attributes E, attribute j's drop beyond the cells
    enriched on j itself, max(0, drop_j - own_j), is credited evenly to the
    attributes of E other than j, and each A in E gets rate(A) = credit(A) /
    cells enriched on A. A rate is kept until A is enriched again.

    Iteration 1 (nothing observed) splits B evenly over the pending attributes
    in name order, the remainder to the first ones; afterwards the whole batch
    goes to the pending attribute with the highest known rate, ties broken by
    the smaller probe and then by name; if no pending attribute has a known
    rate, the batch is split evenly again.

    Stateful: ``run_farsight`` creates a fresh instance per run when no
    allocator is given. Ported from ``RateRank`` in
    experiments/studies/adaptive_alloc.py and checked to reproduce it."""

    def __init__(self):
        self.rates: dict[str, float] = {}
        self._prev_sizes = None
        self._prev_alloc = None

    def __call__(self, sizes: dict[str, int], costs: dict[str, float],
                 B: int) -> dict[str, int]:
        self._observe(sizes)
        out = self._decide(sizes, costs, B)
        self._prev_sizes = dict(sizes)
        self._prev_alloc = dict(out)
        return out

    def _observe(self, sizes):
        if self._prev_sizes is None:
            return
        # the loop enriches min(b_i, |nf_i|) cells on each attribute
        eff = {a: min(self._prev_alloc.get(a, 0), self._prev_sizes.get(a, 0))
               for a in sizes}
        enriched = [a for a, n in eff.items() if n > 0]
        if not enriched:
            return
        drops = {a: self._prev_sizes.get(a, 0) - sizes.get(a, 0) for a in sizes}
        credit = {a: 0.0 for a in enriched}
        for j in sizes:
            extra = max(0.0, drops[j] - eff.get(j, 0))
            others = [a for a in enriched if a != j]
            if extra > 0 and others:
                for a in others:
                    credit[a] += extra / len(others)
        for a in enriched:
            self.rates[a] = credit[a] / eff[a]

    def _score(self, a, costs):
        return self.rates[a]

    def _first_split(self, pending, costs, B, out):
        k = len(pending)
        base, rem = B // k, B % k
        for i, a in enumerate(sorted(pending)):
            out[a] = min(base + (1 if i < rem else 0), pending[a])
        return out

    def _decide(self, sizes, costs, B):
        out = {a: 0 for a in sizes}
        pending = {a: n for a, n in sizes.items() if n > 0}
        if not pending or B <= 0:
            return out
        known = [a for a in sorted(pending) if a in self.rates]
        if not known:
            return self._first_split(pending, costs, B, out)
        winner = min(known, key=lambda a: (-self._score(a, costs), pending[a], a))
        out[winner] = min(B, pending[winner])
        return out


class RateRankPerCostAllocator(RateRankAllocator):
    """Rate rank ranked by observed release rate PER UNIT COST, rate(A) /
    cost(f_A): the observed form of Equation 1's value per cost. Same rates and
    tie-breaks as ``RateRankAllocator``; with nothing observed the batch is
    split in proportion to 1 / cost (largest remainder, capped at each
    attribute's pending count, ties by name). Under unit costs it is rate rank.
    Ported from ``RateRankPerCost`` in experiments/studies/alloc_followup.py."""

    def _score(self, a, costs):
        return self.rates[a] / costs[a]

    def _first_split(self, pending, costs, B, out):
        w = {a: 1.0 / costs[a] for a in pending}
        tot = sum(w.values())
        raw = {a: B * w[a] / tot for a in pending}
        for a in pending:
            out[a] = min(int(raw[a]), pending[a])
        remaining = B - sum(out.values())
        order = sorted(pending, key=lambda a: (-(raw[a] - int(raw[a])), a))
        i = guard = 0
        while remaining > 0 and guard < 10 * (len(pending) + 1):
            a = order[i % len(order)]
            if out[a] < pending[a]:
                out[a] += 1
                remaining -= 1
            i += 1
            guard += 1
        return out


def allocate_budget(sizes: dict[str, int], costs: dict[str, float], B: int) -> dict[str, int]:
    """Proportional allocation, Equation 1.

    B_i = floor(B * w_i / sum_j w_j), with w_i = |nf[A_i]| / cost(f_{A_i}).
    Rounding remainders are distributed by largest fractional remainder."""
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
