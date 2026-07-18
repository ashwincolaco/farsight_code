"""Budget-allocation experiment (Section 5.2, Equation 2): greedy vs round-robin.

A query references two virtual attributes of very different cost and necessity-
set size:
  CHEAP  (cost 0.5) on a large relation, almost every cell necessary,
  PRICEY (cost 8.0) on a small relation, few cells necessary.

We compare greedy allocation (B_i proportional to |nf[A_i]| / cost(f_i),
Equation 2) against cost-blind round-robin on two metrics:

  1. iterations-to-converge and TOTAL COST at full (exact) convergence;
  2. an anytime view: answer rows recovered after each unit of cost spent.

Honest result (see report): on (1) the two TIE. Exactness forces both allocators
to enrich the identical necessary set, so total cost is invariant, and the
iteration count is dominated by the bottleneck (CHEAP) set divided by the budget.
On (2) the anytime curves CROSS and neither dominates: round-robin enriches both
join sides from the start and so recovers the first few answer rows earlier, but
greedy drains the cheap high-yield CHEAP set first and then, once it turns to
PRICEY, unlocks the bulk of the join answer at much lower cost (steeper curve).
Both reach the full answer at the same total cost. We report this crossover
plainly rather than overclaim a uniform greedy (or round-robin) win.

Results -> results/allocation.json.
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from farsight import (
    EnrichmentCounter,
    Engine,
    JoinEdge,
    Predicate,
    Query,
    Relation,
    Schema,
    VirtualAttribute,
    run_farsight,
)
from farsight.allocate import allocate_budget, allocate_round_robin
from farsight.database import create_schema, load_rows
from farsight.sqlsynth import synthesize_probe
from farsight.strategies import _enrich_cell, _run_final

RESULTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

CHEAP_COST = 0.5
PRICEY_COST = 8.0
ALLOCATORS = [("greedy", allocate_budget), ("round_robin", allocate_round_robin)]


def _build(counter: EnrichmentCounter, n_big=600, n_small=60):
    def cheap_fn(r):
        counter.record("CHEAP"); return float((r["BKEY"] * 7) % 100) / 100.0

    def pricey_fn(r):
        counter.record("PRICEY"); return float((r["SKEY"] * 13) % 100) / 100.0

    cheap = VirtualAttribute("CHEAP", "BIG", cheap_fn, cost=CHEAP_COST,
                             domain_min=0.0, domain_max=1.0)
    pricey = VirtualAttribute("PRICEY", "SMALL", pricey_fn, cost=PRICEY_COST,
                              domain_min=0.0, domain_max=1.0)
    big = Relation("BIG", "BKEY", ("BKEY", "GID"), (cheap,))
    small = Relation("SMALL", "SKEY", ("SKEY", "GID"), (pricey,))
    schema = Schema((big, small))
    query = Query(
        name="alloc_two_attr",
        relations=("BIG", "SMALL"),
        joins=(JoinEdge("BIG", "GID", "SMALL", "GID"),),
        predicates=(
            Predicate("BIG", "CHEAP", ">", 0.1, is_virtual=True),
            Predicate("SMALL", "PRICEY", ">", 0.1, is_virtual=True),
        ),
        select="BIG.BKEY, SMALL.SKEY",
    )
    big_rows = [{"BKEY": i, "GID": i % n_small} for i in range(1, n_big + 1)]
    small_rows = [{"SKEY": i, "GID": i % n_small} for i in range(1, n_small + 1)]
    return schema, query, big_rows, small_rows


def _cost_of(counts: dict) -> float:
    cost = {"CHEAP": CHEAP_COST, "PRICEY": PRICEY_COST}
    return sum(n * cost[a] for a, n in counts.items())


def _load(eng, schema, big_rows, small_rows):
    create_schema(eng, schema)
    load_rows(eng, schema.relation("BIG"), big_rows)
    load_rows(eng, schema.relation("SMALL"), small_rows)


def _converge(alloc, batch_size=32, seed=7):
    counter = EnrichmentCounter()
    schema, query, big_rows, small_rows = _build(counter)
    eng = Engine()
    _load(eng, schema, big_rows, small_rows)
    res = run_farsight(eng, query, schema, counter,
                       batch_size=batch_size, seed=seed, allocator=alloc)
    eng.close()
    return {"iterations": res.iterations, "enrich_calls": res.enrich_count,
            "counts": dict(res.counts), "total_cost": round(_cost_of(res.counts), 2),
            "answer_rows": len(res.answer)}


def _anytime(alloc, batch_size=16, seed=7):
    """Answer rows recovered after each unit of cost (the anytime view)."""
    counter = EnrichmentCounter()
    schema, query, big_rows, small_rows = _build(counter)
    attrs = query.referenced_virtual(schema)
    costs = {a.name: a.cost for a in attrs}
    probes = {a.name: synthesize_probe(query, schema, a) for a in attrs}
    eng = Engine()
    _load(eng, schema, big_rows, small_rows)
    spent = 0.0
    trace = []
    while True:
        nf = {a.name: eng.query_one_column(probes[a.name]) for a in attrs}
        sizes = {a.name: len(nf[a.name]) for a in attrs}
        if all(s == 0 for s in sizes.values()):
            break
        a_alloc = alloc(sizes, costs, batch_size)
        for a in attrs:
            for pk in nf[a.name][:a_alloc[a.name]]:
                _enrich_cell(eng, schema.relation(a.relation), a, pk, counter)
                spent += costs[a.name]
        ans, _ = _run_final(eng, query, schema)
        trace.append({"cost": round(spent, 1), "answer_rows": len(ans)})
    eng.close()
    return trace


def run():
    converge = {label: _converge(alloc) for label, alloc in ALLOCATORS}
    anytime = {label: _anytime(alloc) for label, alloc in ALLOCATORS}
    # exactness: both allocators reach the same final answer
    assert (converge["greedy"]["answer_rows"]
            == converge["round_robin"]["answer_rows"])
    return converge, anytime


def main():
    converge, anytime = run()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "allocation.json")
    with open(path, "w") as f:
        json.dump({"converge": converge, "anytime": anytime}, f, indent=2)

    print("Full convergence (exact):")
    print(f"  {'allocator':<14}{'iters':>7}{'calls':>7}{'total_cost':>12}")
    for label in ("greedy", "round_robin"):
        c = converge[label]
        print(f"  {label:<14}{c['iterations']:>7}{c['enrich_calls']:>7}"
              f"{c['total_cost']:>12.1f}")
    print("\nAnytime (answer rows recovered vs cost spent):")
    for label in ("greedy", "round_robin"):
        head = anytime[label][:6]
        print(f"  {label:<12}", [(t["cost"], t["answer_rows"]) for t in head], "...")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
