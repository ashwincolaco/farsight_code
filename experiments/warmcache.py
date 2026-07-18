"""Warm-cache (partially materialized) sweep.

Pre-materialize a fraction ``p`` of virtual cells before each query runs, then
record enrichment calls for Offline / Naive / OperatorPipeline / Farsight. The
Phase I witness checks (DISTINCT in-witness, HAVING witness, Top-K threshold)
need materialized witnesses to prune, so Farsight's savings over Naive should
GROW as p rises. Results -> results/warmcache.json; figure built by figures.py.
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from farsight import (
    EnrichmentCounter,
    Engine,
    run_farsight,
    run_naive,
    run_offline,
    run_operator_pipeline,
)
from farsight.database import create_schema, load_rows, seed_cache
from experiments.workload import (
    distinct_query,
    generate_data,
    having_query,
    make_schema,
    selection_query,
    topk_query,
)

RESULTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

P_VALUES = (0.0, 0.25, 0.5, 0.75, 0.9)

# Phase-I-driven query classes (their pruning depends on materialized witnesses).
QUERY_BUILDERS = {
    "Selection": selection_query,
    "Group-By/Having": having_query,
    "Top-K": topk_query,
    "Distinct": distinct_query,
}

STRATEGIES = [
    ("Offline", run_offline),
    ("Naive", run_naive),
    ("OperatorPipeline", run_operator_pipeline),
    ("Farsight", run_farsight),
]


def _load(engine, schema, orders, lineitems):
    create_schema(engine, schema, text_virtual={("PRODUCTS", "DEFECT_LEVEL")})
    load_rows(engine, schema.relation("PRODUCTS"), orders)
    load_rows(engine, schema.relation("REVIEWS"), lineitems)


def run(n_orders: int = 400, backend=None, seed: int = 7):
    counter = EnrichmentCounter()
    schema = make_schema(counter)
    orders, lineitems = generate_data(n_products=n_orders, seed=seed)

    rows = []
    for qname, builder in QUERY_BUILDERS.items():
        query = builder()
        for p in P_VALUES:
            res = {}
            for sname, fn in STRATEGIES:
                eng = Engine(backend)
                _load(eng, schema, orders, lineitems)
                seed_cache(eng, schema, p, seed=seed)
                res[sname] = fn(eng, query, schema, counter)
                eng.close()
            # exactness check at every p
            assert all(res[s].answer == res["Offline"].answer for s in res), \
                (qname, p, {s: len(res[s].answer) for s in res})
            naive = res["Naive"].enrich_count
            fars = res["Farsight"].enrich_count
            rows.append({
                "query": qname,
                "p": p,
                "offline": res["Offline"].enrich_count,
                "naive": naive,
                "operator": res["OperatorPipeline"].enrich_count,
                "farsight": fars,
                # fraction of Naive's calls Farsight avoids
                "savings_vs_naive": (1.0 - fars / naive) if naive else 0.0,
            })
    backend_used = Engine(backend).backend
    return rows, backend_used


def main():
    rows, backend_used = run()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "warmcache.json")
    with open(path, "w") as f:
        json.dump({"backend": backend_used, "p_values": list(P_VALUES),
                   "rows": rows}, f, indent=2)

    print(f"backend: {backend_used}")
    print(f"{'query':<18}{'p':>5}{'naive':>8}{'oper':>7}{'fars':>7}{'save%':>8}")
    for r in rows:
        print(f"{r['query']:<18}{r['p']:>5}{r['naive']:>8}{r['operator']:>7}"
              f"{r['farsight']:>7}{100 * r['savings_vs_naive']:>7.1f}%")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
