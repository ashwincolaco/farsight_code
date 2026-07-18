"""Join-selectivity scaling study (experiments section).

On the defect+complaint join query we vary the real predicate's selectivity (the
PRODUCTS.PRICE threshold) and measure enrichment calls for Naive /
OperatorPipeline / Farsight. As the real predicate gets more selective (fewer
orders survive), Farsight's join closure prunes more REVIEWS NEGATIVITY cells, so its
savings grow; Naive is flat (it ignores the join structure). Results ->
results/scaling.json; figure built by figures.py.

Dataset: TPC-H (DuckDB dbgen) when available, else the synthetic generator.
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
    run_farsight,
    run_naive,
    run_offline,
    run_operator_pipeline,
)
from farsight.database import create_schema, load_rows
from experiments.workload import generate_data, generate_tpch_data, make_schema

RESULTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

# Target order-selectivities (fraction of orders surviving the real predicate);
# the TOTALPRICE threshold for each is read off the data so the sweep is real on
# whichever dataset is used (TPC-H prices reach ~370k; synthetic ~12k).
TARGET_SELECTIVITIES = (1.0, 0.75, 0.5, 0.25, 0.1, 0.02)

STRATEGIES = [
    ("Naive", run_naive),
    ("OperatorPipeline", run_operator_pipeline),
    ("Farsight", run_farsight),
]


def _join_query(threshold: float) -> Query:
    return Query(
        name="defect_complaint_join",
        relations=("REVIEWS", "PRODUCTS"),
        joins=(JoinEdge("REVIEWS", "PID", "PRODUCTS", "PID"),),
        predicates=(
            Predicate("REVIEWS", "NEGATIVITY", ">", 0.8, is_virtual=True),
            Predicate("PRODUCTS", "DEFECT_LEVEL", "=", "High", is_virtual=True),
            Predicate("PRODUCTS", "PRICE", ">", threshold, is_virtual=False),
        ),
        select="REVIEWS.RID, REVIEWS.NEGATIVITY, PRODUCTS.PID, PRODUCTS.DEFECT_LEVEL",
    )


def _load(engine, schema, orders, lineitems):
    create_schema(engine, schema, text_virtual={("PRODUCTS", "DEFECT_LEVEL")})
    load_rows(engine, schema.relation("PRODUCTS"), orders)
    load_rows(engine, schema.relation("REVIEWS"), lineitems)


def _data(n_orders, seed):
    try:
        return generate_tpch_data(n_products=n_orders), "tpch"
    except Exception:
        return generate_data(n_products=n_orders, seed=seed), "synthetic"


def _threshold_for_selectivity(prices: list[float], target: float) -> float:
    """A TOTALPRICE threshold under which ``target`` fraction of orders survive
    (price > threshold). Read off the sorted prices so the sweep is real on any
    dataset."""
    if target >= 1.0:
        return min(prices) - 1
    s = sorted(prices)
    idx = int(round((1.0 - target) * (len(s) - 1)))
    return s[idx]


def run(n_orders: int = 1000, backend=None, seed: int = 7):
    counter = EnrichmentCounter()
    schema = make_schema(counter)
    (orders, lineitems), dataset = _data(n_orders, seed)
    n_ord = len(orders)
    prices = [o["PRICE"] for o in orders]

    rows = []
    for target in TARGET_SELECTIVITIES:
        thr = _threshold_for_selectivity(prices, target)
        query = _join_query(thr)
        res = {}
        for sname, fn in STRATEGIES:
            eng = Engine(backend)
            _load(eng, schema, orders, lineitems)
            res[sname] = fn(eng, query, schema, counter)
            eng.close()
        # ground truth + exactness via Offline
        eng = Engine(backend)
        _load(eng, schema, orders, lineitems)
        off = run_offline(eng, query, schema, counter)
        eng.close()
        assert all(res[s].answer == off.answer for s in res), thr
        # measured selectivity = fraction of orders passing the real predicate
        surviving = sum(1 for o in orders if o["PRICE"] > thr)
        naive = res["Naive"].enrich_count
        fars = res["Farsight"].enrich_count
        rows.append({
            "threshold": thr,
            "order_selectivity": surviving / n_ord,
            "naive": naive,
            "operator": res["OperatorPipeline"].enrich_count,
            "farsight": fars,
            "savings_vs_naive": (1.0 - fars / naive) if naive else 0.0,
        })
    backend_used = Engine(backend).backend
    return rows, backend_used, dataset


def main():
    rows, backend_used, dataset = run()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "scaling.json")
    with open(path, "w") as f:
        json.dump({"backend": backend_used, "dataset": dataset, "rows": rows},
                  f, indent=2)

    print(f"backend: {backend_used}  dataset: {dataset}")
    print(f"{'thresh':>8}{'order_sel':>11}{'naive':>8}{'oper':>7}{'fars':>7}{'save%':>8}")
    for r in rows:
        print(f"{r['threshold']:>8}{r['order_selectivity']:>11.3f}{r['naive']:>8}"
              f"{r['operator']:>7}{r['farsight']:>7}"
              f"{100 * r['savings_vs_naive']:>7.1f}%")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
