"""TPC-H size sweep (Appendix B.9), Farsight and Offline only.

Same data, queries, batch size, seed and physical setup as
experiments/studies/tpch.py (whose load_engine, query_configs and
result_record are reused), over the configurations that sweep completed. Per
query: Offline on a fresh engine (the exactness reference), Farsight on a fresh
engine (asserted equal), and Naive as an SQL count: Naive enriches every
missing cell of every referenced attribute, i.e. COUNT(*) of the attribute's
relation on a fresh engine (checked against run_naive on the smallest
configuration). The pipeline column is not rerun.

HAVING runs on DuckDB at both 0.01 sizes (the sqlite HAVING probe is slow).

Run one configuration per process:
    .venv/bin/python experiments/paper/tpch.py --config 0 [--deadline-sec 3000]
Out: results/paper/tpch_<config>.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from farsight import EnrichmentCounter, run_farsight, run_naive, run_offline  # noqa: E402
from experiments.studies.tpch import (  # noqa: E402
    BATCH_SIZE, SEED, load_engine, query_configs, result_record)
from experiments.workload import generate_tpch_data, make_schema  # noqa: E402

OUT_DIR = os.path.join(ROOT, "results", "paper")

CONFIGS = [  # (sf, n_products limit, backend, queries, cheapest first)
    (0.01, 1000, "sqlite", ["distinct", "topk", "selection", "join_sel025", "join"]),
    (0.01, 1000, "duckdb", ["having"]),
    (0.01, None, "sqlite", ["distinct", "topk", "selection", "join_sel025", "join"]),
    (0.01, None, "duckdb", ["having"]),
    (0.03, None, "sqlite", ["distinct", "topk", "selection", "join_sel025", "join"]),
    (0.1, None, "sqlite", ["distinct", "topk", "selection"]),
    (0.3, None, "sqlite", ["distinct", "topk"]),
    (1.0, None, "sqlite", ["distinct"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=int, required=True)
    ap.add_argument("--deadline-sec", type=float, default=3000)
    args = ap.parse_args()
    sf, limit, backend, wanted = CONFIGS[args.config]
    t_start = time.time()
    products, reviews = generate_tpch_data(sf=sf, n_products=limit)
    prod_tuples = [(p["PID"], float(p["PRICE"]), p["BRAND"]) for p in products]
    rev_tuples = [(r["RID"], r["PID"], r["LENGTH"]) for r in reviews]
    prices = [float(p["PRICE"]) for p in products]
    n_prod, n_rev = len(products), len(reviews)
    del products, reviews
    gc.collect()
    print(f"[{args.config}] sf={sf} limit={limit} {backend}: PRODUCTS={n_prod} "
          f"REVIEWS={n_rev} ({time.time() - t_start:.1f}s)", flush=True)

    counter = EnrichmentCounter()
    schema = make_schema(counter)
    out = {"config": args.config, "sf": sf, "n_products_limit": limit, "backend": backend,
           "n_products": n_prod, "n_reviews": n_rev, "batch_size": BATCH_SIZE, "seed": SEED,
           "allocator": "run_farsight default (rate rank)", "rows": [], "skipped": []}
    path = os.path.join(OUT_DIR, f"tpch_{args.config}.json")
    configs = {name: (q, meta) for name, q, meta in query_configs(prices)}
    for name in wanted:
        if time.time() - t_start > args.deadline_sec:
            out["skipped"].append({"query": name, "reason": f"deadline {args.deadline_sec}s"})
            continue
        q, meta = configs[name]
        t0 = time.time()
        e = load_engine(backend, schema, prod_tuples, rev_tuples)
        off = run_offline(e, q, schema, counter)
        e.close()
        gc.collect()
        e = load_engine(backend, schema, prod_tuples, rev_tuples)
        naive_sql = sum(e.query(f"SELECT COUNT(*) FROM {a.relation}")[0][0]
                        for a in q.referenced_virtual(schema))
        far = run_farsight(e, q, schema, counter, batch_size=BATCH_SIZE, seed=SEED)
        e.close()
        gc.collect()
        exact = far.answer == off.answer
        assert exact, f"sf={sf} {name}: Farsight answer != Offline"
        row = {"query": name, "query_name": q.name, "meta": meta,
               "offline_cells": off.enrich_count, "naive_cells_sql": naive_sql,
               "farsight": result_record(far), "answer_rows": len(off.answer),
               "farsight_matches_offline": exact,
               "farsight_over_naive": far.enrich_count / naive_sql if naive_sql else None,
               "seconds": round(time.time() - t0, 1)}
        if args.config == 0:
            e = load_engine(backend, schema, prod_tuples, rev_tuples)
            nai = run_naive(e, q, schema, counter)
            e.close()
            row["naive_cells_run_naive"] = nai.enrich_count
            assert nai.enrich_count == naive_sql, "SQL count != run_naive"
        out["rows"].append(row)
        out["wall_seconds"] = round(time.time() - t_start, 1)
        with open(path, "w") as f:
            json.dump(out, f, indent=1)
        print(f"[{args.config}] {name:12s} farsight={far.enrich_count:7d} "
              f"iters={far.iterations:5d} naive={naive_sql:8d} exact={exact} "
              f"({row['seconds']}s)", flush=True)
    out["wall_seconds"] = round(time.time() - t_start, 1)
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"[{args.config}] done {out['wall_seconds']}s -> {path}", flush=True)


if __name__ == "__main__":
    main()
