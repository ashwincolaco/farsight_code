"""Does the necessary set stay roughly constant as the data grows?

Runs the five workload queries of experiments/workload.py (selection, join,
HAVING, TOP-K, DISTINCT) plus the join at a controlled real-predicate
selectivity of 0.25 (the threshold mechanism of experiments/scaling.py) over
TPC-H (DuckDB dbgen) data at several scale factors, under Naive,
OperatorPipeline and Farsight, with Offline as the exactness oracle.

Reuse: experiments.workload.generate_tpch_data / make_schema / the query
builders; experiments.scaling._join_query and _threshold_for_selectivity;
farsight.database.create_schema; the strategies in farsight.strategies.

Two experiment-local deviations from experiments/run.py, both stated here:
  * rows are bulk-loaded (executemany) instead of one load_rows INSERT per row,
    and a B-tree index is created on each primary key. Neither changes any
    enrichment count or answer; both are needed to reach sf = 1.0 at all.
  * the host engine is sqlite (the harness's second supported backend) rather
    than DuckDB: DuckDB's per-cell UPDATE write-back costs ~1.5 ms regardless of
    index, i.e. ~670 cells/s, which makes Offline at sf >= 0.1 infeasible.
    --backend duckdb reproduces the same counts (see the agreement check).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from farsight import (
    EnrichmentCounter,
    Engine,
    run_farsight,
    run_naive,
    run_offline,
    run_operator_pipeline,
)
from farsight.database import create_schema
from experiments.workload import (
    distinct_query,
    generate_tpch_data,
    having_query,
    join_query,
    make_schema,
    selection_query,
    topk_query,
)
from experiments.scaling import _join_query, _threshold_for_selectivity

BATCH_SIZE = 64
SEED = 7
TEXT_VIRTUAL = {("PRODUCTS", "DEFECT_LEVEL")}


def load_engine(backend, schema, prod_tuples, rev_tuples, index=True):
    eng = Engine(backend)
    create_schema(eng, schema, text_virtual=TEXT_VIRTUAL)
    con = eng._con
    con.executemany("INSERT INTO PRODUCTS (PID, PRICE, BRAND) VALUES (?,?,?)",
                    prod_tuples)
    con.executemany("INSERT INTO REVIEWS (RID, PID, LENGTH) VALUES (?,?,?)",
                    rev_tuples)
    if index:
        eng.execute("CREATE INDEX idx_products_pid ON PRODUCTS(PID)")
        eng.execute("CREATE INDEX idx_reviews_rid ON REVIEWS(RID)")
        eng.execute("CREATE INDEX idx_reviews_pid ON REVIEWS(PID)")
        eng.execute("CREATE INDEX idx_products_price ON PRODUCTS(PRICE)")
    return eng


def query_configs(prices):
    """Cheapest-first, so a process that hits its deadline still reports the
    configs it did finish."""
    thr25 = _threshold_for_selectivity(prices, 0.25)
    surviving = sum(1 for p in prices if p > thr25) / len(prices)
    sel9000 = sum(1 for p in prices if p > 9000) / len(prices)
    return [
        ("distinct", distinct_query(), {}),
        ("topk", topk_query(), {"k": 20}),
        ("selection", selection_query(), {}),
        ("join_sel025", _join_query(thr25),
         {"real_threshold": thr25, "order_selectivity": surviving,
          "target_selectivity": 0.25}),
        ("join", join_query(), {"real_threshold": 9000,
                                "order_selectivity": sel9000}),
        ("having", having_query(), {}),
    ]


def result_record(res):
    return {
        "cells": res.enrich_count,
        "counts": dict(res.counts),
        "iterations": res.iterations,
        "probe_time": round(res.probe_time, 6),
        "enrich_time": round(res.enrich_time, 6),
        "final_time": round(res.final_time, 6),
        "total_time": round(res.total_time, 6),
        "fetch_time": round(res.fetch_time, 6),
        "model_time": round(res.model_time, 6),
        "writeback_time": round(res.writeback_time, 6),
        "answer_rows": len(res.answer),
    }


def run_sf(sf, backend, out_path, n_products=None, only=None, deadline_sec=None):
    t_start = time.time()
    t0 = time.time()
    products, reviews = generate_tpch_data(sf=sf, n_products=n_products)
    prod_tuples = [(p["PID"], float(p["PRICE"]), p["BRAND"]) for p in products]
    rev_tuples = [(r["RID"], r["PID"], r["LENGTH"]) for r in reviews]
    prices = [float(p["PRICE"]) for p in products]
    n_prod, n_rev = len(products), len(reviews)
    del products, reviews
    gc.collect()
    t_gen = time.time() - t0
    print(f"[sf={sf}] generated PRODUCTS={n_prod} REVIEWS={n_rev} in {t_gen:.1f}s",
          flush=True)

    counter = EnrichmentCounter()
    schema = make_schema(counter)
    out = {
        "sf": sf, "backend": backend, "n_products": n_prod, "n_reviews": n_rev,
        "n_products_limit": n_products,
        "batch_size": BATCH_SIZE, "seed": SEED, "gen_seconds": round(t_gen, 2),
        "rows": [], "skipped": [],
    }

    strategies = [
        ("Offline", lambda e, q: run_offline(e, q, schema, counter)),
        ("Naive", lambda e, q: run_naive(e, q, schema, counter)),
        ("OperatorPipeline",
         lambda e, q: run_operator_pipeline(e, q, schema, counter)),
        ("Farsight", lambda e, q: run_farsight(e, q, schema, counter,
                                               batch_size=BATCH_SIZE, seed=SEED)),
    ]

    for qname, query, meta in query_configs(prices):
        if only and qname not in only:
            continue
        if deadline_sec is not None and (time.time() - t_start) > deadline_sec:
            out["skipped"].append(
                {"query": qname,
                 "reason": f"process deadline {deadline_sec}s exceeded before start"})
            print(f"[sf={sf}] SKIP {qname} (deadline)", flush=True)
            continue
        tq = time.time()
        recs = {}
        loads = {}
        for sname, fn in strategies:
            t0 = time.time()
            eng = load_engine(backend, schema, prod_tuples, rev_tuples)
            loads[sname] = round(time.time() - t0, 3)
            res = fn(eng, query)
            eng.close()
            gc.collect()
            recs[sname] = res
            print(f"[sf={sf}] {qname:<12} {sname:<17} cells={res.enrich_count:>9} "
                  f"load={loads[sname]:>7.2f}s run={res.total_time:>8.2f}s",
                  flush=True)

        offline_answer = recs["Offline"].answer
        naive_cells = recs["Naive"].enrich_count
        op_cells = recs["OperatorPipeline"].enrich_count
        row = {
            "query": qname, "query_name": query.name, "meta": meta,
            "n_products": n_prod, "n_reviews": n_rev,
            "strategies": {s: dict(result_record(r), load_seconds=loads[s])
                           for s, r in recs.items()},
            "farsight_matches_offline": recs["Farsight"].answer == offline_answer,
            "naive_matches_offline": recs["Naive"].answer == offline_answer,
            "operator_matches_offline":
                recs["OperatorPipeline"].answer == offline_answer,
            "answer_rows": len(offline_answer),
            "farsight_over_naive": (recs["Farsight"].enrich_count / naive_cells)
                                   if naive_cells else None,
            "farsight_over_operator": (recs["Farsight"].enrich_count / op_cells)
                                      if op_cells else None,
            "seconds": round(time.time() - tq, 2),
        }
        assert row["farsight_matches_offline"], (sf, qname)
        out["rows"].append(row)
        out["wall_seconds"] = round(time.time() - t_start, 2)
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)
    out["wall_seconds"] = round(time.time() - t_start, 2)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[sf={sf}] DONE in {out['wall_seconds']}s -> {out_path}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sf", type=float, required=True)
    ap.add_argument("--backend", default="sqlite")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-products", type=int, default=None)
    ap.add_argument("--only", default=None,
                    help="comma-separated query config names")
    ap.add_argument("--deadline-sec", type=float, default=None,
                    help="do not start another query config past this elapsed time")
    args = ap.parse_args()
    only = set(args.only.split(",")) if args.only else None
    run_sf(args.sf, args.backend, args.out, n_products=args.n_products, only=only,
           deadline_sec=args.deadline_sec)


if __name__ == "__main__":
    main()
