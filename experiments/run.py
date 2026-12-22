"""Run the workload under all three strategies and record real numbers.

For each (query, strategy): number of enrichment calls (total and per attribute),
wall-clock time broken into probe / enrich / final, and answer equality vs the
Offline ground truth. Results are written to results/results.csv and
results/results.json under code/.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

# allow running as `python experiments/run.py` from code/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from farsight import (
    EnrichmentCounter,
    Engine,
    run_farsight,
    run_naive,
    run_offline,
    run_operator_pipeline,
)
from farsight.database import create_schema, load_rows
from experiments.workload import all_queries, generate_data, make_schema

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def _load_db(engine: Engine, schema, orders, lineitems):
    create_schema(engine, schema, text_virtual={("PRODUCTS", "DEFECT_LEVEL")})
    load_rows(engine, schema.relation("PRODUCTS"), orders)
    load_rows(engine, schema.relation("REVIEWS"), lineitems)


def run_all(n_orders: int = 2000, backend: str | None = None,
            call_latency: float = 0.0, batch_size: int = 64, seed: int = 7):
    counter = EnrichmentCounter(call_latency=call_latency)
    schema = make_schema(counter)
    orders, lineitems = generate_data(n_products=n_orders, seed=seed)

    strategies = [
        ("Offline", lambda e, q: run_offline(e, q, schema, counter)),
        ("Naive", lambda e, q: run_naive(e, q, schema, counter)),
        ("OperatorPipeline",
         lambda e, q: run_operator_pipeline(e, q, schema, counter)),
        ("Farsight", lambda e, q: run_farsight(e, q, schema, counter,
                                               batch_size=batch_size, seed=seed)),
    ]

    rows = []
    for query in all_queries():
        ground_truth = None
        for name, fn in strategies:
            engine = Engine(backend)
            _load_db(engine, schema, orders, lineitems)
            res = fn(engine, query)
            engine.close()
            if name == "Offline":
                ground_truth = res.answer
            rows.append({
                "query": query.name,
                "strategy": name,
                "enrich_calls": res.enrich_count,
                "counts": dict(res.counts),
                "iterations": res.iterations,
                "probe_time": round(res.probe_time, 6),
                "enrich_time": round(res.enrich_time, 6),
                "final_time": round(res.final_time, 6),
                "total_time": round(res.total_time, 6),
                "answer_rows": len(res.answer),
                "matches_offline": res.answer == ground_truth,
            })
    backend_used = Engine(backend).backend
    return rows, backend_used


def write_results(rows, backend_used, out_dir=RESULTS_DIR):
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "results.json")
    csv_path = os.path.join(out_dir, "results.csv")
    with open(json_path, "w") as f:
        json.dump({"backend": backend_used, "rows": rows}, f, indent=2)
    fields = ["query", "strategy", "enrich_calls", "iterations",
              "probe_time", "enrich_time", "final_time", "total_time",
              "answer_rows", "matches_offline"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fields})
    return csv_path, json_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-orders", type=int, default=2000)
    ap.add_argument("--backend", default=None, choices=[None, "duckdb", "sqlite"])
    ap.add_argument("--call-latency", type=float, default=0.0,
                    help="simulated per-enrichment-call sleep (seconds)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out-dir", default=RESULTS_DIR)
    args = ap.parse_args()

    rows, backend_used = run_all(
        n_orders=args.n_orders, backend=args.backend,
        call_latency=args.call_latency, batch_size=args.batch_size, seed=args.seed)
    csv_path, json_path = write_results(rows, backend_used, args.out_dir)

    print(f"backend: {backend_used}")
    print(f"{'query':<22}{'strategy':<10}{'calls':>7}{'iters':>7}{'total_s':>10}{'match':>7}")
    for r in rows:
        print(f"{r['query']:<22}{r['strategy']:<10}{r['enrich_calls']:>7}"
              f"{r['iterations']:>7}{r['total_time']:>10.4f}{str(r['matches_offline']):>7}")
    print(f"\nwrote {csv_path}\nwrote {json_path}")


if __name__ == "__main__":
    main()
