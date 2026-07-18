"""Cross-query materialization reuse.

The paper claims persistent materialization lets a later query begin where an
earlier one stopped, but the workload numbers are all single-query. This driver
measures that claim directly.

Two queries share one virtual attribute (REVIEWS.NEGATIVITY):
  Q1 = defect_complaint_join  (join; touches NEGATIVITY and PRODUCTS.DEFECT_LEVEL)
  Q2 = having_on_virtual      (GROUP BY / HAVING MAX(NEGATIVITY) > 0.95; NEGATIVITY)

The materialization flag column ``<attr>__m`` persists across queries on the same
engine, and every strategy skips already-materialized cells (the IS-NULL guards),
so a second query on the SAME engine pays only for cells the first did not write.

For each order (Q1-then-Q2 and Q2-then-Q1) we record, all with the Farsight
strategy, default greedy allocator, B=64, on the 2000-product / 6895-cell schema:
  1. FIRST query on a fresh engine (cold). Enrichment calls + which cells it wrote.
  2. SECOND query on the SAME engine (warm, reuse). Calls it still pays.
  3. SECOND query on a fresh engine (cold, no reuse) -- baseline (a).
  4. SECOND query Naive on a fresh engine (every referenced cell) -- baseline (b).
Plus the exact overlap between the first query's materialized cells and the
second query's referenced footprint (the reuse fraction).

Answers of every warm leg are checked against the cold Offline ground truth, so
reuse is exact, not merely cheaper. Results -> results/multiquery_reuse.json.
"""

from __future__ import annotations

import argparse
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
)
from farsight.database import create_schema, load_rows
from experiments.workload import (
    generate_data,
    having_query,
    join_query,
    make_schema,
)

RESULTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def _load(engine, schema, prods, revs):
    create_schema(engine, schema, text_virtual={("PRODUCTS", "DEFECT_LEVEL")})
    load_rows(engine, schema.relation("PRODUCTS"), prods)
    load_rows(engine, schema.relation("REVIEWS"), revs)


def _fresh(backend, schema, prods, revs) -> Engine:
    e = Engine(backend)
    _load(e, schema, prods, revs)
    return e


def _materialized_cells(engine, schema) -> dict[str, set]:
    """Primary keys of cells already written (``<attr>__m`` = 1), per attribute."""
    out: dict[str, set] = {}
    for rel in schema.relations:
        for v in rel.virtual:
            pks = engine.query_one_column(
                f"SELECT {rel.primary_key} FROM {rel.name} WHERE {v.flag} = 1")
            out[f"{rel.name}.{v.name}"] = set(pks)
    return out


def _footprint(engine, schema, query) -> dict[str, set]:
    """The cells Q references: every row of each referenced virtual attribute's
    relation (i.e. the set Naive would enrich on a fresh engine)."""
    out: dict[str, set] = {}
    for attr in query.referenced_virtual(schema):
        rel = schema.relation(attr.relation)
        pks = engine.query_one_column(f"SELECT {rel.primary_key} FROM {rel.name}")
        out[f"{rel.name}.{attr.name}"] = set(pks)
    return out


def _overlap(a: dict[str, set], b: dict[str, set]) -> tuple[int, dict[str, int]]:
    """Cell-level intersection of two {attr: pk-set} maps."""
    per = {}
    for k in b:
        per[k] = len(a.get(k, set()) & b[k])
    return sum(per.values()), per


def _leg(order_name, first, second, backend, schema, counter, prods, revs,
         batch_size, seed):
    """Run one order: `first` cold, then `second` warm on the same engine, plus
    the two cold baselines for `second`. Returns a result dict.

    ``counter`` must be the SAME EnrichmentCounter the schema's enrich closures
    are bound to; each strategy resets it at the start and reports its own total.
    """
    # 1. FIRST query, cold, on a fresh engine. It materializes cells that persist.
    eng = _fresh(backend, schema, prods, revs)
    r_first = run_farsight(eng, first, schema, counter,
                           batch_size=batch_size, seed=seed)
    materialized = _materialized_cells(eng, schema)  # what `first` wrote

    # 2. SECOND query, WARM, on the SAME engine (materialized cells persist).
    r_warm = run_farsight(eng, second, schema, counter,
                          batch_size=batch_size, seed=seed)
    footprint = _footprint(eng, schema, second)
    eng.close()

    # 3. SECOND query, cold, on a fresh engine (no reuse) -- baseline (a).
    eng = _fresh(backend, schema, prods, revs)
    r_cold = run_farsight(eng, second, schema, counter,
                          batch_size=batch_size, seed=seed)
    cold_enriched = _materialized_cells(eng, schema)  # exactly what cold Q2 wrote
    eng.close()

    # 3b. Ground truth for the SECOND query (exactness check for the warm leg).
    eng = _fresh(backend, schema, prods, revs)
    r_off = run_offline(eng, second, schema, counter)
    eng.close()

    # 4. SECOND query, Naive, cold -- baseline (b): every referenced cell.
    eng = _fresh(backend, schema, prods, revs)
    r_naive = run_naive(eng, second, schema, counter)
    eng.close()

    warm_exact = r_warm.answer == r_off.answer
    cold_exact = r_cold.answer == r_off.answer

    # Reuse fractions, cell-exact.
    footprint_total = sum(len(v) for v in footprint.values())
    reused_in_footprint, reused_footprint_per = _overlap(materialized, footprint)
    reused_in_cold_set, reused_cold_per = _overlap(materialized, cold_enriched)
    cold_calls = r_cold.enrich_count
    warm_calls = r_warm.enrich_count

    return {
        "order": order_name,
        "first_query": first.name,
        "second_query": second.name,
        "first_cold": {
            "strategy": "Farsight",
            "calls": r_first.enrich_count,
            "counts": dict(r_first.counts),
            "iterations": r_first.iterations,
            "answer_rows": len(r_first.answer),
            "materialized_cells": {k: len(v) for k, v in materialized.items()},
        },
        "second_warm": {
            "strategy": "Farsight",
            "calls": warm_calls,
            "counts": dict(r_warm.counts),
            "iterations": r_warm.iterations,
            "answer_rows": len(r_warm.answer),
            "matches_offline": warm_exact,
        },
        "second_cold_farsight": {
            "strategy": "Farsight",
            "calls": cold_calls,
            "counts": dict(r_cold.counts),
            "iterations": r_cold.iterations,
            "answer_rows": len(r_cold.answer),
            "matches_offline": cold_exact,
        },
        "second_naive_cold": {
            "strategy": "Naive",
            "calls": r_naive.enrich_count,
            "counts": dict(r_naive.counts),
        },
        "reuse": {
            # denominator = every cell Q2 references (the Naive footprint)
            "footprint_cells": footprint_total,
            "footprint_per_attr": {k: len(v) for k, v in footprint.items()},
            "cells_from_first_in_footprint": reused_in_footprint,
            "reuse_fraction_of_footprint": (
                reused_in_footprint / footprint_total if footprint_total else 0.0),
            # denominator = exactly the cells cold-Farsight-Q2 had to enrich
            "cold_farsight_cells": sum(len(v) for v in cold_enriched.values()),
            "cold_cells_already_materialized_by_first": reused_in_cold_set,
            "reuse_fraction_of_cold_farsight_set": (
                reused_in_cold_set / cold_calls if cold_calls else 0.0),
            "reused_footprint_per_attr": reused_footprint_per,
            # call-level effect: warm pays fewer calls than cold
            "warm_calls": warm_calls,
            "cold_calls": cold_calls,
            "calls_saved_by_reuse": cold_calls - warm_calls,
            "call_reduction_fraction": (
                (cold_calls - warm_calls) / cold_calls if cold_calls else 0.0),
        },
    }


def run(n_products: int = 2000, backend=None, batch_size: int = 64, seed: int = 7):
    counter = EnrichmentCounter()
    schema = make_schema(counter)
    prods, revs = generate_data(n_products=n_products, seed=seed)

    q1 = join_query()      # defect + complaint conjunctive join
    q2 = having_query()    # HAVING MAX(NEGATIVITY) > 0.95 over the shared column

    legs = [
        _leg("Q1_then_Q2", q1, q2, backend, schema, counter, prods, revs,
             batch_size, seed),
        _leg("Q2_then_Q1", q2, q1, backend, schema, counter, prods, revs,
             batch_size, seed),
    ]

    total_cells = sum(len(rel.virtual) * (len(prods) if rel.name == "PRODUCTS"
                      else len(revs)) for rel in schema.relations)
    config = {
        "n_products": n_products,
        "n_reviews": len(revs),
        "total_virtual_cells": total_cells,
        "batch_size": batch_size,
        "seed": seed,
        "allocator": "allocate_budget (default greedy, Eq. 2)",
        "backend": Engine(backend).backend,
        "Q1": {
            "name": q1.name,
            "description": "join: NEGATIVITY>0.8 AND DEFECT_LEVEL='High' AND PRICE>9000",
            "referenced_virtual": [f"{a.relation}.{a.name}"
                                   for a in q1.referenced_virtual(schema)],
        },
        "Q2": {
            "name": q2.name,
            "description": "GROUP BY PID HAVING MAX(NEGATIVITY) > 0.95",
            "referenced_virtual": [f"{a.relation}.{a.name}"
                                   for a in q2.referenced_virtual(schema)],
        },
    }
    return {"config": config, "legs": legs}


def _print(out):
    c = out["config"]
    print(f"backend: {c['backend']}  n_products={c['n_products']} "
          f"n_reviews={c['n_reviews']} cells={c['total_virtual_cells']} B={c['batch_size']}")
    print(f"Q1={c['Q1']['name']} refs={c['Q1']['referenced_virtual']}")
    print(f"Q2={c['Q2']['name']} refs={c['Q2']['referenced_virtual']}\n")
    for leg in out["legs"]:
        r = leg["reuse"]
        print(f"[{leg['order']}]  first={leg['first_query']} -> second={leg['second_query']}")
        print(f"  first  cold   calls={leg['first_cold']['calls']:5d} "
              f"{leg['first_cold']['counts']}  wrote="
              f"{leg['first_cold']['materialized_cells']}")
        print(f"  second warm   calls={leg['second_warm']['calls']:5d} "
              f"{leg['second_warm']['counts']}  exact={leg['second_warm']['matches_offline']}")
        print(f"  second cold   calls={leg['second_cold_farsight']['calls']:5d} "
              f"(Farsight, no reuse)  exact={leg['second_cold_farsight']['matches_offline']}")
        print(f"  second naive  calls={leg['second_naive_cold']['calls']:5d} "
              f"(every referenced cell, cold)")
        print(f"  reuse: {r['cells_from_first_in_footprint']}/{r['footprint_cells']} "
              f"footprint cells already materialized "
              f"= {100*r['reuse_fraction_of_footprint']:.1f}%")
        print(f"  reuse: {r['cold_cells_already_materialized_by_first']}/"
              f"{r['cold_farsight_cells']} of cold-Farsight cells were pre-supplied "
              f"= {100*r['reuse_fraction_of_cold_farsight_set']:.1f}%")
        print(f"  warm vs cold Farsight: {r['warm_calls']} vs {r['cold_calls']} "
              f"calls  (saved {r['calls_saved_by_reuse']}, "
              f"{100*r['call_reduction_fraction']:.1f}%)\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-products", type=int, default=2000)
    ap.add_argument("--backend", default=None, choices=[None, "duckdb", "sqlite"])
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    out = run(n_products=args.n_products, backend=args.backend,
              batch_size=args.batch_size, seed=args.seed)
    _print(out)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "multiquery_reuse.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
