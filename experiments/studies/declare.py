"""Is a virtual attribute something you must design into the schema in
advance, or can it be declared mid-session on a populated, already-queried
database?

The session this harness runs, twice over (synthetic e-commerce, AirDialogue):

  1. build an engine whose schema OMITS one virtual attribute and load the data,
  2. run a query that does not need the omitted attribute (it materializes cells
     of the attribute that IS declared, so the database is no longer pristine),
  3. declare the missing attribute with ``farsight.database.declare_attribute``,
     which is two ALTER TABLE ADD COLUMN statements (value column + the
     ``__m`` materialization flag, SMALLINT DEFAULT 0) and a new frozen Schema,
  4. run a query that DOES need it, on the same engine, with run_farsight.

Two controls per session:

  * exactness: the answer of step 4 must equal ``run_offline``'s on a fresh
    engine whose schema declared both attributes up front (the assertion every
    other harness makes);
  * indistinguishability: replaying the SAME two queries on a fresh engine that
    declared both attributes at build time must give the same answer AND the
    same per-attribute cell counts and iteration count. If the in-session
    declaration were second-class, this is where it would show.

Timings reported: the declaration statement itself, and each query.

Run:
    .venv/bin/python experiments/studies/declare.py [--air-rows N] [--no-air]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from farsight import EnrichmentCounter, Engine, run_farsight, run_offline
from farsight.database import create_schema, declare_attribute, load_rows, null_pks
from farsight.schema import Aggregate, Predicate, Query, Schema

from experiments.workload import generate_data, join_query, make_schema, selection_query

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "results", "studies")

BATCH_SIZE = 64
SEED = 7
TEXT_VIRTUAL = {("PRODUCTS", "DEFECT_LEVEL")}


def record(res, wall):
    return {"strategy": res.strategy, "cells": res.enrich_count,
            "counts": dict(res.counts), "iterations": res.iterations,
            "answer_rows": len(res.answer), "wall_s": round(wall, 4)}


def drop_virtual(schema: Schema, relation: str) -> Schema:
    """The same schema with ``relation``'s virtual attributes removed: the
    'we did not think of it at design time' starting point."""
    return Schema(tuple(replace(r, virtual=()) if r.name == relation else r
                        for r in schema.relations))


# --------------------------------------------------------------------------- #
# Session 1: synthetic e-commerce workload (experiments/workload.py)
# --------------------------------------------------------------------------- #

def synthetic_session(n_products: int):
    counter = EnrichmentCounter()
    full = make_schema(counter)                      # PRODUCTS.DEFECT_LEVEL + REVIEWS.NEGATIVITY
    defect = full.virtual_attribute("PRODUCTS", "DEFECT_LEVEL")
    partial = drop_virtual(full, "PRODUCTS")         # DEFECT_LEVEL not in the schema
    products, reviews = generate_data(n_products=n_products, seed=SEED)

    def build(schema):
        e = Engine()
        create_schema(e, schema, text_virtual=TEXT_VIRTUAL)
        load_rows(e, schema.relation("PRODUCTS"), products)
        load_rows(e, schema.relation("REVIEWS"), reviews)
        return e

    q1, q2 = selection_query(), join_query()

    # ---- the session: declare DEFECT_LEVEL after q1 has already run ----
    e = build(partial)
    assert "DEFECT_LEVEL" not in partial.relation("PRODUCTS").virtual_names()
    t0 = time.perf_counter()
    r1 = run_farsight(e, q1, partial, counter, batch_size=BATCH_SIZE, seed=SEED)
    w1 = time.perf_counter() - t0
    negativity_before = e.query("SELECT COUNT(*) FROM REVIEWS WHERE NEGATIVITY__m = 1")[0][0]

    t0 = time.perf_counter()
    schema1 = declare_attribute(e, partial, defect)
    t_declare = time.perf_counter() - t0

    unmaterialized = len(null_pks(e, schema1.relation("PRODUCTS"), "DEFECT_LEVEL"))
    kept = e.query("SELECT COUNT(*) FROM REVIEWS WHERE NEGATIVITY__m = 1")[0][0]
    assert unmaterialized == len(products), "new column must start fully unmaterialized"
    assert kept == negativity_before, "declaration must not disturb materialized cells"

    t0 = time.perf_counter()
    r2 = run_farsight(e, q2, schema1, counter, batch_size=BATCH_SIZE, seed=SEED)
    w2 = time.perf_counter() - t0
    e.close()

    # ---- control A: Offline on a fresh engine, both attributes predeclared ----
    e = build(full)
    t0 = time.perf_counter()
    off = run_offline(e, q2, full, counter)
    w_off = time.perf_counter() - t0
    e.close()
    assert r2.answer == off.answer, "declared-in-session answer differs from Offline"

    # ---- control B: same two queries, attribute predeclared at build time ----
    e = build(full)
    t0 = time.perf_counter()
    p1 = run_farsight(e, q1, full, counter, batch_size=BATCH_SIZE, seed=SEED)
    wp1 = time.perf_counter() - t0
    t0 = time.perf_counter()
    p2 = run_farsight(e, q2, full, counter, batch_size=BATCH_SIZE, seed=SEED)
    wp2 = time.perf_counter() - t0
    e.close()
    assert (p2.answer, p2.counts, p2.iterations) == (r2.answer, r2.counts, r2.iterations), \
        "in-session declaration is not equivalent to a predeclared attribute"

    return {
        "dataset": f"synthetic e-commerce (experiments/workload.py), "
                   f"{len(products)} PRODUCTS, {len(reviews)} REVIEWS",
        "backend": Engine().backend,
        "declared_in_session": "PRODUCTS.DEFECT_LEVEL (categorical, "
                               "domain_values=('Low','Medium','High'))",
        "statements": ["ALTER TABLE PRODUCTS ADD COLUMN DEFECT_LEVEL VARCHAR",
                       "ALTER TABLE PRODUCTS ADD COLUMN DEFECT_LEVEL__m SMALLINT DEFAULT 0"],
        "declare_ms": round(t_declare * 1000, 3),
        "rows_at_declaration": len(products),
        "new_column_unmaterialized_cells": unmaterialized,
        "materialized_cells_kept_across_declaration": kept,
        "session": {
            "q1_before_declaration": {"query": q1.name, **record(r1, w1)},
            "q2_after_declaration": {"query": q2.name, **record(r2, w2)},
        },
        "control_offline": {"query": q2.name, **record(off, w_off)},
        "control_predeclared": {
            "q1": {"query": q1.name, **record(p1, wp1)},
            "q2": {"query": q2.name, **record(p2, wp2)},
        },
        "exact": True,
        "identical_to_predeclared": True,
    }


# --------------------------------------------------------------------------- #
# Session 2: AirDialogue (experiments/uqe_labelhiding.py)
# --------------------------------------------------------------------------- #

def air_session(limit: int, having_c: float = 100.0):
    from experiments.uqe_labelhiding import (
        AIR_NORM, air_gold, air_schema, cat_oracle, domain_of, flag_oracle,
        make_air_engine, prepare_airdialogue,
    )
    if not os.path.exists(AIR_NORM):
        prepare_airdialogue()

    counter = EnrichmentCounter()
    gold = air_gold(limit)
    dom = domain_of(gold)
    n = len(gold)

    def is_book():
        from farsight.schema import VirtualAttribute
        return VirtualAttribute("is_book", "DIALOGUES",
                                flag_oracle(counter, "is_book", gold, "did", "book"),
                                cost=1.0, domain_min=0.0, domain_max=1.0)

    def status():
        from farsight.schema import VirtualAttribute
        return VirtualAttribute("status", "DIALOGUES",
                                cat_oracle(counter, "status", gold, "did"),
                                cost=1.0, domain_values=dom)

    q1 = Query("air_b_having", ("DIALOGUES",),
               aggregate=Aggregate("DIALOGUES", ("dep_airport",), "SUM",
                                   "is_book", ">", having_c, True),
               select="DIALOGUES.dep_airport")
    q2 = Query("air_c_distinct", ("DIALOGUES",),
               distinct_key=("DIALOGUES", "status"),
               select="DISTINCT DIALOGUES.status")

    # ---- the session: declare status after q1 has already run ----
    partial = air_schema([is_book()])
    e = make_air_engine(partial, limit)
    t0 = time.perf_counter()
    r1 = run_farsight(e, q1, partial, counter, batch_size=BATCH_SIZE, seed=SEED)
    w1 = time.perf_counter() - t0
    is_book_before = e.query("SELECT COUNT(*) FROM DIALOGUES WHERE is_book__m = 1")[0][0]

    t0 = time.perf_counter()
    schema1 = declare_attribute(e, partial, status())
    t_declare = time.perf_counter() - t0

    unmaterialized = len(null_pks(e, schema1.relation("DIALOGUES"), "status"))
    kept = e.query("SELECT COUNT(*) FROM DIALOGUES WHERE is_book__m = 1")[0][0]
    assert unmaterialized == n, "new column must start fully unmaterialized"
    assert kept == is_book_before, "declaration must not disturb materialized cells"

    t0 = time.perf_counter()
    r2 = run_farsight(e, q2, schema1, counter, batch_size=BATCH_SIZE, seed=SEED)
    w2 = time.perf_counter() - t0
    e.close()

    # ---- control A: Offline on a fresh engine, both attributes predeclared ----
    full = air_schema([is_book(), status()])
    e = make_air_engine(full, limit)
    t0 = time.perf_counter()
    off = run_offline(e, q2, full, counter)
    w_off = time.perf_counter() - t0
    e.close()
    assert r2.answer == off.answer, "declared-in-session answer differs from Offline"

    # ---- control B: same two queries, attribute predeclared at build time ----
    e = make_air_engine(full, limit)
    t0 = time.perf_counter()
    p1 = run_farsight(e, q1, full, counter, batch_size=BATCH_SIZE, seed=SEED)
    wp1 = time.perf_counter() - t0
    t0 = time.perf_counter()
    p2 = run_farsight(e, q2, full, counter, batch_size=BATCH_SIZE, seed=SEED)
    wp2 = time.perf_counter() - t0
    e.close()
    assert (p2.answer, p2.counts, p2.iterations) == (r2.answer, r2.counts, r2.iterations), \
        "in-session declaration is not equivalent to a predeclared attribute"

    # ---- the same declaration on the FULL table, for the statement cost alone ----
    e = make_air_engine(air_schema([]), 0)
    full_rows = e.query("SELECT COUNT(*) FROM DIALOGUES")[0][0]
    t0 = time.perf_counter()
    declare_attribute(e, air_schema([]), status())
    t_declare_full = time.perf_counter() - t0
    e.close()

    return {
        "dataset": f"AirDialogue (experiments/uqe_labelhiding.py), {n} DIALOGUES "
                   f"of the {full_rows} in the normalized parquet",
        "backend": "duckdb",
        "declared_in_session": f"DIALOGUES.status (categorical, {len(dom)}-value "
                               f"declared domain {list(dom)})",
        "statements": ["ALTER TABLE DIALOGUES ADD COLUMN status VARCHAR",
                       "ALTER TABLE DIALOGUES ADD COLUMN status__m SMALLINT DEFAULT 0"],
        "declare_ms": round(t_declare * 1000, 3),
        "rows_at_declaration": n,
        "declare_ms_full_table": round(t_declare_full * 1000, 3),
        "rows_full_table": full_rows,
        "new_column_unmaterialized_cells": unmaterialized,
        "materialized_cells_kept_across_declaration": kept,
        "having_c": having_c,
        "session": {
            "q1_before_declaration": {"query": q1.name, **record(r1, w1)},
            "q2_after_declaration": {"query": q2.name, **record(r2, w2)},
        },
        "control_offline": {"query": q2.name, **record(off, w_off)},
        "control_predeclared": {
            "q1": {"query": q1.name, **record(p1, wp1)},
            "q2": {"query": q2.name, **record(p2, wp2)},
        },
        "exact": True,
        "identical_to_predeclared": True,
    }


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-products", type=int, default=2000)
    ap.add_argument("--air-rows", type=int, default=20000,
                    help="AirDialogue rows for the session (0 = all 361,822)")
    ap.add_argument("--no-air", action="store_true")
    ap.add_argument("--out-dir", default=RESULTS_DIR)
    args = ap.parse_args()

    out = {"experiment": "declare",
           "question": "must a virtual attribute be designed into the schema "
                       "in advance, or can it be declared in session on a populated, "
                       "already-queried database?",
           "generated": str(date.today()),
           "api": "farsight.database.declare_attribute(engine, schema_or_relation, attr)",
           "batch_size": BATCH_SIZE, "seed": SEED, "parts": {}}

    print("[synthetic] ...", flush=True)
    out["parts"]["synthetic"] = synthetic_session(args.n_products)
    print("  ok", flush=True)

    if not args.no_air:
        print("[airdialogue] ...", flush=True)
        out["parts"]["airdialogue"] = air_session(args.air_rows)
        print("  ok", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    jpath = os.path.join(args.out_dir, "declare.json")
    with open(jpath, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {jpath}")


if __name__ == "__main__":
    main()
