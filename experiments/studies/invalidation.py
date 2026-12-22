"""Invalidation and re-enrichment on the synthetic workload.

What happens to a materialized
virtual cell when (a) a base column the enrichment function reads is updated, or
(b) the enrichment function itself is revised, and what does re-enrichment cost?

The invalidation path is new middleware (``farsight/invalidate.py``): two standard
UPDATEs that return cells to the unmaterialized state (flag 0, value NULL). No
engine change and no change to the probe-and-prune loop.

Workload: experiments/workload.py, n_products=2000 (4895 reviews, 6895 virtual
cells), seed 7, B=64, DuckDB (4 threads), run_farsight's default allocator
(rate rank).
The NEGATIVITY mock is a deterministic function of REVIEWS.LENGTH and REVIEWS.PID,
so REVIEWS.LENGTH ("the review body the model reads") is the real column a base
update must touch to make a NEGATIVITY cell wrong.

Legs
  1. Base update at 1% / 5% / 20% of reviews: cold join, update LENGTH on the
     sampled reviews, invalidate exactly those NEGATIVITY cells, rerun the join.
     A twin engine gets the same base update WITHOUT invalidation, to show what
     the stale answer looks like.
  2. Function revision: cold join, invalidate_attribute(NEGATIVITY), then rerun
     the join and run the HAVING query. Run both with the identical function
     (pure cost measurement) and with a genuinely revised NEGATIVITY mock.
  3. Correctness: every post-invalidation answer is asserted equal to run_offline
     on a fresh engine holding the same (updated) data and the same function.
  4. Wall-clock of the invalidation UPDATE itself is timed separately from the
     base-data UPDATE and from the rerun.

Run:  .venv/bin/python experiments/studies/invalidation.py
Out:  results/studies/invalidation.json
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from farsight import EnrichmentCounter, Engine, run_farsight, run_offline
from farsight.database import create_schema, load_rows
from farsight.invalidate import invalidate_attribute, invalidate_cells
from farsight.schema import Schema
from experiments.workload import (
    generate_data,
    having_query,
    join_query,
    make_schema,
)

OUT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "results", "studies", "invalidation.json")

N_PRODUCTS = 2000
SEED = 7
BATCH = 64
BACKEND = "duckdb"
RATES = (0.01, 0.05, 0.20)

T0 = time.time()


def log(msg):
    print(f"[{time.time()-T0:7.1f}s] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# engine / state helpers
# --------------------------------------------------------------------------- #

def fresh(schema, prods, revs) -> Engine:
    e = Engine(BACKEND)
    e.execute("SET threads TO 4")          # keep the machine free for other runs
    create_schema(e, schema, text_virtual={("PRODUCTS", "DEFECT_LEVEL")})
    load_rows(e, schema.relation("PRODUCTS"), prods)
    load_rows(e, schema.relation("REVIEWS"), revs)
    return e


def mat_counts(engine, schema) -> dict:
    out = {}
    for rel in schema.relations:
        for v in rel.virtual:
            out[f"{rel.name}.{v.name}"] = engine.query(
                f"SELECT COUNT(*) FROM {rel.name} WHERE {v.flag} = 1")[0][0]
    return out


def res_dict(r, wall) -> dict:
    return {
        "calls": r.enrich_count,
        "counts": dict(r.counts),
        "iterations": r.iterations,
        "answer_rows": len(r.answer),
        "wall_s": round(wall, 4),
        "probe_time_s": round(r.probe_time, 4),
        "enrich_time_s": round(r.enrich_time, 4),
        "final_time_s": round(r.final_time, 4),
    }


def answer_diff(a, b) -> dict:
    sa, sb = set(a), set(b)
    return {
        "equal": a == b,
        "rows_a": len(a), "rows_b": len(b),
        "only_in_a": len(sa - sb), "only_in_b": len(sb - sa),
        "symmetric_difference": len(sa ^ sb),
    }


# --------------------------------------------------------------------------- #
# base update: change REVIEWS.LENGTH, the real column NEGATIVITY reads
# --------------------------------------------------------------------------- #

def update_plan(revs, rate):
    """Uniform sample of reviews (fresh random.Random(SEED) per rate), each given
    a new LENGTH drawn uniformly from 1..50 excluding its old value."""
    rng = random.Random(SEED)
    rids = [r["RID"] for r in revs]
    k = int(round(rate * len(rids)))
    chosen = rng.sample(rids, k)
    old = {r["RID"]: r["LENGTH"] for r in revs}
    plan = {}
    for rid in sorted(chosen):
        o = int(old[rid])
        n = rng.randint(1, 49)
        if n >= o:
            n += 1
        plan[rid] = n
    return plan


def apply_base_update(engine, plan) -> float:
    """One UPDATE ... FROM (VALUES ...) over the sampled reviews. Returns seconds."""
    vals = ", ".join(f"({rid}, {ln})" for rid, ln in plan.items())
    sql = (f"UPDATE REVIEWS SET LENGTH = v.newlen "
           f"FROM (VALUES {vals}) AS v(rid, newlen) WHERE REVIEWS.RID = v.rid")
    t0 = time.perf_counter()
    engine.execute(sql)
    return time.perf_counter() - t0


def updated_rows(revs, plan):
    return [dict(r, LENGTH=plan.get(r["RID"], r["LENGTH"])) for r in revs]


# --------------------------------------------------------------------------- #
# a genuinely revised NEGATIVITY enrichment function (new prompt / new model)
# --------------------------------------------------------------------------- #

def _revised_negativity_value(row: dict) -> float:
    """Same calibration as workload._negativity_value (honors value <= LENGTH/50
    so the declared domain stays sound) but a different deterministic map, i.e.
    a different model's scores for the same review bodies."""
    h = (row["PID"] * 40503 + int(row["LENGTH"]) * 2654435761) % 1000
    return round((h / 1000.0) * (int(row["LENGTH"]) / 50.0), 4)


def revised_schema(schema, counter) -> Schema:
    """The same Schema with only NEGATIVITY's enrich closure swapped (frozen
    dataclasses, so dataclasses.replace); names, costs and domains unchanged, so
    probe synthesis and the flag columns are identical."""
    revs_rel = schema.relation("REVIEWS")
    neg = revs_rel.virtual[0]
    assert neg.name == "NEGATIVITY"

    def fn(row):
        counter.record("NEGATIVITY")
        return _revised_negativity_value(row)

    return Schema((schema.relation("PRODUCTS"),
                   replace(revs_rel, virtual=(replace(neg, enrich=fn),))))


# --------------------------------------------------------------------------- #
# legs
# --------------------------------------------------------------------------- #

def cold_join(schema, prods, revs, counter):
    e = fresh(schema, prods, revs)
    t0 = time.time()
    r = run_farsight(e, join_query(), schema, counter, batch_size=BATCH, seed=SEED)
    return e, r, time.time() - t0


def offline_answer(schema, prods, revs, counter, query):
    e = fresh(schema, prods, revs)
    t0 = time.time()
    r = run_offline(e, query, schema, counter)
    w = time.time() - t0
    e.close()
    return r, w


def leg_base_update(rate, schema, prods, revs, counter, cold_ref):
    log(f"--- base update rate={rate:.0%} ---")
    plan = update_plan(revs, rate)
    revs_upd = updated_rows(revs, plan)
    rel = schema.relation("REVIEWS")

    # ground truth on the updated data
    off, off_wall = offline_answer(schema, prods, revs_upd, counter, join_query())
    log(f"  offline(updated) calls={off.enrich_count} rows={len(off.answer)} "
        f"wall={off_wall:.1f}s")

    # (a) invalidated engine
    e, r_cold, w_cold = cold_join(schema, prods, revs, counter)
    assert r_cold.enrich_count == cold_ref["calls"], "cold run not reproducible"
    mat_before = mat_counts(e, schema)
    t_base = apply_base_update(e, plan)
    t0 = time.perf_counter()
    n_inv = invalidate_cells(e, rel, "NEGATIVITY", list(plan.keys()))
    t_inv = time.perf_counter() - t0
    mat_after = mat_counts(e, schema)
    t0 = time.time()
    r_re = run_farsight(e, join_query(), schema, counter, batch_size=BATCH, seed=SEED)
    w_re = time.time() - t0
    e.close()
    log(f"  invalidated {n_inv} cells in {1000*t_inv:.2f} ms; "
        f"rerun paid {r_re.enrich_count} calls {dict(r_re.counts)} "
        f"(cold was {cold_ref['calls']})")

    # (b) twin engine, same base update, NO invalidation -> stale answer
    e2, r_cold2, _ = cold_join(schema, prods, revs, counter)
    apply_base_update(e2, plan)
    t0 = time.time()
    r_stale = run_farsight(e2, join_query(), schema, counter, batch_size=BATCH, seed=SEED)
    w_stale = time.time() - t0
    e2.close()
    log(f"  no-invalidation rerun paid {r_stale.enrich_count} calls, "
        f"answer correct={r_stale.answer == off.answer}")

    assert r_re.answer == off.answer, f"invalidated rerun wrong at rate {rate}"

    # how many of the invalidated cells were actually re-enriched
    re_neg = dict(r_re.counts).get("NEGATIVITY", 0)
    return {
        "rate": rate,
        "n_reviews": len(revs),
        "reviews_updated": len(plan),
        "cold": res_dict(r_cold, w_cold),
        "materialized_before_invalidation": mat_before,
        "cells_invalidated": n_inv,
        "materialized_after_invalidation": mat_after,
        "base_update_wall_s": round(t_base, 6),
        "invalidation_update_wall_s": round(t_inv, 6),
        "rerun_after_invalidation": res_dict(r_re, w_re),
        "rerun_negativity_calls_over_cells_invalidated": (
            re_neg / n_inv if n_inv else None),
        "rerun_calls_over_cold_calls": r_re.enrich_count / cold_ref["calls"],
        "rerun_no_invalidation": res_dict(r_stale, w_stale),
        "offline_updated": {"calls": off.enrich_count, "rows": len(off.answer),
                            "wall_s": round(off_wall, 3)},
        "invalidated_answer_matches_offline": r_re.answer == off.answer,
        "stale_answer_vs_correct": answer_diff(r_stale.answer, off.answer),
        "cold_answer_vs_correct_after_update": answer_diff(cold_ref["answer"],
                                                           off.answer),
    }


def leg_function_revision(schema, prods, revs, counter, cold_ref,
                          off_join_answer):
    log("--- function revision (invalidate_attribute) ---")
    rel = schema.relation("REVIEWS")
    out = {}

    # (2a) same function, rerun the JOIN
    e, r_cold, w_cold = cold_join(schema, prods, revs, counter)
    mat_before = mat_counts(e, schema)
    t0 = time.perf_counter()
    invalidate_attribute(e, rel, "NEGATIVITY")
    t_inv = time.perf_counter() - t0
    mat_after = mat_counts(e, schema)
    t0 = time.time()
    r_re = run_farsight(e, join_query(), schema, counter, batch_size=BATCH, seed=SEED)
    w_re = time.time() - t0
    e.close()
    assert r_re.answer == off_join_answer, "join rerun after column invalidation wrong"
    log(f"  join rerun after full NEGATIVITY invalidation: {r_re.enrich_count} "
        f"calls {dict(r_re.counts)} (cold {cold_ref['calls']}), "
        f"invalidation UPDATE {1000*t_inv:.2f} ms")
    out["join_same_function"] = {
        "cold": res_dict(r_cold, w_cold),
        "materialized_before_invalidation": mat_before,
        "materialized_after_invalidation": mat_after,
        "invalidation_update_wall_s": round(t_inv, 6),
        "rerun": res_dict(r_re, w_re),
        "rerun_calls_over_cold_calls": r_re.enrich_count / cold_ref["calls"],
        "matches_offline": r_re.answer == off_join_answer,
    }

    # (2b) same function, run the HAVING query from the invalidated state,
    #      against two references: cold HAVING, and warm HAVING with no invalidation
    off_h, off_h_wall = offline_answer(schema, prods, revs, counter, having_query())
    log(f"  offline(having) calls={off_h.enrich_count} rows={len(off_h.answer)}")

    e = fresh(schema, prods, revs)
    t0 = time.time()
    r_h_cold = run_farsight(e, having_query(), schema, counter, batch_size=BATCH, seed=SEED)
    w_h_cold = time.time() - t0
    e.close()
    assert r_h_cold.answer == off_h.answer

    e, r_cj, _ = cold_join(schema, prods, revs, counter)
    t0 = time.time()
    r_h_warm = run_farsight(e, having_query(), schema, counter, batch_size=BATCH, seed=SEED)
    w_h_warm = time.time() - t0
    e.close()
    assert r_h_warm.answer == off_h.answer

    e, _, _ = cold_join(schema, prods, revs, counter)
    t0 = time.perf_counter()
    invalidate_attribute(e, rel, "NEGATIVITY")
    t_inv_h = time.perf_counter() - t0
    t0 = time.time()
    r_h_inv = run_farsight(e, having_query(), schema, counter, batch_size=BATCH, seed=SEED)
    w_h_inv = time.time() - t0
    e.close()
    assert r_h_inv.answer == off_h.answer, "having after column invalidation wrong"
    log(f"  having: cold={r_h_cold.enrich_count} warm(no inval)={r_h_warm.enrich_count} "
        f"after-inval={r_h_inv.enrich_count}")
    out["having_same_function"] = {
        "cold": res_dict(r_h_cold, w_h_cold),
        "warm_after_join_no_invalidation": res_dict(r_h_warm, w_h_warm),
        "after_column_invalidation": res_dict(r_h_inv, w_h_inv),
        "invalidation_update_wall_s": round(t_inv_h, 6),
        "offline": {"calls": off_h.enrich_count, "rows": len(off_h.answer),
                    "wall_s": round(off_h_wall, 3)},
        "all_match_offline": bool(
            r_h_cold.answer == off_h.answer and r_h_warm.answer == off_h.answer
            and r_h_inv.answer == off_h.answer),
    }

    # (2c) genuinely revised function: swap the NEGATIVITY closure and rerun the join
    rev_schema = revised_schema(schema, counter)
    off_rev, off_rev_wall = offline_answer(rev_schema, prods, revs, counter, join_query())
    log(f"  offline(revised fn) calls={off_rev.enrich_count} rows={len(off_rev.answer)}")

    e, r_cold3, w_cold3 = cold_join(schema, prods, revs, counter)
    t0 = time.perf_counter()
    invalidate_attribute(e, rel, "NEGATIVITY")
    t_inv3 = time.perf_counter() - t0
    t0 = time.time()
    r_rev = run_farsight(e, join_query(), rev_schema, counter, batch_size=BATCH, seed=SEED)
    w_rev = time.time() - t0
    e.close()
    assert r_rev.answer == off_rev.answer, "revised-function rerun wrong"

    # what the stale (un-invalidated) engine would have returned under the new fn
    log(f"  revised-fn rerun: {r_rev.enrich_count} calls {dict(r_rev.counts)} "
        f"(cold {cold_ref['calls']}), answer rows {len(r_rev.answer)}")
    out["join_revised_function"] = {
        "cold_with_original_function": res_dict(r_cold3, w_cold3),
        "invalidation_update_wall_s": round(t_inv3, 6),
        "rerun_with_revised_function": res_dict(r_rev, w_rev),
        "rerun_calls_over_cold_calls": r_rev.enrich_count / cold_ref["calls"],
        "matches_offline_revised": r_rev.answer == off_rev.answer,
        "offline_revised": {"calls": off_rev.enrich_count,
                            "rows": len(off_rev.answer),
                            "wall_s": round(off_rev_wall, 3)},
        "revised_answer_vs_original_answer": answer_diff(r_rev.answer,
                                                         off_join_answer),
    }
    return out


def main():
    import argparse
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    OUT = ap.parse_args().out
    counter = EnrichmentCounter()
    schema = make_schema(counter)
    prods, revs = generate_data(n_products=N_PRODUCTS, seed=SEED)
    log(f"data: {len(prods)} products, {len(revs)} reviews, "
        f"{len(prods)+len(revs)} virtual cells")

    off_join, off_join_wall = offline_answer(schema, prods, revs, counter, join_query())
    log(f"offline(join, original) calls={off_join.enrich_count} "
        f"rows={len(off_join.answer)} wall={off_join_wall:.1f}s")

    e, r_cold, w_cold = cold_join(schema, prods, revs, counter)
    mat = mat_counts(e, schema)
    e.close()
    assert r_cold.answer == off_join.answer, "cold Farsight join != Offline"
    log(f"cold join: {r_cold.enrich_count} calls {dict(r_cold.counts)} "
        f"iters={r_cold.iterations} wall={w_cold:.1f}s materialized={mat}")
    cold_ref = {"calls": r_cold.enrich_count, "answer": r_cold.answer}

    base = [leg_base_update(rate, schema, prods, revs, counter, cold_ref)
            for rate in RATES]
    revision = leg_function_revision(schema, prods, revs, counter, cold_ref,
                                     off_join.answer)

    out = {
        "config": {
            "workload": "experiments/workload.py generate_data(n_products=2000, seed=7)",
            "n_products": N_PRODUCTS,
            "n_reviews": len(revs),
            "total_virtual_cells": len(prods) + len(revs),
            "batch_size": BATCH,
            "seed": SEED,
            "backend": BACKEND,
            "duckdb_threads": 4,
            "allocator": ("run_farsight default: a fresh farsight.allocate.RateRankAllocator "
                          "per run (rate rank)"),
            "query_join": "defect_complaint_join: NEGATIVITY>0.8 AND DEFECT_LEVEL='High' AND PRICE>9000",
            "query_having": "having_on_virtual: GROUP BY PID HAVING MAX(NEGATIVITY)>0.95",
            "base_column_updated": "REVIEWS.LENGTH (the real column the NEGATIVITY mock reads)",
            "rates": list(RATES),
            "invalidation_api": "farsight.invalidate.invalidate_cells / invalidate_attribute",
        },
        "cold_reference": {
            "join": res_dict(r_cold, w_cold),
            "materialized_after_cold_join": mat,
            "offline_join_original": {"calls": off_join.enrich_count,
                                      "rows": len(off_join.answer),
                                      "wall_s": round(off_join_wall, 3)},
            "cold_matches_offline": r_cold.answer == off_join.answer,
        },
        "base_update": base,
        "function_revision": revision,
        "total_wall_s": round(time.time() - T0, 2),
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    log(f"wrote {OUT}  (total {out['total_wall_s']}s)")


if __name__ == "__main__":
    main()
