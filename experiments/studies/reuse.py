"""Materialization reuse over a LONGER query sequence.

results/multiquery_reuse.json measures reuse over a two-query pair. This
measures it over a longer sequence. The driver runs every
in-fragment query of a workload, in numeric order, on ONE engine (each query
starts from the cells its predecessors materialized), then the same sequence in
reverse order, and compares both against the cold cost of each query on a fresh
engine.

Per query we record:
  cold  : Farsight calls on a FRESH engine (no prior materialization). This is
          order-independent, so one cold number serves both orders.
  warm  : Farsight calls on the SHARED engine at that point in the sequence.
  prefetched fraction: the fraction of the query's REFERENCED cells (the Naive
          footprint: every row of every referenced virtual attribute's relation)
          that were already materialized when the query started, plus the same
          overlap measured against the exact cell set cold-Farsight had to
          enrich.

Ground truth: one Offline engine per workload. run_offline enriches every
virtual cell of the declared schema, so the FIRST run_offline pays the whole
database and every later run_offline on that same engine pays zero and simply
evaluates its query over the fully-materialized state. Every warm and cold
answer is asserted equal to that Offline answer (and, where the harness
supplies one, to the benchmark's own reference SQL).

Parts:
  --part sembench : SemBench e-commerce, the 12 in-fragment gold queries of
                    experiments/sembench_ecomm.py (Q1..Q7, Q10..Q14).
  --part workload : the 5 synthetic queries of experiments/workload.py.
  --part ipdb     : iPDB SemanticMovies, q1 q2 q3 q4 FV2 FV3 (FV1 skipped).

Every part uses B=64 and seed=7 and run_farsight's default allocator (rate rank).

Schema note (sembench only): sembench_ecomm.py builds a SEPARATE schema per
query (only that query's attributes). Reuse needs one persistent database, so
this driver builds the UNION schema (every relation and attribute any
in-fragment query touches: 7 relations, 35 virtual attributes) and runs all 12
queries against it. Attribute names are already unique across the harness's
per-query schemas, so the union is well formed; Farsight only ever iterates over
``query.referenced_virtual(schema)``, so the extra columns do not change any
query's behaviour. The cold counts reproduced here are checked against
results/sembench_ecomm_results.json.

No harness file and no file under farsight/ is modified.

Run:
    .venv/bin/python experiments/studies/reuse.py --part sembench
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from farsight import Engine, EnrichmentCounter, run_farsight, run_offline
from farsight.database import create_schema

RESULTS_DIR = os.path.join(ROOT, "results", "studies")
BATCH_SIZE = 64
SEED = 7
ALLOCATOR_LABEL = ("run_farsight default: a fresh farsight.allocate.RateRankAllocator "
                   "per run (rate rank)")


# --------------------------------------------------------------------------- #
# Generic cell-level bookkeeping (same definitions as experiments/multiquery_reuse.py)
# --------------------------------------------------------------------------- #

def materialized_cells(engine, schema) -> dict:
    """Primary keys of cells already written (``<attr>__m`` = 1), per attribute."""
    out = {}
    for rel in schema.relations:
        for v in rel.virtual:
            pks = engine.query_one_column(
                f"SELECT {rel.primary_key} FROM {rel.name} WHERE {v.flag} = 1")
            out[f"{rel.name}.{v.name}"] = set(pks)
    return out


def footprint(engine, schema, query) -> dict:
    """The cells Q references: every row of each referenced virtual attribute's
    relation (the set Naive would enrich on a fresh engine)."""
    out = {}
    for attr in query.referenced_virtual(schema):
        rel = schema.relation(attr.relation)
        pks = engine.query_one_column(f"SELECT {rel.primary_key} FROM {rel.name}")
        out[f"{rel.name}.{attr.name}"] = set(pks)
    return out


def overlap(a: dict, b: dict):
    per = {k: len(a.get(k, set()) & b[k]) for k in b}
    return sum(per.values()), per


def norm(rows):
    """Order- and numeric-type-insensitive canonical answer form."""
    def nv(v):
        if isinstance(v, float) and float(v).is_integer():
            return str(int(v))
        return "\0NULL" if v is None else str(v)
    return sorted(tuple(nv(v) for v in r) for r in rows)


# --------------------------------------------------------------------------- #
# The three legs
# --------------------------------------------------------------------------- #

def offline_leg(qids, queries, make_engine, schema, counter):
    """One engine; run_offline per query in order. The first pays the whole
    database, the rest pay zero and just evaluate their query."""
    eng = make_engine()
    answers, per = {}, []
    for qid in qids:
        t0 = time.time()
        r = run_offline(eng, queries[qid], schema, counter)
        answers[qid] = r.answer
        per.append({"qid": qid, "offline_calls_here": r.enrich_count,
                    "answer_rows": len(r.answer), "wall_seconds": round(time.time() - t0, 2)})
        print(f"  offline {qid:>5}: cells_enriched_here={r.enrich_count:7d} "
              f"rows={len(r.answer):6d} ({time.time()-t0:.1f}s)", flush=True)
    eng.close()
    return answers, per


def cold_leg(qids, queries, make_engine, schema, counter, offline_answers):
    """Each query alone on a FRESH engine: the no-reuse cost. Order-independent."""
    out = {}
    for qid in qids:
        eng = make_engine()
        t0 = time.time()
        r = run_farsight(eng, queries[qid], schema, counter,
                         batch_size=BATCH_SIZE, seed=SEED)
        wrote = materialized_cells(eng, schema)
        fp = footprint(eng, schema, queries[qid])
        eng.close()
        ok_norm = norm(r.answer) == norm(offline_answers[qid])
        assert ok_norm, f"cold {qid}: answer != offline"
        out[qid] = {
            "calls": r.enrich_count, "counts": dict(r.counts),
            "iterations": r.iterations, "answer_rows": len(r.answer),
            "matches_offline": ok_norm,
            "matches_offline_raw_equal": r.answer == offline_answers[qid],
            "cells_written": {k: len(v) for k, v in wrote.items() if v},
            "footprint_cells": sum(len(v) for v in fp.values()),
            "footprint_per_attr": {k: len(v) for k, v in fp.items()},
            "wall_seconds": round(time.time() - t0, 2),
            "_wrote": wrote,
        }
        print(f"  cold    {qid:>5}: calls={r.enrich_count:7d} iters={r.iterations:5d} "
              f"rows={len(r.answer):6d} exact={ok_norm} ({time.time()-t0:.1f}s)", flush=True)
    return out


def warm_leg(order_name, qids, queries, make_engine, schema, counter,
             offline_answers, cold):
    """The whole sequence on ONE engine, in the given order."""
    eng = make_engine()
    per, cum = [], 0
    t_leg = time.time()
    for qid in qids:
        pre = materialized_cells(eng, schema)
        fp = footprint(eng, schema, queries[qid])
        pre_fp, pre_fp_per = overlap(pre, fp)
        pre_cold, _ = overlap(pre, cold[qid]["_wrote"])
        fp_total = sum(len(v) for v in fp.values())
        t0 = time.time()
        r = run_farsight(eng, queries[qid], schema, counter,
                         batch_size=BATCH_SIZE, seed=SEED)
        ok_norm = norm(r.answer) == norm(offline_answers[qid])
        assert ok_norm, f"warm[{order_name}] {qid}: answer != offline"
        cum += r.enrich_count
        c = cold[qid]["calls"]
        per.append({
            "qid": qid,
            "warm_calls": r.enrich_count,
            "cumulative_warm_calls": cum,
            "cold_calls": c,
            "calls_saved_vs_cold": c - r.enrich_count,
            "call_reduction_fraction_vs_cold": ((c - r.enrich_count) / c) if c else 0.0,
            "counts": dict(r.counts),
            "iterations": r.iterations,
            "answer_rows": len(r.answer),
            "matches_offline": ok_norm,
            "matches_offline_raw_equal": r.answer == offline_answers[qid],
            "prefetched": {
                "footprint_cells": fp_total,
                "already_materialized_in_footprint": pre_fp,
                "fraction_of_footprint": (pre_fp / fp_total) if fp_total else 0.0,
                "per_attr_already_materialized": pre_fp_per,
                "cold_farsight_cells": cold[qid]["calls"],
                "already_materialized_in_cold_farsight_set": pre_cold,
                "fraction_of_cold_farsight_set": (
                    pre_cold / cold[qid]["calls"]) if cold[qid]["calls"] else 0.0,
            },
            "wall_seconds": round(time.time() - t0, 2),
        })
        print(f"  warm[{order_name}] {qid:>5}: calls={r.enrich_count:7d} "
              f"(cold {c:7d})  cum={cum:8d}  prefetched="
              f"{pre_fp}/{fp_total} ({100*pre_fp/fp_total if fp_total else 0:.1f}% of footprint, "
              f"{100*pre_cold/cold[qid]['calls'] if cold[qid]['calls'] else 0:.1f}% of cold set)"
              f" exact={ok_norm} ({time.time()-t0:.1f}s)", flush=True)
    end_state = materialized_cells(eng, schema)
    eng.close()
    return {
        "order": order_name,
        "qids": list(qids),
        "per_query": per,
        "total_warm_calls": cum,
        "materialized_cells_at_end": {k: len(v) for k, v in end_state.items() if v},
        "total_materialized_cells_at_end": sum(len(v) for v in end_state.values()),
        "wall_seconds": round(time.time() - t_leg, 2),
    }


def assemble(name, config, qids, queries, make_engine, schema, counter, extra_check=None):
    t_all = time.time()
    print(f"[{name}] offline ground truth", flush=True)
    offline_answers, offline_per = offline_leg(qids, queries, make_engine, schema, counter)
    checks = {}
    if extra_check is not None:
        checks = extra_check(offline_answers)
    print(f"[{name}] cold (fresh engine per query)", flush=True)
    cold = cold_leg(qids, queries, make_engine, schema, counter, offline_answers)
    print(f"[{name}] warm forward", flush=True)
    fwd = warm_leg("fwd", qids, queries, make_engine, schema, counter, offline_answers, cold)
    print(f"[{name}] warm reverse", flush=True)
    rev = warm_leg("rev", list(reversed(qids)), queries, make_engine, schema, counter,
                   offline_answers, cold)

    cold_cum, acc = [], 0
    for qid in qids:
        acc += cold[qid]["calls"]
        cold_cum.append({"qid": qid, "cold_calls": cold[qid]["calls"],
                         "cumulative_cold_calls": acc})
    cold_total = acc
    for qid in qids:
        cold[qid].pop("_wrote", None)

    out = {
        "experiment": "reuse",
        "part": name,
        "config": config,
        "query_order": list(qids),
        "offline_ground_truth": {
            "note": ("one engine; run_offline enriches every virtual cell of the "
                     "declared schema, so the first query pays the whole database "
                     "and the rest pay zero"),
            "per_query": offline_per,
            "total_db_cells_enriched": sum(p["offline_calls_here"] for p in offline_per),
        },
        "reference_sql_checks": checks,
        "cold": {"per_query": cold, "cumulative": cold_cum, "total_calls": cold_total},
        "warm_forward": fwd,
        "warm_reverse": rev,
        "totals": {
            "cold_total_calls": cold_total,
            "warm_forward_total_calls": fwd["total_warm_calls"],
            "warm_reverse_total_calls": rev["total_warm_calls"],
            "forward_saving_vs_cold": cold_total - fwd["total_warm_calls"],
            "forward_saving_fraction": (
                (cold_total - fwd["total_warm_calls"]) / cold_total) if cold_total else 0.0,
            "reverse_saving_vs_cold": cold_total - rev["total_warm_calls"],
            "reverse_saving_fraction": (
                (cold_total - rev["total_warm_calls"]) / cold_total) if cold_total else 0.0,
        },
        "all_answers_match_offline": True,
        "wall_seconds": round(time.time() - t_all, 1),
    }
    return out


# --------------------------------------------------------------------------- #
# Part 1: SemBench e-commerce
# --------------------------------------------------------------------------- #

def part_sembench(scratch):
    import duckdb
    import pandas as pd
    from experiments.sembench_ecomm import (PARQUET, build_schema, canon,
                                            load_gold, specs)

    if not os.path.exists(PARQUET):
        raise SystemExit(f"missing {PARQUET}")
    rows, gold, domains = load_gold()
    S = specs(domains)
    qids = [s["qid"] for s in S]
    queries = {s["qid"]: s["query"] for s in S}
    gold_sql = {s["qid"]: s["gold"] for s in S}

    # union schema: every relation/attribute any in-fragment query touches
    union = {}
    for sp in S:
        for rn, fields in sp["rel_fields"].items():
            cur = union.setdefault(rn, [])
            have = {(f if isinstance(f, str) else f[0]) for f in cur}
            for f in fields:
                nm = f if isinstance(f, str) else f[0]
                if nm not in have:
                    cur.append(f)
                    have.add(nm)
    union = {k: tuple(v) for k, v in union.items()}
    counter = EnrichmentCounter()
    schema = build_schema(counter, gold, domains, union)

    # fast bulk load: the (id, price) rows once to parquet, then INSERT..SELECT
    src = os.path.join(scratch, "reuse_ecomm_rows.parquet")
    df = pd.DataFrame(rows)
    con = duckdb.connect()
    con.execute(f"COPY (SELECT * FROM df) TO '{src}' (FORMAT 'parquet')")
    con.close()

    def make_engine():
        e = Engine()
        create_schema(e, schema)
        for rel in schema.relations:
            e.execute(f"INSERT INTO {rel.name} (id, price) "
                      f"SELECT id, price FROM read_parquet('{src}')")
        return e

    def extra_check(offline_answers):
        con = duckdb.connect()
        out = {}
        for qid in qids:
            g = con.execute(gold_sql[qid]).fetchall()
            ok = canon(g) == canon(offline_answers[qid])
            assert ok, f"{qid}: offline answer != SemBench gold SQL"
            out[qid] = {"gold_sql_rows": len(g), "offline_matches_gold_sql": ok}
        con.close()
        return out

    config = {
        "dataset": "SemBench ecomm (Fashion Product Images), official sf_4000 "
                   "sample (3,994 products)",
        "n_products": len(rows),
        "relations_in_union_schema": {k: len(v) for k, v in union.items()},
        "total_virtual_attributes": sum(len(v) for v in union.values()),
        "total_virtual_cells_in_union_schema": sum(len(v) for v in union.values()) * len(rows),
        "batch_size": BATCH_SIZE, "seed": SEED,
        "allocator": ALLOCATOR_LABEL,
        "backend": "duckdb",
        "oracle": "dataset gold labels via counted deterministic dict lookup "
                  "(as in experiments/sembench_ecomm.py)",
        "schema_note": ("UNION of the per-query schemas of experiments/sembench_ecomm.py "
                        "so that materialization can persist across queries; attribute "
                        "names are unique across those schemas, and Farsight only "
                        "iterates over query.referenced_virtual(schema)"),
        "queries": {s["qid"]: {"lever": s["lever"],
                               "referenced_virtual": [f"{a.relation}.{a.name}" for a in
                                                      s["query"].referenced_virtual(schema)]}
                    for s in S},
        "skipped": {"Q8": "out of fragment (binary semantic join)",
                    "Q9": "out of fragment (self-join with id inequality)"},
    }
    out = assemble("sembench", config, qids, queries, make_engine, schema, counter,
                   extra_check=extra_check)

    # cross-check the cold counts against the paper's own run
    ref_path = os.path.join(ROOT, "results", "sembench_ecomm_results.json")
    if os.path.exists(ref_path):
        with open(ref_path) as f:
            ref = json.load(f)
        prev = {q["qid"]: q["calls"]["farsight"] for q in ref["queries"] if q.get("in_fragment")}
        out["cold_vs_published_per_query_schema"] = {
            qid: {"published_farsight_calls": prev.get(qid),
                  "cold_here_union_schema": out["cold"]["per_query"][qid]["calls"],
                  "equal": prev.get(qid) == out["cold"]["per_query"][qid]["calls"]}
            for qid in qids}
        out["cold_matches_published"] = all(
            v["equal"] for v in out["cold_vs_published_per_query_schema"].values())
    return out


# --------------------------------------------------------------------------- #
# Part 2: synthetic workload
# --------------------------------------------------------------------------- #

def part_workload(scratch, n_products=2000):
    from farsight.database import load_rows
    from experiments.workload import all_queries, generate_data, make_schema

    counter = EnrichmentCounter()
    schema = make_schema(counter)
    prods, revs = generate_data(n_products=n_products, seed=SEED)
    qs = all_queries()
    qids = [q.name for q in qs]
    queries = {q.name: q for q in qs}

    def make_engine():
        e = Engine()
        create_schema(e, schema, text_virtual={("PRODUCTS", "DEFECT_LEVEL")})
        load_rows(e, schema.relation("PRODUCTS"), prods)
        load_rows(e, schema.relation("REVIEWS"), revs)
        return e

    config = {
        "dataset": "synthetic structural workload (experiments/workload.py)",
        "n_products": len(prods), "n_reviews": len(revs),
        "total_virtual_cells": len(prods) + len(revs),
        "batch_size": BATCH_SIZE, "seed": SEED,
        "allocator": ALLOCATOR_LABEL,
        "backend": "duckdb",
        "queries": {q.name: {"referenced_virtual":
                             [f"{a.relation}.{a.name}" for a in q.referenced_virtual(schema)]}
                    for q in qs},
    }
    return assemble("workload", config, qids, queries, make_engine, schema, counter)


# --------------------------------------------------------------------------- #
# Part 3: iPDB SemanticMovies
# --------------------------------------------------------------------------- #

def part_ipdb(scratch):
    import experiments.ipdb_semanticmovies as ip

    for f in ("movie.csv", "review.csv", "movie_info.csv", "info_type.csv"):
        if not os.path.exists(os.path.join(ip.DATA, f)):
            raise SystemExit(f"BLOCKED: missing {os.path.join(ip.DATA, f)}")
    ip.build_staging()
    gold_genre, gold_lang, gold_neg = ip.load_gold()
    counter = EnrichmentCounter()
    schema, text_real = ip.build_schema(counter, gold_genre, gold_lang, gold_neg)

    qids = ["q1", "q2", "q3", "q4", "FV2", "FV3"]
    queries = {qid: ip.QUERIES[qid] for qid in qids}

    def make_engine():
        return ip.make_engine(schema, text_real)

    ref = ip.reference_answers()

    def extra_check(offline_answers):
        out = {}
        for qid in qids:
            ok = ip.norm(offline_answers[qid]) == ip.norm(ref[qid])
            assert ok, f"{qid}: offline answer != iPDB reference SQL"
            out[qid] = {"reference_sql_rows": len(ref[qid]),
                        "offline_matches_reference_sql": ok}
        return out

    config = {
        "dataset": "iPDB SemanticMovies (public dump, full)",
        "n_movies": len(gold_genre), "n_reviews": len(gold_neg),
        "total_virtual_cells": 2 * len(gold_genre) + len(gold_neg),
        "batch_size": BATCH_SIZE, "seed": SEED,
        "allocator": ALLOCATOR_LABEL,
        "backend": "duckdb",
        "oracle": "gold labels (movie.genre, movie.lang, review.sentiment) via "
                  "counted deterministic dict lookup, as in "
                  "experiments/ipdb_semanticmovies.py",
        "skipped": {"FV1": "skipped per spec (47,854 cold calls, ~80s/run)",
                    "q4sf": "variant of q4, not part of the requested sequence",
                    "q2_0/q5/q6/q7": "out of fragment"},
        "queries": {qid: {"shape": ip.SHAPES[qid],
                          "referenced_virtual":
                          [f"{a.relation}.{a.name}"
                           for a in queries[qid].referenced_virtual(schema)]}
                    for qid in qids},
    }
    return assemble("ipdb", config, qids, queries, make_engine, schema, counter,
                    extra_check=extra_check)


PARTS = {"sembench": part_sembench, "workload": part_workload, "ipdb": part_ipdb}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=sorted(PARTS))
    ap.add_argument("--scratch", default=os.environ.get("REUSE_SCRATCH", "/tmp"))
    ap.add_argument("--out-dir", default=RESULTS_DIR)
    args = ap.parse_args()
    t0 = time.time()
    out = PARTS[args.part](args.scratch)
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"reuse_{args.part}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[{args.part}] done in {time.time()-t0:.1f}s -> {path}")


if __name__ == "__main__":
    main()
