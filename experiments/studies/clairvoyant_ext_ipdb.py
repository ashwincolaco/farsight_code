"""clairvoyant extension: the remaining iPDB SemanticMovies rows
(experiments/ipdb_semanticmovies.py) and FV1 under the RateRank allocator.

Full reuse: QUERIES, build_schema, make_engine, build_staging, load_gold, and
experiments.studies.adaptive_alloc.RateRank (the allocator whose 3,305-cell FV1
run is in results/studies/alloc_followup.json part1_raterank_ipdb_fv1). One
Offline engine serves every query, as experiments/studies/clairvoyant_ipdb.py
does.
"""
from __future__ import annotations

import os
import json, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from farsight import EnrichmentCounter, run_farsight, run_offline
from farsight.strategies import allocate_budget
from experiments.ipdb_semanticmovies import (
    BATCH_SIZE, QUERIES, SEED, build_schema, build_staging, load_gold, make_engine,
)
from experiments.studies.adaptive_alloc import RateRank
from experiments.studies.clairvoyant_lib import CellRecorder, hindsight_redundancy, scalar
from experiments.studies.clairvoyant_ext_lib import (
    cert_all_on_answer_rows, cert_conjunction, cert_join_many_side, cert_join_one_many,
)

OUT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "results", "studies", "clairvoyant_ext_ipdb.json")
BUDGET_S = 300.0
RECORDS = []


def main():
    t0 = time.perf_counter()
    build_staging()
    gg, gl, gn = load_gold()
    counter = EnrichmentCounter()
    base, text_real = build_schema(counter, gg, gl, gn)
    rec = CellRecorder()
    schema = rec.wrap(base)

    print("building the offline (fully materialized) engine ...", flush=True)
    e = make_engine(schema, text_real); counter.reset()
    off_first = run_offline(e, QUERIES["FV1"], schema, counter)
    offline_cells = off_first.enrich_count
    print(f"  offline cells={offline_cells} ({time.perf_counter()-t0:.0f}s)", flush=True)

    n_plot_movies = scalar(e, "SELECT COUNT(DISTINCT m.id) FROM MOVIE m "
                              "JOIN MOVIE_INFO mi ON m.id = mi.movie_id "
                              "JOIN INFO_TYPE it ON mi.info_type_id = it.id "
                              "WHERE it.info = 'plot'")

    CERT = {
        "FV1": lambda: cert_join_one_many(
            e, "MOVIE", "id", "lang", "Hindi", "REVIEW", "movie_id", "is_negative", 1.0),
        "q4": lambda: cert_join_many_side(
            e, "MOVIE", "id", "p.title = 'Titanic'", "REVIEW", "movie_id",
            "is_negative", 1.0),
        "q3": lambda: cert_conjunction(
            e, QUERIES["q3"], schema,
            extra_note="lang is projected on every row, so every cell is on an "
                       "answer row"),
        "q1": lambda: cert_all_on_answer_rows(
            e, QUERIES["q1"], schema, {"MOVIE": n_plot_movies},
            "genre is projected and every movie with a plot row carries an answer "
            f"row ({n_plot_movies} movies)"),
        "q2": lambda: cert_all_on_answer_rows(
            e, QUERIES["q2"], schema, {"MOVIE": n_plot_movies},
            "genre is projected and every movie with a plot row carries an answer "
            f"row ({n_plot_movies} movies)"),
    }

    plan = [("FV1_rate_rank", "FV1", lambda: RateRank("rate_rank"),
             "experiments.studies.adaptive_alloc.RateRank"),
            ("q3", "q3", lambda: allocate_budget, "allocate_budget (proportional, Eq. 1)"),
            ("q4", "q4", lambda: allocate_budget, "allocate_budget (proportional, Eq. 1)"),
            ("q1", "q1", lambda: allocate_budget, "allocate_budget (proportional, Eq. 1)"),
            ("q2", "q2", lambda: allocate_budget, "allocate_budget (proportional, Eq. 1)"),
            ("FV1_proportional", "FV1", lambda: allocate_budget,
             "allocate_budget (proportional, Eq. 1)")]

    for label, qid, mk_alloc, alloc_name in plan:
        t_q = time.perf_counter()
        print(f"=== ipdb/{label} ===", flush=True)
        q = QUERIES[qid]
        counter.reset()
        off = run_offline(e, q, schema, counter)   # state already full: final query only
        cert = CERT[qid]()
        print(f"  cert={cert['total']} {cert['parts']}", flush=True)
        e2 = make_engine(schema, text_real)
        counter.reset(); rec.reset(); rec.on = True
        far = run_farsight(e2, q, schema, counter, batch_size=BATCH_SIZE, seed=SEED,
                           allocator=mk_alloc())
        rec.on = False; e2.close()
        exact = far.answer == off.answer
        assert exact, f"{label}: Farsight answer != Offline"
        cells = list(rec.cells)
        assert len(cells) == far.enrich_count
        hs = hindsight_redundancy(e, q, schema, cells, seed=7, label=label,
                                  budget_s=BUDGET_S)
        RECORDS.append({
            "query": label, "group": "ipdb", "query_id": qid, "allocator": alloc_name,
            "offline_cells": offline_cells, "farsight_cells": far.enrich_count,
            "farsight_per_attr": dict(far.counts),
            "farsight_iterations": far.iterations, "answer_rows": len(far.answer),
            "answer_equals_offline": exact, "certificate": cert,
            "gap_cells": far.enrich_count - cert["total"],
            "gap_fraction_of_farsight":
                (far.enrich_count - cert["total"]) / far.enrich_count,
            "hindsight": hs, "wall_s": round(time.perf_counter() - t_q, 2)})
        r = RECORDS[-1]
        print(f"  F={r['farsight_cells']} cert={cert['total']} gap={r['gap_cells']} "
              f"red={hs['hindsight_redundant']}/{hs['evaluated']} "
              f"({hs['hindsight_redundant_fraction']:.3f}) [{r['wall_s']}s]", flush=True)
        with open(OUT, "w") as f:
            json.dump({"queries": {x["query"]: x for x in RECORDS}}, f, indent=1)
    e.close()
    out = {"config": {"batch_size": BATCH_SIZE, "seed": SEED, "backend": "duckdb",
                      "offline_cells": offline_cells,
                      "hindsight_budget_s": BUDGET_S,
                      "source": "experiments/ipdb_semanticmovies.py"},
           "queries": {x["query"]: x for x in RECORDS},
           "wall_s_total": round(time.perf_counter() - t0, 2)}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
