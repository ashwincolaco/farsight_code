"""clairvoyant: iPDB SemanticMovies FV2 and FV3 (experiments/ipdb_semanticmovies.py).

Full reuse: QUERIES, build_schema, make_engine, build_staging, load_gold.
One Offline engine serves both queries (same data, same fully materialized
state), so the 101,763-cell Offline pass is paid once.
"""
from __future__ import annotations

import os
import json, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from farsight import EnrichmentCounter, run_farsight, run_offline
from experiments.ipdb_semanticmovies import (
    BATCH_SIZE, QUERIES, SEED, build_schema, build_staging, load_gold, make_engine,
)
from experiments.studies.clairvoyant_lib import CellRecorder, hindsight_redundancy, scalar

OUT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "results", "studies", "clairvoyant_ipdb.json")
HINDSIGHT_BUDGET_S = 330.0


def cert_having_max_bool(e, where, group):
    """HAVING MAX(is_negative) > 0 over the {0,1} domain: one 1-cell per passing
    group; for a failing group every cell whose upper bound could exceed 0, and
    the declared domain_max is 1 for every cell, so that is all of them."""
    w = f" WHERE {where}" if where else ""
    passing = scalar(e, f"SELECT COUNT(*) FROM (SELECT {group} FROM REVIEW{w} "
                        f"GROUP BY {group} HAVING MAX(is_negative) > 0)")
    fail_cells = scalar(e, f"""
        SELECT COALESCE(SUM(m), 0) FROM (
          SELECT {group}, COUNT(*) AS m FROM REVIEW{w} GROUP BY {group}
          HAVING MAX(is_negative) <= 0)""")
    fail_groups = scalar(e, f"SELECT COUNT(*) FROM (SELECT {group} FROM REVIEW{w} "
                            f"GROUP BY {group} HAVING MAX(is_negative) <= 0)")
    return {"formula": (f"HAVING MAX(is_negative) > 0 grouped by {group}"
                        + (f" under the real filter {where}" if where else "")
                        + ", group key projected: one cell above 0 (a negative review) "
                          "per passing group; for a failing group every cell whose "
                          "a-priori upper bound could exceed 0. is_negative declares "
                          "domain_max = 1 and the workload carries no per-row bound, "
                          "so every cell of a failing group is in the certificate."),
            "parts": {"passing_groups": passing, "failing_groups": fail_groups,
                      "failing_group_cells": int(fail_cells)},
            "total": passing + int(fail_cells)}


CERT = {"FV2": lambda e: cert_having_max_bool(e, "is_top_critic = 1", "publication"),
        "FV3": lambda e: cert_having_max_bool(e, "", "movie_id")}


def main():
    t0 = time.perf_counter()
    build_staging()
    gg, gl, gn = load_gold()
    counter = EnrichmentCounter()
    base, text_real = build_schema(counter, gg, gl, gn)
    rec = CellRecorder()
    schema = rec.wrap(base)

    print("building offline (fully materialized) engine ...", flush=True)
    e = make_engine(schema, text_real); counter.reset()
    off2 = run_offline(e, QUERIES["FV2"], schema, counter)
    print(f"  offline cells={off2.enrich_count} ({time.perf_counter()-t0:.0f}s)", flush=True)
    off3 = run_offline(e, QUERIES["FV3"], schema, counter)   # state already full
    offline_cells = off2.enrich_count
    offs = {"FV2": off2, "FV3": off3}

    out = {"config": {"batch_size": BATCH_SIZE, "seed": SEED, "backend": "duckdb",
                      "offline_cells": offline_cells,
                      "hindsight_budget_s": HINDSIGHT_BUDGET_S,
                      "source": "experiments/ipdb_semanticmovies.py"},
           "queries": {}}

    for qid in ("FV2", "FV3"):
        t_q = time.perf_counter()
        q = QUERIES[qid]
        cert = CERT[qid](e)
        print(f"=== {qid} cert={cert['total']} {cert['parts']} ===", flush=True)
        e2 = make_engine(schema, text_real)
        counter.reset(); rec.reset(); rec.on = True
        far = run_farsight(e2, q, schema, counter, batch_size=BATCH_SIZE, seed=SEED)
        rec.on = False; e2.close()
        exact = far.answer == offs[qid].answer
        assert exact, f"{qid}: Farsight answer != Offline"
        cells = list(rec.cells)
        assert len(cells) == far.enrich_count
        hs = hindsight_redundancy(e, q, schema, cells, seed=7, label=qid,
                                  budget_s=HINDSIGHT_BUDGET_S)
        out["queries"][qid] = {
            "offline_cells": offline_cells, "farsight_cells": far.enrich_count,
            "farsight_per_attr": dict(far.counts),
            "farsight_iterations": far.iterations, "answer_rows": len(far.answer),
            "answer_equals_offline": exact, "certificate": cert,
            "gap_cells": far.enrich_count - cert["total"],
            "gap_fraction_of_farsight": (far.enrich_count - cert["total"]) / far.enrich_count,
            "hindsight": hs, "wall_s": round(time.perf_counter() - t_q, 2)}
        print(f"  {qid} F={far.enrich_count} cert={cert['total']} "
              f"gap={far.enrich_count-cert['total']} "
              f"red={hs['hindsight_redundant']}/{hs['evaluated']} "
              f"({hs['hindsight_redundant_fraction']:.3f}) [{out['queries'][qid]['wall_s']}s]",
              flush=True)
        with open(OUT, "w") as f:
            json.dump(out, f, indent=1)
    e.close()
    out["wall_s_total"] = round(time.perf_counter() - t0, 2)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
