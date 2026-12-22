"""clairvoyant: Amazon ML rows + AG News DISTINCT (experiments/ml_enrichment_exp.py).

Reuse without touching the harness: ml_enrichment_exp.run_amazon /
run_categorical build the real schemas and queries and hand each one to the
module-local ``_run_query``. We swap that one function for our own, so every
schema, oracle, engine builder and Query is the harness's, unmodified.
"""
from __future__ import annotations

import os
import json, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from farsight import EnrichmentCounter, run_farsight, run_offline
import experiments.ml_enrichment_exp as H
from experiments.ml_dataset import load_agnews
from experiments.studies.clairvoyant_lib import CellRecorder, hindsight_redundancy, scalar

OUT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "results", "studies", "clairvoyant_ml.json")
BATCH, SEED = 64, 0            # run_farsight defaults, as ml_enrichment_exp uses
RECORDS = []


# ------------------------- minimum certificates ---------------------------- #

def cert_amazon_join(e, attr, op, val):
    cand = scalar(e, "SELECT COUNT(*) FROM REVIEWS r, PRODUCTS p "
                     "WHERE r.product_id = p.product_id AND p.num_ratings_real >= 500")
    ans = scalar(e, f"SELECT COUNT(*) FROM REVIEWS r, PRODUCTS p "
                    f"WHERE r.product_id = p.product_id AND p.num_ratings_real >= 500 "
                    f"AND r.{attr} {op} {val}")
    return {"formula": ("join, one virtual attribute on the many side: candidates are "
                        "the REVIEWS rows whose PRODUCTS partner passes the real "
                        "filter num_ratings_real >= 500 (the one side carries no "
                        "virtual cell, so no failing one-side cell can cover a group "
                        "of many-side rows). Every answer row needs its own cell "
                        "(it is also the predicate cell), and every excluded "
                        "candidate row needs one failing cell: its own."),
            "parts": {"candidate_rows": cand, "answer_rows": ans,
                      "failing_cells": cand - ans},
            "total": cand}


def cert_amazon_having(e, c=1.0):
    passing = scalar(e, f"SELECT COUNT(*) FROM (SELECT product_id FROM REVIEWS "
                        f"GROUP BY product_id HAVING SUM(is_complaint) > {c})")
    fail_cells = scalar(e, f"""
        SELECT COALESCE(SUM(m - {int(c)}), 0) FROM (
          SELECT product_id, COUNT(*) AS m FROM REVIEWS GROUP BY product_id
          HAVING SUM(is_complaint) <= {c})""")
    fail_groups = scalar(e, f"SELECT COUNT(*) FROM (SELECT product_id FROM REVIEWS "
                            f"GROUP BY product_id HAVING SUM(is_complaint) <= {c})")
    return {"formula": (f"HAVING SUM(is_complaint) > {c} over the {{0,1}} domain, group "
                        f"key projected: c+1 = {int(c)+1} one-cells per passing group; "
                        f"for a failing group of size m, m - c = m - {int(c)} zero-cells "
                        f"(the unrevealed cell can add at most 1, so the sum is still "
                        f"<= {c})"),
            "parts": {"passing_groups": passing, "failing_groups": fail_groups,
                      "one_cells": (int(c) + 1) * passing,
                      "zero_cells": int(fail_cells)},
            "total": (int(c) + 1) * passing + int(fail_cells)}


def cert_amazon_conj(e):
    cand = scalar(e, "SELECT COUNT(*) FROM REVIEWS")
    ans = scalar(e, "SELECT COUNT(*) FROM REVIEWS WHERE is_complaint = 1 AND pred_rating <= 2.0")
    return {"formula": ("two-conjunct conjunction on one relation, no real predicate: "
                        "every cell on an answer row (both conjuncts) + one failing "
                        "cell per excluded candidate row (all REVIEWS rows are "
                        "candidates)"),
            "parts": {"candidate_rows": cand, "answer_rows": ans,
                      "answer_cells": 2 * ans, "failing_cells": cand - ans},
            "total": 2 * ans + (cand - ans)}


def cert_distinct(e, rel, attr, where=""):
    w = f" WHERE {where}" if where else ""
    n = scalar(e, f"SELECT COUNT(DISTINCT {attr}) FROM {rel}{w}")
    surviving = scalar(e, f"SELECT COUNT(*) FROM {rel}{w}")
    return {"formula": ("DISTINCT: one cell per distinct value present among the "
                        "surviving rows" + (f" ({where})" if where else "")),
            "parts": {"surviving_rows": surviving, "distinct_values_present": n},
            "total": n}


CERT = {
    "amazon_join_complaints": lambda e: cert_amazon_join(e, "is_complaint", "=", "1"),
    "amazon_join_lowpred": lambda e: cert_amazon_join(e, "pred_rating", "<=", "3.0"),
    "amazon_having_complaints": cert_amazon_having,
    "amazon_conjunctive_copredicate": cert_amazon_conj,
    "AG-News_distinct_topic": lambda e: cert_distinct(e, "DOCS", "topic"),
    "AG-News_distinct_topic_long": lambda e: cert_distinct(e, "DOCS", "topic", "n_words >= 30"),
}

BUDGET = {"amazon_having_complaints": 900.0}


def my_run_query(make_engine, query, schema, counter, backend):
    """Drop-in for ml_enrichment_exp._run_query: Offline + Farsight only, plus the
    two clairvoyant metrics. Returns the (calls, exact) shape the harness expects."""
    if query.name not in CERT:
        print(f"  skip {query.name}", flush=True)
        return ({k: {"calls": 0, "iters": 0, "rows": 0, "wall_s": 0.0, "mean_call_ms": 0.0}
                 for k in ("Offline", "Naive", "OperatorPipeline", "Farsight")}, True)
    t_q = time.perf_counter()
    print(f"=== {query.name} ===", flush=True)
    rec = CellRecorder()
    wschema = rec.wrap(schema)

    e = make_engine(); counter.reset(); backend.cache.clear()
    off = run_offline(e, query, schema, counter)
    cert = CERT[query.name](e)

    e2 = make_engine(); counter.reset(); rec.reset(); rec.on = True
    far = run_farsight(e2, query, wschema, counter, batch_size=BATCH, seed=SEED)
    rec.on = False
    e2.close()
    exact = far.answer == off.answer
    assert exact, f"{query.name}: Farsight answer != Offline"
    cells = list(rec.cells)
    assert len(cells) == far.enrich_count

    hs = hindsight_redundancy(e, query, wschema, cells, seed=7, label=query.name,
                              budget_s=BUDGET.get(query.name, 600.0))
    e.close()
    RECORDS.append({
        "query": query.name, "offline_cells": off.enrich_count,
        "farsight_cells": far.enrich_count, "farsight_per_attr": dict(far.counts),
        "farsight_iterations": far.iterations, "answer_rows": len(far.answer),
        "answer_equals_offline": exact, "certificate": cert,
        "gap_cells": far.enrich_count - cert["total"],
        "gap_fraction_of_farsight": (far.enrich_count - cert["total"]) / far.enrich_count
        if far.enrich_count else None,
        "hindsight": hs, "wall_s": round(time.perf_counter() - t_q, 2)})
    r = RECORDS[-1]
    print(f"  farsight={r['farsight_cells']} cert={cert['total']} gap={r['gap_cells']} "
          f"redundant={hs['hindsight_redundant']}/{hs['evaluated']} "
          f"({hs['hindsight_redundant_fraction']:.3f}) [{r['wall_s']}s]", flush=True)
    calls = {k: {"calls": 0, "iters": 0, "rows": 0, "wall_s": 0.0, "mean_call_ms": 0.0}
             for k in ("Offline", "Naive", "OperatorPipeline", "Farsight")}
    calls["Offline"]["calls"] = off.enrich_count
    calls["Farsight"].update({"calls": far.enrich_count, "iters": far.iterations,
                              "rows": len(far.answer)})
    return calls, exact


def main():
    t0 = time.perf_counter()
    H._run_query = my_run_query
    H.run_amazon(4000, 1000, 500, False, [])
    H.run_categorical(load_agnews, [])
    out = {"config": {"batch_size": BATCH, "seed": SEED,
                      "n_reviews": 4000, "n_train": 1000, "popular_threshold": 500,
                      "source": "experiments/ml_enrichment_exp.py defaults"},
           "queries": {r["query"]: r for r in RECORDS},
           "wall_s_total": round(time.perf_counter() - t0, 2)}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
