"""clairvoyant extension: the two 20-Newsgroups DISTINCT queries of
experiments/ml_enrichment_exp.py, the arm of the Table 3 row
"AG News / 20 Newsgroups, distinct topics" the first clairvoyant run left out.

Same hook as experiments/studies/clairvoyant_ml.py: run_categorical builds the
schema, oracle, engine builder and Query and hands each to the module-local
``_run_query``, which we substitute.
"""
from __future__ import annotations

import os
import json, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from farsight import run_farsight, run_offline
import experiments.ml_enrichment_exp as H
from experiments.ml_dataset import load_20newsgroups
from experiments.studies.clairvoyant_lib import CellRecorder, hindsight_redundancy
from experiments.studies.clairvoyant_ext_lib import cert_distinct

OUT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "results", "studies", "clairvoyant_ext_ml.json")
BATCH, SEED = 64, 0
RECORDS = []

CERT = {
    "20-Newsgroups_distinct_topic": lambda e: cert_distinct(e, "DOCS", "topic"),
    "20-Newsgroups_distinct_topic_long": lambda e: cert_distinct(
        e, "DOCS", "topic", "n_words >= 30"),
}


def my_run_query(make_engine, query, schema, counter, backend):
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
    rec.on = False; e2.close()
    exact = far.answer == off.answer
    assert exact, f"{query.name}: Farsight answer != Offline"
    cells = list(rec.cells)
    assert len(cells) == far.enrich_count

    hs = hindsight_redundancy(e, query, wschema, cells, seed=7, label=query.name,
                              budget_s=600.0)
    e.close()
    RECORDS.append({
        "query": query.name, "group": "ml", "offline_cells": off.enrich_count,
        "farsight_cells": far.enrich_count, "farsight_per_attr": dict(far.counts),
        "farsight_iterations": far.iterations, "answer_rows": len(far.answer),
        "answer_equals_offline": exact, "certificate": cert,
        "gap_cells": far.enrich_count - cert["total"],
        "gap_fraction_of_farsight": (far.enrich_count - cert["total"]) / far.enrich_count,
        "hindsight": hs, "wall_s": round(time.perf_counter() - t_q, 2)})
    r = RECORDS[-1]
    print(f"  F={r['farsight_cells']} cert={cert['total']} gap={r['gap_cells']} "
          f"red={hs['hindsight_redundant']}/{hs['evaluated']} "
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
    H.run_categorical(load_20newsgroups, [], n_train=8000)
    out = {"config": {"batch_size": BATCH, "seed": SEED, "n_train": 8000,
                      "source": "experiments/ml_enrichment_exp.py run_categorical"},
           "queries": {r["query"]: r for r in RECORDS},
           "wall_s_total": round(time.perf_counter() - t0, 2)}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
