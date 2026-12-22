"""clairvoyant extension: AirDialogue (experiments/uqe_labelhiding.py, 361,822
dialogues), the three Table 3 AirDialogue rows.

Full reuse: uqe_labelhiding.run_airdialogue builds every schema, engine and
Query and hands each to a ``runner`` callback; we pass our own runner, exactly
as experiments/studies/clairvoyant_abcd.py does for ABCD.
"""
from __future__ import annotations

import os
import json, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from farsight import EnrichmentCounter, run_farsight, run_offline
import experiments.uqe_labelhiding as H
from experiments.studies.clairvoyant_lib import CellRecorder, hindsight_redundancy
from experiments.studies.clairvoyant_ext_lib import (
    cert_conjunction, cert_distinct, cert_having_sum_bool,
)

OUT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "results", "studies", "clairvoyant_ext_air.json")
BUDGET_S = 600.0
RECORDS = []

CERT = {
    "air_a_conj": lambda e, q, s: cert_conjunction(
        e, q, s, extra_note="did is a real column, so an answer row needs only its "
                            "own status cell and every excluded DFW row needs its own"),
    "air_b_having": lambda e, q, s: cert_having_sum_bool(
        e, "DIALOGUES", "dep_airport", "is_book", 100.0),
    "air_c_distinct": lambda e, q, s: cert_distinct(e, "DIALOGUES", "status"),
}


def runner(qid, dataset, make_engine, schema, q, counter, gold_con, gold_sql,
           lever="", note=""):
    t_q = time.perf_counter()
    print(f"=== {qid} ===", flush=True)
    rec = CellRecorder()
    wschema = rec.wrap(schema)

    e = make_engine(); counter.reset()
    off = run_offline(e, q, schema, counter)
    print(f"  offline cells={off.enrich_count} ({time.perf_counter()-t_q:.0f}s)", flush=True)
    cert = CERT[qid](e, q, schema)
    print(f"  cert={cert['total']} {cert['parts']}", flush=True)

    e2 = make_engine(); counter.reset(); rec.reset(); rec.on = True
    far = run_farsight(e2, q, wschema, counter, batch_size=H.BATCH_SIZE, seed=H.SEED)
    rec.on = False; e2.close()
    exact = far.answer == off.answer
    assert exact, f"{qid}: Farsight answer != Offline"
    cells = list(rec.cells)
    assert len(cells) == far.enrich_count

    hs = hindsight_redundancy(e, q, wschema, cells, seed=7, label=qid,
                              budget_s=BUDGET_S)
    e.close()
    RECORDS.append({
        "query": qid, "group": "airdialogue", "lever": lever,
        "offline_cells": off.enrich_count, "farsight_cells": far.enrich_count,
        "farsight_per_attr": dict(far.counts),
        "farsight_iterations": far.iterations, "answer_rows": len(far.answer),
        "answer_equals_offline": exact, "certificate": cert,
        "gap_cells": far.enrich_count - cert["total"],
        "gap_fraction_of_farsight": (far.enrich_count - cert["total"]) / far.enrich_count,
        "hindsight": hs, "wall_s": round(time.perf_counter() - t_q, 2)})
    r = RECORDS[-1]
    print(f"  F={r['farsight_cells']} cert={cert['total']} gap={r['gap_cells']} "
          f"red={hs['hindsight_redundant']}/{hs['evaluated']} "
          f"({hs['hindsight_redundant_fraction']:.3f}) [{r['wall_s']}s]", flush=True)
    with open(OUT, "w") as f:
        json.dump({"queries": {x["query"]: x for x in RECORDS}}, f, indent=1)


def main():
    t0 = time.perf_counter()
    counter = EnrichmentCounter()
    meta = H.run_airdialogue(counter, 0, runner)
    out = {"config": {"batch_size": H.BATCH_SIZE, "seed": H.SEED, "dataset": meta,
                      "hindsight_budget_s": BUDGET_S,
                      "source": "experiments/uqe_labelhiding.py"},
           "queries": {x["query"]: x for x in RECORDS},
           "wall_s_total": round(time.perf_counter() - t0, 2)}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
