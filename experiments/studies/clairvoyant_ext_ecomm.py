"""clairvoyant extension: SemBench e-commerce (experiments/sembench_ecomm.py).

Full reuse: the harness's own load_gold / build_schema / specs. One Offline
engine per query (each query declares its own rel_fields, hence its own schema),
as the harness does.

Certificates: rule C (conjunction on one relation) for the conjunctive
selections and the emitted maps, and rule P (every referenced cell on an answer
row) for the self-join Q7, whose participation claim is CHECKED against the
answer. Q10 and Q11 join on VIRTUAL keys: excluding a row there can require
proving that no partner exists, which is not an instance of any rule the first
clairvoyant run used, so they get hindsight redundancy only and certificate =
null.
"""
from __future__ import annotations

import os
import json, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from farsight import Engine, EnrichmentCounter, run_farsight, run_offline
from farsight.database import create_schema, load_rows

import experiments.sembench_ecomm as E
from experiments.studies.clairvoyant_lib import CellRecorder, hindsight_redundancy, scalar
from experiments.studies.clairvoyant_ext_lib import cert_all_on_answer_rows, cert_conjunction

OUT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "results", "studies", "clairvoyant_ext_ecomm.json")
BUDGET_S = 240.0
RECORDS = []

NO_CERT = {
    "Q10": ("joins three relations on VIRTUAL (colour, brand) keys: excluding a row "
            "can require proving that no partner survives on the other side, a cover "
            "rule the first clairvoyant run never needed. No certificate formula."),
    "Q11": ("four-way chain join on a VIRTUAL brand key: same reason as Q10."),
}


def run_one(spec, rows, gold, domains, counter):
    qid = spec["qid"]
    t0 = time.perf_counter()
    print(f"=== ecommerce/{qid} ===", flush=True)
    schema = E.build_schema(counter, gold, domains, spec["rel_fields"])
    rec = CellRecorder()
    wschema = rec.wrap(schema)

    def make_engine(sch):
        e = Engine()
        create_schema(e, sch)
        for rel in sch.relations:
            load_rows(e, rel, rows)
        return e

    q = spec["query"]
    e = make_engine(schema)
    counter.reset()
    off = run_offline(e, q, schema, counter)

    if qid in NO_CERT:
        cert = None
    elif qid == "Q7":
        left = {str(a[0]).split("-")[0] for a in off.answer}
        n_left = scalar(e, "SELECT COUNT(*) FROM P1 WHERE price <= 500")
        assert len(left) == n_left, (f"Q7: {len(left)} P1 rows carry an answer row but "
                                     f"{n_left} pass the real filter")
        cert = cert_all_on_answer_rows(
            e, q, schema, {"P1": n_left, "P2": n_left},
            "the self-join has no id inequality, so every price <= 500 row matches "
            "itself and therefore carries an answer row; both of its virtual join "
            f"keys are read on both copies (checked: {n_left} distinct P1 ids appear "
            "in the answer)")
    else:
        cert = cert_conjunction(e, q, schema)

    e2 = make_engine(wschema)
    counter.reset(); rec.reset(); rec.on = True
    far = run_farsight(e2, q, wschema, counter, batch_size=E.BATCH_SIZE, seed=E.SEED)
    rec.on = False; e2.close()
    exact = far.answer == off.answer
    assert exact, f"{qid}: Farsight answer != Offline"
    cells = list(rec.cells)
    assert len(cells) == far.enrich_count

    hs = hindsight_redundancy(e, q, wschema, cells, seed=7, label=f"ecomm/{qid}",
                              budget_s=BUDGET_S)
    e.close()
    r = {"query": qid, "group": "ecommerce", "lever": spec["lever"],
         "offline_cells": off.enrich_count, "farsight_cells": far.enrich_count,
         "farsight_per_attr": dict(far.counts),
         "farsight_iterations": far.iterations, "answer_rows": len(far.answer),
         "answer_equals_offline": exact,
         "certificate": cert,
         "certificate_note": NO_CERT.get(qid, ""),
         "gap_cells": None if cert is None else far.enrich_count - cert["total"],
         "gap_fraction_of_farsight":
             None if cert is None else (far.enrich_count - cert["total"]) / far.enrich_count,
         "hindsight": hs, "wall_s": round(time.perf_counter() - t0, 2)}
    RECORDS.append(r)
    ct = "n/a" if cert is None else cert["total"]
    print(f"  F={far.enrich_count} cert={ct} gap={r['gap_cells']} "
          f"red={hs['hindsight_redundant']}/{hs['evaluated']} "
          f"({hs['hindsight_redundant_fraction']:.3f}) [{r['wall_s']}s]", flush=True)
    with open(OUT, "w") as f:
        json.dump({"queries": {x["query"]: x for x in RECORDS}}, f, indent=1)


def main():
    t0 = time.perf_counter()
    rows, gold, domains = E.load_gold()
    counter = EnrichmentCounter()
    order = ["Q14", "Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q12", "Q7", "Q13", "Q10", "Q11"]
    by_id = {s["qid"]: s for s in E.specs(domains)}
    for qid in order:
        run_one(by_id[qid], rows, gold, domains, counter)
    out = {"config": {"batch_size": E.BATCH_SIZE, "seed": E.SEED,
                      "n_products": len(rows),
                      "hindsight_budget_s": BUDGET_S,
                      "source": "experiments/sembench_ecomm.py"},
           "queries": {x["query"]: x for x in RECORDS},
           "wall_s_total": round(time.perf_counter() - t0, 2)}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
