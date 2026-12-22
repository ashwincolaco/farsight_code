"""clairvoyant: SemBench medical Q5 (experiments/sembench_medical_full.py).

Reuses the harness's load_patients / make_va / build_schema / make_engine_fn and
restates Q5 exactly as sembench_medical_full.main does (the harness builds its
queries inline in main, so there is no query object to import). Runs both the
proportional allocator (Equation 1) and selective-first
(experiments/ipdb_alloc_followup.allocate_selective_first).
"""
from __future__ import annotations

import os
import json, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from farsight import EnrichmentCounter, run_farsight, run_offline
from farsight.schema import Predicate, Query
from experiments.sembench_medical_full import (
    AUDIO_ABNORMAL_NORMALSET, XRAY_ABNORMAL_NORMALSET, BATCH, SEED,
    build_schema, load_patients, make_engine_fn, make_va,
)
from experiments.ipdb_alloc_followup import allocate_selective_first
from farsight.allocate import allocate_budget
from experiments.studies.clairvoyant_lib import CellRecorder, hindsight_redundancy, scalar

OUT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "results", "studies", "clairvoyant_medical.json")


def main():
    t0 = time.perf_counter()
    rows, gold = load_patients()
    counter = EnrichmentCounter()
    base = build_schema([
        make_va("audio_abnormal", counter,
                lambda p: gold["audio"][p] not in AUDIO_ABNORMAL_NORMALSET),
        make_va("xray_abnormal", counter,
                lambda p: gold["xray"][p] not in XRAY_ABNORMAL_NORMALSET)])
    rec = CellRecorder()
    schema = rec.wrap(base)
    q = Query("medical_q5", ("PATIENTS",), predicates=(
        Predicate("PATIENTS", "smoking_history", "=", "Never", is_virtual=False),
        Predicate("PATIENTS", "audio_abnormal", "=", 1, is_virtual=True),
        Predicate("PATIENTS", "xray_abnormal", "=", 1, is_virtual=True)),
        select="PATIENTS.patient_id")
    make_engine = make_engine_fn(schema, rows)

    e = make_engine(); counter.reset()
    off = run_offline(e, q, schema, counter)
    cand = scalar(e, "SELECT COUNT(*) FROM PATIENTS WHERE smoking_history = 'Never'")
    ans = scalar(e, "SELECT COUNT(*) FROM PATIENTS WHERE smoking_history = 'Never' "
                    "AND audio_abnormal = 1 AND xray_abnormal = 1")
    cert = {"formula": ("two-conjunct conjunction on one relation under a real "
                        "predicate: candidates are the never-smokers; every cell on "
                        "an answer row (both modalities) + one failing cell per "
                        "excluded candidate row"),
            "parts": {"candidate_rows": cand, "answer_rows": ans,
                      "answer_cells": 2 * ans, "failing_cells": cand - ans},
            "total": 2 * ans + (cand - ans)}
    print(f"offline={off.enrich_count} cand={cand} ans={ans} cert={cert['total']}", flush=True)

    out = {"config": {"batch_size": BATCH, "seed": SEED, "patients": len(rows),
                      "never_smokers": cand,
                      "source": "experiments/sembench_medical_full.py"},
           "certificate": cert, "offline_cells": off.enrich_count, "runs": {}}

    for label, alloc in (("proportional (Eq. 1, paper config)", allocate_budget),
                         ("selective-first", allocate_selective_first)):
        t_q = time.perf_counter()
        e2 = make_engine(); counter.reset(); rec.reset(); rec.on = True
        far = run_farsight(e2, q, schema, counter, batch_size=BATCH, seed=SEED,
                           allocator=alloc)
        rec.on = False; e2.close()
        exact = far.answer == off.answer
        assert exact, f"{label}: Farsight answer != Offline"
        cells = list(rec.cells)
        assert len(cells) == far.enrich_count
        hs = hindsight_redundancy(e, q, schema, cells, seed=7, label=label, budget_s=900.0)
        out["runs"][label] = {
            "farsight_cells": far.enrich_count, "farsight_per_attr": dict(far.counts),
            "farsight_iterations": far.iterations, "answer_rows": len(far.answer),
            "answer_equals_offline": exact,
            "gap_cells": far.enrich_count - cert["total"],
            "gap_fraction_of_farsight": (far.enrich_count - cert["total"]) / far.enrich_count,
            "hindsight": hs, "wall_s": round(time.perf_counter() - t_q, 2)}
        print(f"  [{label}] F={far.enrich_count} cert={cert['total']} "
              f"gap={far.enrich_count-cert['total']} "
              f"red={hs['hindsight_redundant']}/{hs['evaluated']} "
              f"({hs['hindsight_redundant_fraction']:.3f})", flush=True)
    e.close()
    out["wall_s_total"] = round(time.perf_counter() - t0, 2)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
