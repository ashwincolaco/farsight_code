"""clairvoyant: ABCD rows (experiments/uqe_labelhiding.py).

Full reuse: uqe_labelhiding.run_abcd builds every schema, engine and Query and
hands each to a ``runner`` callback; we pass our own runner.
"""
from __future__ import annotations

import os
import json, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from farsight import EnrichmentCounter, run_farsight, run_offline
import experiments.uqe_labelhiding as H
from experiments.studies.clairvoyant_lib import CellRecorder, hindsight_redundancy, scalar

OUT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "results", "studies", "clairvoyant_abcd.json")
RECORDS = []


def cert_conj(e, cand_where, ans_where, n_conj):
    cand = scalar(e, f"SELECT COUNT(*) FROM CONVOS WHERE {cand_where}")
    ans = scalar(e, f"SELECT COUNT(*) FROM CONVOS WHERE {ans_where}")
    return {"formula": (f"conjunction of {n_conj} virtual predicate(s) under a real "
                        f"predicate: candidates are the rows passing the real "
                        f"predicate ({cand_where}); every cell on an answer row "
                        f"({n_conj} per row) + one failing cell per excluded "
                        f"candidate row"),
            "parts": {"candidate_rows": cand, "answer_rows": ans,
                      "answer_cells": n_conj * ans, "failing_cells": cand - ans},
            "total": n_conj * ans + (cand - ans)}


def cert_abcd_having(e, c=25.0):
    passing = scalar(e, f"SELECT COUNT(*) FROM (SELECT member_level FROM CONVOS "
                        f"GROUP BY member_level HAVING SUM(is_account) > {c})")
    fail_cells = scalar(e, f"""SELECT COALESCE(SUM(m - {int(c)}), 0) FROM (
        SELECT member_level, COUNT(*) AS m FROM CONVOS GROUP BY member_level
        HAVING SUM(is_account) <= {c})""")
    fail_groups = scalar(e, f"SELECT COUNT(*) FROM (SELECT member_level FROM CONVOS "
                            f"GROUP BY member_level HAVING SUM(is_account) <= {c})")
    return {"formula": (f"HAVING SUM(is_account) > {c} over the {{0,1}} domain, group "
                        f"key projected: c+1 = {int(c)+1} one-cells per passing group; "
                        f"for a failing group of size m, m - c zero-cells"),
            "parts": {"passing_groups": passing, "failing_groups": fail_groups,
                      "one_cells": (int(c) + 1) * passing,
                      "zero_cells": int(fail_cells)},
            "total": (int(c) + 1) * passing + int(fail_cells)}


def cert_distinct(e, col):
    n = scalar(e, f"SELECT COUNT(DISTINCT {col}) FROM CONVOS")
    return {"formula": "DISTINCT: one cell per distinct value present among surviving rows",
            "parts": {"surviving_rows": scalar(e, "SELECT COUNT(*) FROM CONVOS"),
                      "distinct_values_present": n},
            "total": n}


CERT = {
    "abcd_a_conj": lambda e: cert_conj(e, "member_level = 'guest'",
                                       "member_level = 'guest' AND flow = 'product_defect'", 1),
    "abcd_a2_copred": lambda e: cert_conj(
        e, "member_level = 'guest'",
        "member_level = 'guest' AND flow = 'product_defect' AND subflow = 'return_size'", 2),
    "abcd_b_having": cert_abcd_having,
    "abcd_c_distinct": lambda e: cert_distinct(e, "flow"),
    "abcd_c2_distinct_subflow": lambda e: cert_distinct(e, "subflow"),
}


def runner(qid, dataset, make_engine, schema, q, counter, gold_con, gold_sql,
           lever="", note=""):
    t_q = time.perf_counter()
    print(f"=== {qid} ===", flush=True)
    rec = CellRecorder()
    wschema = rec.wrap(schema)
    e = make_engine(); counter.reset()
    off = run_offline(e, q, schema, counter)
    cert = CERT[qid](e)
    e2 = make_engine(); counter.reset(); rec.reset(); rec.on = True
    far = run_farsight(e2, q, wschema, counter, batch_size=H.BATCH_SIZE, seed=H.SEED)
    rec.on = False; e2.close()
    exact = far.answer == off.answer
    assert exact, f"{qid}: Farsight answer != Offline"
    cells = list(rec.cells)
    assert len(cells) == far.enrich_count
    hs = hindsight_redundancy(e, q, wschema, cells, seed=7, label=qid, budget_s=420.0)
    e.close()
    RECORDS.append({"query": qid, "lever": lever, "offline_cells": off.enrich_count,
                    "farsight_cells": far.enrich_count,
                    "farsight_per_attr": dict(far.counts),
                    "farsight_iterations": far.iterations,
                    "answer_rows": len(far.answer), "answer_equals_offline": exact,
                    "certificate": cert,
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


def main():
    t0 = time.perf_counter()
    counter = EnrichmentCounter()
    meta = H.run_abcd(counter, runner)
    out = {"config": {"batch_size": H.BATCH_SIZE, "seed": H.SEED, "dataset": meta,
                      "source": "experiments/uqe_labelhiding.py"},
           "queries": {x["query"]: x for x in RECORDS},
           "wall_s_total": round(time.perf_counter() - t0, 2)}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
