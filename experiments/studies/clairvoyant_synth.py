"""clairvoyant: synthetic workload (experiments/workload.py, run.py config)."""
from __future__ import annotations

import json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from farsight import Engine, EnrichmentCounter, run_farsight, run_offline
from farsight.database import create_schema, load_rows
from experiments.workload import all_queries, generate_data, make_schema
from experiments.studies.clairvoyant_lib import CellRecorder, hindsight_redundancy, scalar

N_PRODUCTS, SEED, BATCH = 2000, 7, 64
OUT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "results", "studies", "clairvoyant_synth.json")


def load(engine, schema, products, reviews):
    create_schema(engine, schema, text_virtual={("PRODUCTS", "DEFECT_LEVEL")})
    load_rows(engine, schema.relation("PRODUCTS"), products)
    load_rows(engine, schema.relation("REVIEWS"), reviews)


# ---------------- minimum certificates (computed on the Offline state) ------ #

def cert_selection(e):
    cand = scalar(e, "SELECT COUNT(*) FROM REVIEWS WHERE LENGTH > 40")
    ans = scalar(e, "SELECT COUNT(*) FROM REVIEWS WHERE LENGTH > 40 AND NEGATIVITY > 0.9")
    return {"formula": ("selection: every cell on an answer row (NEGATIVITY is also "
                        "projected) + one failing NEGATIVITY cell per excluded "
                        "candidate row (candidates = rows passing the real "
                        "predicate LENGTH > 40)"),
            "parts": {"answer_row_cells": ans, "failing_cells": cand - ans},
            "total": cand}


def cert_join(e):
    q = ("FROM REVIEWS r, PRODUCTS p WHERE r.PID = p.PID AND p.PRICE > 9000 "
         "AND p.DEFECT_LEVEL = 'High'")
    one_fail = scalar(e, "SELECT COUNT(*) FROM PRODUCTS WHERE PRICE > 9000 "
                         "AND DEFECT_LEVEL <> 'High'")
    ans_rev = scalar(e, f"SELECT COUNT(*) {q} AND r.NEGATIVITY > 0.8")
    ans_prod = scalar(e, f"SELECT COUNT(DISTINCT p.PID) {q} AND r.NEGATIVITY > 0.8")
    many_fail = scalar(e, f"SELECT COUNT(*) {q} AND r.NEGATIVITY <= 0.8")
    tot = one_fail + ans_prod + ans_rev + many_fail
    return {"formula": ("join + conjunction: a failing DEFECT_LEVEL cell on a "
                        "PRODUCTS (one-side) row with PRICE > 9000 covers all its "
                        "REVIEWS rows, so count failing one-side rows once; under "
                        "PASSING one-side rows count each failing REVIEWS "
                        "NEGATIVITY cell; plus every cell on an answer row "
                        "(the answer reviews' NEGATIVITY and the distinct answer "
                        "products' DEFECT_LEVEL, both projected)"),
            "parts": {"failing_one_side_products": one_fail,
                      "answer_product_cells": ans_prod,
                      "answer_review_cells": ans_rev,
                      "failing_many_side_cells": many_fail},
            "total": tot}


def cert_having(e, c=0.95):
    passing = scalar(e, f"SELECT COUNT(*) FROM (SELECT PID FROM REVIEWS GROUP BY PID "
                        f"HAVING MAX(NEGATIVITY) > {c})")
    fail_cells = scalar(e, f"""
        SELECT COUNT(*) FROM REVIEWS r WHERE r.LENGTH / 50.0 > {c}
          AND r.PID IN (SELECT PID FROM REVIEWS GROUP BY PID HAVING MAX(NEGATIVITY) <= {c})""")
    fail_groups = scalar(e, f"SELECT COUNT(*) FROM (SELECT PID FROM REVIEWS GROUP BY PID "
                            f"HAVING MAX(NEGATIVITY) <= {c})")
    return {"formula": (f"HAVING MAX(NEGATIVITY) > {c}, group key projected: one cell "
                        f"above {c} per passing group; for a failing group every cell "
                        f"whose per-row a-priori upper bound could exceed {c}. The "
                        f"workload declares NEGATIVITY <= LENGTH/50 "
                        f"(workload.NEGATIVITY_ROW_BOUND_EXPR), so a failing group's "
                        f"certificate counts only its rows with LENGTH/50 > {c}"),
            "parts": {"passing_groups": passing, "failing_groups": fail_groups,
                      "failing_group_cells_within_bound": fail_cells},
            "total": passing + fail_cells,
            "note": ("the probes' HAVING witness uses the DECLARED domain_max = 1.0, "
                     "not this per-row bound; sqlsynth._topk_threshold_clause is the "
                     "only place row_bound_expr is read")}


def cert_topk(e, k=20):
    theta = scalar(e, f"SELECT NEGATIVITY FROM REVIEWS ORDER BY NEGATIVITY DESC NULLS LAST, "
                      f"RID LIMIT 1 OFFSET {k-1}")
    top = e.query_one_column(f"SELECT RID FROM REVIEWS ORDER BY NEGATIVITY DESC NULLS LAST, "
                             f"RID LIMIT {k}")
    ids = ",".join(str(int(r)) for r in top)
    others = scalar(e, f"SELECT COUNT(*) FROM REVIEWS WHERE RID NOT IN ({ids}) "
                       f"AND LENGTH / 50.0 >= {theta}")
    return {"formula": (f"TOP-{k}: the k output cells plus every other surviving cell "
                        f"whose per-row bound LENGTH/50 is >= the k-th value theta "
                        f"(non-strict: a bound equal to theta could still tie in)"),
            "parts": {"k": k, "theta_kth_value": theta, "other_cells_with_bound_ge_theta": others},
            "total": k + others}


def cert_distinct(e):
    n = scalar(e, "SELECT COUNT(DISTINCT DEFECT_LEVEL) FROM PRODUCTS WHERE PRICE > 6000")
    return {"formula": ("DISTINCT: one cell per distinct value present among surviving "
                        "rows (the real predicate PRICE > 6000 selects the survivors)"),
            "parts": {"distinct_values_present": n}, "total": n}


CERTS = {"selection_on_virtual": cert_selection,
         "defect_complaint_join": cert_join,
         "having_on_virtual": cert_having,
         "topk_on_virtual": cert_topk,
         "distinct_on_virtual": cert_distinct}


def main():
    t_start = time.perf_counter()
    counter = EnrichmentCounter()
    base_schema = make_schema(counter)
    rec = CellRecorder()
    schema = rec.wrap(base_schema)
    products, reviews = generate_data(n_products=N_PRODUCTS, seed=SEED)

    out = {"config": {"n_products": N_PRODUCTS, "seed": SEED, "batch_size": BATCH,
                      "backend": "duckdb", "n_products_rows": len(products),
                      "n_reviews_rows": len(reviews)},
           "queries": {}}

    for q in all_queries():
        t_q = time.perf_counter()
        print(f"=== {q.name} ===", flush=True)

        e = Engine("duckdb"); load(e, schema, products, reviews)
        counter.reset()
        off = run_offline(e, q, schema, counter)
        off_cells = off.enrich_count
        cert = CERTS[q.name](e)

        e2 = Engine("duckdb"); load(e2, schema, products, reviews)
        counter.reset(); rec.reset(); rec.on = True
        far = run_farsight(e2, q, schema, counter, batch_size=BATCH, seed=SEED)
        rec.on = False
        e2.close()
        exact = far.answer == off.answer
        assert exact, f"{q.name}: Farsight answer != Offline"
        cells = list(rec.cells)
        assert len(cells) == far.enrich_count, (len(cells), far.enrich_count)

        hs = hindsight_redundancy(e, q, schema, cells, seed=7, label=q.name)
        e.close()

        out["queries"][q.name] = {
            "offline_cells": off_cells,
            "farsight_cells": far.enrich_count,
            "farsight_per_attr": dict(far.counts),
            "farsight_iterations": far.iterations,
            "answer_rows": len(far.answer),
            "answer_equals_offline": exact,
            "certificate": cert,
            "gap_cells": far.enrich_count - cert["total"],
            "gap_fraction_of_farsight": (far.enrich_count - cert["total"]) / far.enrich_count,
            "hindsight": hs,
            "wall_s": round(time.perf_counter() - t_q, 2),
        }
        print(f"  farsight={far.enrich_count} cert={cert['total']} "
              f"gap={far.enrich_count-cert['total']} "
              f"redundant={hs['hindsight_redundant']}/{hs['evaluated']} "
              f"({hs['hindsight_redundant_fraction']:.3f}) "
              f"[{time.perf_counter()-t_q:.0f}s]", flush=True)

    out["wall_s_total"] = round(time.perf_counter() - t_start, 2)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
