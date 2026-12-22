"""clairvoyant extension: SemBench wildlife (experiments/sembench_animals.py)
and SemBench movie (experiments/sembench_movie.py).

Full reuse: the harnesses' own load_data / build_schema / query builders. A
wildlife "query" is a PLAN of subqueries run in order on one engine, exactly as
sembench_animals.run_plan does; the certificate of a plan is the sum of its
subqueries' certificates and the hindsight redundancy is measured per subquery
against the same fully materialized state (each subquery in these plans reads a
different virtual attribute, which the script asserts).
"""
from __future__ import annotations

import os
import json, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from farsight import Engine, EnrichmentCounter, run_farsight, run_offline
from farsight.database import create_schema, load_rows

import experiments.sembench_animals as A
import experiments.sembench_movie as M
from experiments.studies.clairvoyant_lib import CellRecorder, hindsight_redundancy
from experiments.studies.clairvoyant_ext_lib import (
    cert_all_on_answer_rows, cert_conjunction, cert_having_max_bool,
)

OUT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "results", "studies", "clairvoyant_ext_sembench.json")
BUDGET_S = 300.0
RECORDS = []


def run_plan_query(label, group, plan, make_engine, schema, counter, off_engine,
                   cert, cert_note=""):
    """plan: list of Query. Returns a record; asserts Farsight == Offline per
    subquery and for the composed (concatenated) answer."""
    t0 = time.perf_counter()
    print(f"=== {group}/{label} ===", flush=True)

    # Offline answers: the offline engine is already fully materialized, so
    # run_offline here only runs each subquery's final query.
    counter.reset()
    off_answers = [run_offline(off_engine, q, schema, counter).answer for q in plan]

    rec = CellRecorder()
    wschema = rec.wrap(schema)
    e2 = make_engine(wschema)
    counter.reset(); rec.reset(); rec.on = True
    fars = [run_farsight(e2, q, wschema, counter, batch_size=A.BATCH_SIZE, seed=A.SEED)
            for q in plan]
    rec.on = False
    e2.close()

    for q, off_a, far in zip(plan, off_answers, fars):
        assert far.answer == off_a, f"{label}/{q.name}: Farsight answer != Offline"
    assert [f.answer for f in fars] == off_answers, f"{label}: composed answers differ"

    cells = list(rec.cells)
    assert len(cells) == sum(f.enrich_count for f in fars)

    # partition the recorded cells by attribute -> subquery
    owner = {}
    for q in plan:
        for a in q.referenced_virtual(wschema):
            key = (a.relation, a.name)
            assert key not in owner, (f"{label}: attribute {key} is read by two "
                                      f"subqueries; the per-subquery partition "
                                      f"would be wrong")
            owner[key] = q
    hs_parts, evaluated, redundant, uniq_total = [], 0, 0, 0
    for q in plan:
        sub = [c for c in cells if owner.get((c[0], c[1])) is q]
        if not sub:
            continue
        h = hindsight_redundancy(off_engine, q, wschema, sub, seed=7,
                                 label=f"{label}/{q.name}", budget_s=BUDGET_S)
        h["subquery"] = q.name
        hs_parts.append(h)
        evaluated += h["evaluated"]; redundant += h["hindsight_redundant"]
        uniq_total += h["enriched_cells_unique"]

    far_cells = sum(f.enrich_count for f in fars)
    r = {"query": label, "group": group,
         "subqueries": [q.name for q in plan],
         "farsight_cells": far_cells,
         "farsight_per_attr": {k: v for f in fars for k, v in f.counts.items()},
         "farsight_iterations": sum(f.iterations for f in fars),
         "answer_rows": sum(len(a) for a in off_answers),
         "answer_equals_offline": True,
         "certificate": cert,
         "certificate_note": cert_note,
         "gap_cells": None if cert is None else far_cells - cert["total"],
         "gap_fraction_of_farsight":
             None if cert is None else (far_cells - cert["total"]) / far_cells,
         "hindsight": {"evaluated": evaluated, "hindsight_redundant": redundant,
                       "hindsight_redundant_fraction":
                           redundant / evaluated if evaluated else None,
                       "enriched_cells_unique": uniq_total,
                       "sampled": any(h["sampled"] for h in hs_parts),
                       "per_subquery": hs_parts},
         "wall_s": round(time.perf_counter() - t0, 2)}
    RECORDS.append(r)
    ct = "n/a" if cert is None else cert["total"]
    print(f"  F={far_cells} cert={ct} gap={r['gap_cells']} "
          f"red={redundant}/{evaluated}", flush=True)
    with open(OUT, "w") as f:
        json.dump({"queries": {x["query"]: x for x in RECORDS}}, f, indent=1)
    return r


# --------------------------------------------------------------------------- #
# wildlife
# --------------------------------------------------------------------------- #

def wildlife():
    img_rows, gold_species, aud_rows, gold_animal = A.load_data()
    counter = EnrichmentCounter()
    schema, text_real = A.build_schema(counter, gold_species, gold_animal)

    def make_engine(sch=None):
        sch = sch or schema
        e = Engine()
        create_schema(e, sch, text_real=text_real)
        load_rows(e, sch.relation("IMAGEDATA"), img_rows)
        load_rows(e, sch.relation("AUDIODATA"), aud_rows)
        return e

    m_img_zebra = A.membership_q("img_zebra_cities", "IMAGEDATA", "has_zebra")
    m_img_impala = A.membership_q("img_impala_cities", "IMAGEDATA", "has_impala")
    m_img_elephant = A.membership_q("img_elephant_cities", "IMAGEDATA", "has_elephant")
    m_img_monkey = A.membership_q("img_monkey_cities", "IMAGEDATA", "has_monkey")
    m_aud_elephant = A.membership_q("aud_elephant_cities", "AUDIODATA", "is_elephant")
    m_aud_monkey = A.membership_q("aud_monkey_cities", "AUDIODATA", "is_monkey")
    q10v = A.membership_q("zebra_stations", "IMAGEDATA", "has_zebra",
                          keys=("city", "station_id"))
    q1 = A.count_q("q1", "IMAGEDATA", "has_zebra", 1)
    q2 = A.count_q("q2", "AUDIODATA", "animal", "Elephant")
    q6a = A.emit_map_q("q6_img_monkey", "IMAGEDATA", "has_monkey")
    q6b = A.emit_map_q("q6_aud_monkey", "AUDIODATA", "is_monkey")

    print("building the wildlife offline engine ...", flush=True)
    e = make_engine()
    counter.reset()
    off = run_offline(e, q1, schema, counter)
    print(f"  offline cells={off.enrich_count}", flush=True)

    def M_(rel, keys, col):
        return cert_having_max_bool(e, rel, keys, col)

    def summed(certs, note):
        tot = sum(c["total"] for c in certs)
        return {"rule": "sum of the per-subquery certificates",
                "formula": ("the plan runs each subquery to its exact answer and "
                            "composes the answers client-side, so its certificate is "
                            "the sum of the subqueries' certificates. " + note),
                "parts": {c.get("subquery", i): c for i, c in enumerate(certs)},
                "total": tot}

    plans = []
    plans.append(("Q1", [q1], cert_conjunction(
        e, q1, schema, extra_note="COUNT(*) is emitted, so every scanned row must be "
                                 "decided: the exclusion set is every non-zebra row"), ""))
    plans.append(("Q2", [q2], cert_conjunction(
        e, q2, schema, extra_note="COUNT(*) is emitted, so every scanned row must be "
                                  "decided"), ""))
    plans.append(("Q3v", [m_img_zebra], M_("IMAGEDATA", ("city",), "has_zebra"), ""))
    plans.append(("Q4v", [m_aud_elephant], M_("AUDIODATA", ("city",), "is_elephant"), ""))
    plans.append(("Q5", [m_img_elephant, m_aud_elephant],
                  summed([dict(M_("IMAGEDATA", ("city",), "has_elephant"), subquery="img_elephant_cities"),
                          dict(M_("AUDIODATA", ("city",), "is_elephant"), subquery="aud_elephant_cities")],
                         "UNION composed client-side."),
                  "A certificate for the UNION alone could be smaller (a city already "
                  "witnessed on one arm needs no proof on the other); this is the "
                  "certificate for the plan as executed, which answers both arms exactly."))
    plans.append(("Q6", [q6a, q6b], cert_all_on_answer_rows(
        e, q6a, schema, {"IMAGEDATA": len(img_rows)},
        "both subqueries emit (city, flag) for every scanned row"), ""))
    plans.append(("Q7", [m_img_zebra, m_img_impala],
                  summed([dict(M_("IMAGEDATA", ("city",), "has_zebra"), subquery="img_zebra_cities"),
                          dict(M_("IMAGEDATA", ("city",), "has_impala"), subquery="img_impala_cities")],
                         "INTERSECT composed client-side."),
                  "A certificate for the INTERSECT alone could be smaller (a city "
                  "excluded on the zebra arm needs no impala proof); this is the "
                  "certificate for the plan as executed."))
    plans.append(("Q8", [m_img_elephant, m_aud_elephant, m_img_monkey, m_aud_monkey],
                  summed([dict(M_("IMAGEDATA", ("city",), "has_elephant"), subquery="img_elephant_cities"),
                          dict(M_("AUDIODATA", ("city",), "is_elephant"), subquery="aud_elephant_cities"),
                          dict(M_("IMAGEDATA", ("city",), "has_monkey"), subquery="img_monkey_cities"),
                          dict(M_("AUDIODATA", ("city",), "is_monkey"), subquery="aud_monkey_cities")],
                         "(UNION) INTERSECT (UNION) composed client-side."),
                  "Certificate for the plan as executed; the composed answer alone "
                  "could need less."))
    plans.append(("Q9", [m_img_monkey, m_aud_monkey],
                  summed([dict(M_("IMAGEDATA", ("city",), "has_monkey"), subquery="img_monkey_cities"),
                          dict(M_("AUDIODATA", ("city",), "is_monkey"), subquery="aud_monkey_cities")],
                         "INTERSECT composed client-side."),
                  "Certificate for the plan as executed."))
    plans.append(("Q10v", [q10v],
                  M_("IMAGEDATA", ("city", "station_id"), "has_zebra"), ""))

    # Q6's certificate covers BOTH emitted maps
    c6 = cert_all_on_answer_rows(e, q6a, schema, {"IMAGEDATA": len(img_rows)},
                                 "the image map emits (city, has_monkey) for every row")
    c6b = cert_all_on_answer_rows(e, q6b, schema, {"AUDIODATA": len(aud_rows)},
                                  "the audio map emits (city, is_monkey) for every row")
    c6_total = {"rule": c6["rule"],
                "formula": ("both subqueries emit their flag for every scanned row, so "
                            "every referenced cell is on an answer row"),
                "parts": {"q6_img_monkey": c6["parts"], "q6_aud_monkey": c6b["parts"]},
                "total": c6["total"] + c6b["total"]}
    plans = [(lbl, plan, (c6_total if lbl == "Q6" else cert), note)
             for lbl, plan, cert, note in plans]

    for label, plan, cert, note in plans:
        run_plan_query(label, "wildlife", plan, make_engine, schema, counter, e,
                       cert, note)
    e.close()
    return {"images": len(img_rows), "audio": len(aud_rows),
            "offline_cells": off.enrich_count}


# --------------------------------------------------------------------------- #
# movie
# --------------------------------------------------------------------------- #

def movie():
    movies, reviews, gold = M.load_data()
    counter = EnrichmentCounter()
    schema, text_real = M.build(counter, gold)

    def make_engine(sch=None):
        sch = sch or schema
        e = Engine()
        create_schema(e, sch, text_real=text_real)
        load_rows(e, sch.relation("REVIEWS"), reviews)
        load_rows(e, sch.relation("MOVIES"), movies)
        return e

    print("building the movie offline engine ...", flush=True)
    e = make_engine()
    counter.reset()
    off = run_offline(e, M.QUERIES["Q1"], schema, counter)
    print(f"  offline cells={off.enrich_count}", flush=True)

    n_ant = sum(1 for r in reviews if r["id"] == M.ANT)
    specs = [
        ("Q1", M.QUERIES["Q1"], cert_conjunction(
            e, M.QUERIES["Q1"], schema, rel="REVIEWS",
            extra_note="reviewId is a real column, so an answer row needs only its "
                       "own sentiment cell and every excluded row needs its own"), ""),
        ("Q5", M.pair_enrich_query("Q5", M.ANT), None, ""),
        ("Q6", M.pair_enrich_query("Q6", M.ANT), None, ""),
        ("Q7", M.pair_enrich_query("Q7", M.ANT), None, ""),
        ("Q5_allmovies", M.pair_enrich_query("Q5_allmovies", None), None, ""),
    ]
    out = []
    for label, q, cert, note in specs:
        if cert is None:
            n = n_ant if label != "Q5_allmovies" else len(reviews)
            cert = cert_all_on_answer_rows(
                e, q, schema, {"REVIEWS": n},
                "the decomposed self-join's enrichment query emits "
                "(reviewId, sentiment) for every scanned review, so every "
                "referenced cell is on an answer row")
            note = ("the pair self-join itself is evaluated relationally over the "
                    "materialized state, as experiments/sembench_movie.py does; the "
                    "certificate is for the enrichment query that is measured")
        out.append(run_plan_query(label, "movie", [q], make_engine, schema, counter,
                                  e, cert, note))
    e.close()
    return {"reviews": len(reviews), "movies": len(movies),
            "offline_cells": off.enrich_count, "n_reviews_ant": n_ant}


def main():
    t0 = time.perf_counter()
    w = wildlife()
    m = movie()
    out = {"config": {"batch_size": A.BATCH_SIZE, "seed": A.SEED,
                      "wildlife": w, "movie": m,
                      "hindsight_budget_s": BUDGET_S,
                      "source": ["experiments/sembench_animals.py",
                                 "experiments/sembench_movie.py"]},
           "queries": {x["group"] + "/" + x["query"]: x for x in RECORDS},
           "wall_s_total": round(time.perf_counter() - t0, 2)}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
