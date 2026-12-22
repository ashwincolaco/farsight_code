"""Farsight's own cost at scale.

What does Farsight's machinery cost once the model is taken out of the picture:
how many probe iterations does the loop run,
how long do the probe queries take, and how much does the per-cell row fetch and
the batched write-back add. This driver measures exactly that.

For every query it runs Farsight ONCE at the paper's batch size (64; 256 for
medical) with the harness's own seed, on a fresh engine, and records straight
from ``Result``: iterations, probe_time, fetch_time, model_time, writeback_time,
final_time, enrich_count (cells), and the wall-clock of the run.

Because every oracle in these harnesses is a deterministic dict lookup,
``model_time`` is ~0. So for each query we also report what the SAME cells would
cost at the paper's two measured enrichment latencies (43.9 ms for the served
LLM, 3.7 ms for the DistilBERT classifier) and the ratio of Farsight's own
engine-side work (probe + fetch + write-back) to each. These two projections are
arithmetic on the MEASURED cell count -- no timing is extrapolated.

Every Farsight run is asserted equal to ``run_offline`` on a fresh engine of the
same data, and the assertion is recorded in the JSON.

Two comparisons ride along in the parts that already own the data:
  (a) per-cell vs batched write-back: the same query rerun with
      ``farsight.strategies.write_back_many`` monkeypatched (in THIS file only)
      to loop over ``farsight.database.write_back`` one cell at a time.
  (b) a batch-size sweep over B in {16,32,64,128,256,512,1024}.

Parts, smallest first:
    workload   5 synthetic workload queries (+ join write-back + join sweep)
    medical    SemBench medical Q5, B=256 (+ Q5 sweep)
    animals    SemBench wildlife, every runnable query
    movie      SemBench movie Q1 and the decomposed Q5/Q6/Q7
    ecomm      every in-fragment SemBench e-commerce query (+ Q13 wb + Q13 sweep)
    abcd       the ABCD queries of experiments/uqe_labelhiding.py
    air        the AirDialogue queries (+ air_b write-back + air_b/air_c sweep)
    ipdb       iPDB SemanticMovies q1 q2 q3 q4 FV2 FV3
    ipdb_fv1   iPDB FV1 alone (run last, in the background)

No harness file and nothing under farsight/ is modified.

Run:
    .venv/bin/python experiments/studies/overhead.py --part workload
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import farsight.database as fdb
import farsight.strategies as fst
from farsight import Engine, EnrichmentCounter, run_farsight, run_offline
from farsight.database import create_schema, load_rows

RESULTS_DIR = os.path.join(ROOT, "results", "studies")

# paper-measured per-cell enrichment latencies (seconds)
SERVED_LLM_S = 0.0439      # 43.9 ms, served LLM
DISTILBERT_S = 0.0037      # 3.7 ms, DistilBERT classifier

SWEEP_B = (16, 32, 64, 128, 256, 512, 1024)

# run_farsight is called without an allocator argument, so every run uses the
# prototype's default allocator
ALLOCATOR_LABEL = ("run_farsight default: a fresh farsight.allocate.RateRankAllocator "
                   "per run (rate rank)")


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #

def load1() -> float:
    return round(os.getloadavg()[0], 2)


def canon(rows):
    """Order- and type-insensitive canonical answer form (for reporting only;
    the exactness assertion uses raw equality, as every harness does)."""
    def nv(v):
        if isinstance(v, float) and float(v).is_integer():
            return str(int(v))
        return "\0NULL" if v is None else str(v)
    return sorted(tuple(nv(v) for v in r) for r in rows)


def _merge_counts(results):
    out = {}
    for r in results:
        for k, v in r.counts.items():
            out[k] = out.get(k, 0) + v
    return out


def agg(results):
    """Sum the instrumented Result fields over a plan's subqueries."""
    return {
        "cells": sum(r.enrich_count for r in results),
        "iterations": sum(r.iterations for r in results),
        "probe_time": sum(r.probe_time for r in results),
        "enrich_time": sum(r.enrich_time for r in results),
        "final_time": sum(r.final_time for r in results),
        "fetch_time": sum(r.fetch_time for r in results),
        "model_time": sum(r.model_time for r in results),
        "writeback_time": sum(r.writeback_time for r in results),
        "answer_rows": sum(len(r.answer) for r in results),
        "per_attr": _merge_counts(results),
    }


def run_plan(make_engine, schema, counter, queries, fn, kw, extra_sql=None):
    """Run ``fn`` over the plan's subqueries in order on ONE fresh engine.
    Returns (results, extra_rows, run_wall_seconds, engine_build_seconds).
    The engine build is timed separately and EXCLUDED from run_wall_seconds."""
    t_b = time.perf_counter()
    e = make_engine()
    t_build = time.perf_counter() - t_b
    out = []
    t0 = time.perf_counter()
    for q in queries:
        counter.reset()
        out.append(fn(e, q, schema, counter, **kw))
    wall = time.perf_counter() - t0
    extra = e.query(extra_sql) if extra_sql else None
    e.close()
    return out, extra, wall, t_build


def percell_write_back_many(engine, rel, attr_name, pairs):
    """The SUBMITTED prototype's write-back path: one UPDATE per cell."""
    for pk, value in pairs:
        fdb.write_back(engine, rel, attr_name, pk, value)


class per_cell_writeback:
    """Monkeypatch (in this script only) the batched write-back used by
    farsight.strategies back to one UPDATE per cell."""

    def __enter__(self):
        self._orig = fst.write_back_many
        fst.write_back_many = percell_write_back_many
        return self

    def __exit__(self, *exc):
        fst.write_back_many = self._orig
        return False


# --------------------------------------------------------------------------- #
# The measurement itself
# --------------------------------------------------------------------------- #

def derive(a):
    """Derived per-query numbers. Every input is a measured quantity."""
    cells = a["cells"]
    own = a["probe_time"] + a["fetch_time"] + a["writeback_time"]
    served = cells * SERVED_LLM_S
    distil = cells * DISTILBERT_S
    return {
        "farsight_own_time": own,
        "farsight_own_time_note": "probe_time + fetch_time + writeback_time",
        "total_time_measured": a["probe_time"] + a["enrich_time"] + a["final_time"],
        "mean_probe_seconds_per_iteration": (a["probe_time"] / a["iterations"]
                                             if a["iterations"] else 0.0),
        "projected_model_time_served_llm_s": served,
        "projected_model_time_distilbert_s": distil,
        "own_over_served_llm": (own / served) if served else None,
        "own_over_distilbert": (own / distil) if distil else None,
        "projection_note": (f"cells x {SERVED_LLM_S * 1000:.1f} ms (served LLM) and "
                            f"cells x {DISTILBERT_S * 1000:.1f} ms (DistilBERT); "
                            "arithmetic on the measured cell count, not a timed run"),
    }


def measure(records, key, group, make_engine, schema, counter, queries,
            batch_size, seed, offline=None, extra_sql=None, shape="", note=""):
    """Farsight once on a fresh engine; Offline once on a fresh engine (unless an
    already-computed Offline answer for THIS query is passed in); assert equal."""
    print(f"  [{key}] offline ...", flush=True)
    if offline is None:
        t0 = time.time()
        off_r, off_extra, off_wall, off_build = run_plan(
            make_engine, schema, counter, queries, run_offline, {}, extra_sql)
        off = {"answers": [r.answer for r in off_r], "extra": off_extra,
               "cells": sum(r.enrich_count for r in off_r),
               "wall_seconds": round(off_wall, 3),
               "engine_build_seconds": round(off_build, 3),
               "reused": False}
        print(f"       offline cells={off['cells']} ({time.time()-t0:.1f}s)", flush=True)
    else:
        off = dict(offline)
        off["reused"] = True

    print(f"  [{key}] farsight B={batch_size} seed={seed} ...", flush=True)
    far_r, far_extra, far_wall, far_build = run_plan(
        make_engine, schema, counter, queries, run_farsight,
        {"batch_size": batch_size, "seed": seed}, extra_sql)

    answers = [r.answer for r in far_r]
    exact = all(a == b for a, b in zip(answers, off["answers"]))
    assert len(answers) == len(off["answers"])
    assert exact, f"{key}: Farsight answer != Offline answer"
    extra_exact = True
    if extra_sql:
        extra_exact = canon(far_extra) == canon(off["extra"])
        assert extra_exact, f"{key}: Farsight extra-SQL answer != Offline"

    a = agg(far_r)
    rec = {
        "key": key, "group": group, "shape": shape, "note": note,
        "batch_size": batch_size, "seed": seed,
        "subqueries": [q.name for q in queries],
        **a,
        "wall_seconds": far_wall,
        "engine_build_seconds": far_build,
        **derive(a),
        "offline_cells": off["cells"],
        "offline_wall_seconds": off["wall_seconds"],
        "offline_answer_reused_from_earlier_run_of_same_query": off["reused"],
        "exact": bool(exact),
        "assertion": ("Farsight answer == run_offline answer on a fresh engine of "
                      "the same data, per subquery, raw tuple-list equality"
                      + (" (and the extra SQL over the materialized state)"
                         if extra_sql else "")),
        "extra_sql_exact": bool(extra_exact) if extra_sql else None,
    }
    records.append(rec)
    print(f"       cells={a['cells']} iters={a['iterations']} "
          f"probe={a['probe_time']:.3f}s fetch={a['fetch_time']:.3f}s "
          f"wb={a['writeback_time']:.3f}s final={a['final_time']:.3f}s "
          f"wall={far_wall:.2f}s exact={exact}", flush=True)
    return rec, off


def writeback_compare(key, make_engine, schema, counter, queries, batch_size,
                      seed, off, extra_sql=None):
    """(a) per-cell vs batched write-back on the same query, same cells."""
    print(f"  [wb:{key}] batched ...", flush=True)
    b_r, b_extra, b_wall, _ = run_plan(
        make_engine, schema, counter, queries, run_farsight,
        {"batch_size": batch_size, "seed": seed}, extra_sql)
    print(f"  [wb:{key}] per-cell ...", flush=True)
    with per_cell_writeback():
        p_r, p_extra, p_wall, _ = run_plan(
            make_engine, schema, counter, queries, run_farsight,
            {"batch_size": batch_size, "seed": seed}, extra_sql)
    assert fst.write_back_many is not percell_write_back_many, "patch not restored"

    ba, pa = agg(b_r), agg(p_r)
    b_ans = [r.answer for r in b_r]
    p_ans = [r.answer for r in p_r]
    exact_b = all(a == c for a, c in zip(b_ans, off["answers"]))
    exact_p = all(a == c for a, c in zip(p_ans, off["answers"]))
    assert exact_b and exact_p, f"wb:{key}: answer != Offline"
    assert ba["cells"] == pa["cells"], f"wb:{key}: cell counts differ"
    assert b_ans == p_ans, f"wb:{key}: the two write-back paths disagree"
    out = {
        "key": key, "batch_size": batch_size, "seed": seed,
        "cells": ba["cells"], "iterations_batched": ba["iterations"],
        "iterations_per_cell": pa["iterations"],
        "writeback_time_batched": ba["writeback_time"],
        "writeback_time_per_cell": pa["writeback_time"],
        "speedup_per_cell_over_batched": (pa["writeback_time"] / ba["writeback_time"]
                                          if ba["writeback_time"] else None),
        "wall_seconds_batched": b_wall, "wall_seconds_per_cell": p_wall,
        "probe_time_batched": ba["probe_time"], "probe_time_per_cell": pa["probe_time"],
        "fetch_time_batched": ba["fetch_time"], "fetch_time_per_cell": pa["fetch_time"],
        "answers_identical": True,
        "both_exact_vs_offline": bool(exact_b and exact_p),
        "assertion": ("both variants asserted equal to run_offline on a fresh "
                      "engine, and equal to each other, with identical cell counts"),
    }
    print(f"       cells={ba['cells']}  wb batched={ba['writeback_time']:.3f}s  "
          f"per-cell={pa['writeback_time']:.3f}s", flush=True)
    return out


def sweep(key, make_engine, schema, counter, queries, seed, off, extra_sql=None,
          bs=SWEEP_B):
    """(b) batch-size sweep at the harness's seed."""
    rows = []
    for B in bs:
        r, _e, wall, _b = run_plan(make_engine, schema, counter, queries,
                                   run_farsight, {"batch_size": B, "seed": seed},
                                   extra_sql)
        ans = [x.answer for x in r]
        exact = all(a == c for a, c in zip(ans, off["answers"]))
        assert exact, f"sweep {key} B={B}: answer != Offline"
        a = agg(r)
        rows.append({"batch_size": B, "cells": a["cells"],
                     "iterations": a["iterations"], "probe_time": a["probe_time"],
                     "writeback_time": a["writeback_time"],
                     "fetch_time": a["fetch_time"], "final_time": a["final_time"],
                     "wall_seconds": wall, "exact": True})
        print(f"       B={B:5d} cells={a['cells']:7d} iters={a['iterations']:5d} "
              f"probe={a['probe_time']:8.3f}s wb={a['writeback_time']:7.3f}s "
              f"({wall:.1f}s)", flush=True)
    return {"key": key, "seed": seed, "rows": rows,
            "assertion": ("every B asserted equal to the same run_offline answer, "
                          "computed once on a fresh engine for this query")}


# --------------------------------------------------------------------------- #
# Parts
# --------------------------------------------------------------------------- #

def part_workload():
    from experiments.workload import all_queries, generate_data, make_schema
    B, SEED, N = 64, 7, 2000
    counter = EnrichmentCounter()
    schema = make_schema(counter)
    prods, revs = generate_data(n_products=N, seed=SEED)

    def make_engine():
        e = Engine()
        create_schema(e, schema, text_virtual={("PRODUCTS", "DEFECT_LEVEL")})
        load_rows(e, schema.relation("PRODUCTS"), prods)
        load_rows(e, schema.relation("REVIEWS"), revs)
        return e

    recs, offs = [], {}
    for q in all_queries():
        _r, off = measure(recs, q.name, "synthetic", make_engine, schema, counter,
                          [q], B, SEED, shape=q.name)
        offs[q.name] = off

    jq = [q for q in all_queries() if q.name == "defect_complaint_join"][0]
    wb = [writeback_compare("defect_complaint_join", make_engine, schema, counter,
                            [jq], B, SEED, offs["defect_complaint_join"])]
    sw = [sweep("defect_complaint_join", make_engine, schema, counter, [jq],
                SEED, offs["defect_complaint_join"])]
    return {"group": "synthetic",
            "config": {"dataset": "synthetic structural workload "
                                  "(experiments/workload.py, run.py configuration)",
                       "n_products": len(prods), "n_reviews": len(revs),
                       "total_virtual_cells": len(prods) + len(revs),
                       "batch_size": B, "seed": SEED, "backend": "duckdb",
                       "allocator": ALLOCATOR_LABEL,
                       "oracle": "deterministic pure-function mock, counted"},
            "queries": recs, "writeback": wb, "sweeps": sw}


def part_medical():
    import experiments.sembench_medical_full as med
    from farsight.schema import Predicate, Query
    B, SEED = med.BATCH, med.SEED           # 256, 0
    rows, gold = med.load_patients()
    counter = EnrichmentCounter()
    audio = med.make_va("audio_abnormal", counter,
                        lambda p: gold["audio"][p] not in med.AUDIO_ABNORMAL_NORMALSET)
    xray = med.make_va("xray_abnormal", counter,
                       lambda p: gold["xray"][p] not in med.XRAY_ABNORMAL_NORMALSET)
    schema = med.build_schema([audio, xray])
    q = Query("medical_q5", ("PATIENTS",), predicates=(
        Predicate("PATIENTS", "smoking_history", "=", "Never", is_virtual=False),
        Predicate("PATIENTS", "audio_abnormal", "=", 1, is_virtual=True),
        Predicate("PATIENTS", "xray_abnormal", "=", 1, is_virtual=True)),
        select="PATIENTS.patient_id")
    make_engine = med.make_engine_fn(schema, rows)

    recs = []
    _r, off = measure(recs, "medical_Q5", "medical", make_engine, schema, counter,
                      [q], B, SEED,
                      shape="never-smoker (real) AND audio abnormal AND xray "
                            "abnormal (2 virtual): co-predicate pruning")
    sw = [sweep("medical_Q5", make_engine, schema, counter, [q], SEED, off)]
    return {"group": "medical",
            "config": {"dataset": "SemBench medical (patient_data_with_labels.csv)",
                       "n_patients": len(rows), "batch_size": B, "seed": SEED,
                       "backend": "duckdb",
                       "allocator": ALLOCATOR_LABEL,
                       "oracle": "gold diagnosis label -> 0/1 indicator, "
                                 "deterministic dict lookup, counted"},
            "queries": recs, "writeback": [], "sweeps": sw}


def part_animals():
    import experiments.sembench_animals as an
    B, SEED = an.BATCH_SIZE, an.SEED
    img_rows, gold_species, aud_rows, gold_animal = an.load_data()
    counter = EnrichmentCounter()
    schema, text_real = an.build_schema(counter, gold_species, gold_animal)

    def make_engine():
        e = Engine()
        create_schema(e, schema, text_real=text_real)
        load_rows(e, schema.relation("IMAGEDATA"), img_rows)
        load_rows(e, schema.relation("AUDIODATA"), aud_rows)
        return e

    m_img_zebra = an.membership_q("img_zebra_cities", "IMAGEDATA", "has_zebra")
    m_img_impala = an.membership_q("img_impala_cities", "IMAGEDATA", "has_impala")
    m_img_eleph = an.membership_q("img_elephant_cities", "IMAGEDATA", "has_elephant")
    m_img_monkey = an.membership_q("img_monkey_cities", "IMAGEDATA", "has_monkey")
    m_aud_eleph = an.membership_q("aud_elephant_cities", "AUDIODATA", "is_elephant")
    m_aud_monkey = an.membership_q("aud_monkey_cities", "AUDIODATA", "is_monkey")

    plans = [
        ("Q1", [an.count_q("q1", "IMAGEDATA", "has_zebra", 1)],
         "COUNT over a virtual predicate (structural floor)"),
        ("Q2", [an.count_q("q2", "AUDIODATA", "animal", "Elephant")],
         "COUNT over the categorical animal attribute (structural floor)"),
        ("Q3v", [m_img_zebra], "GROUP BY city HAVING MAX(has_zebra) > 0"),
        ("Q4v", [m_aud_eleph], "GROUP BY city HAVING MAX(is_elephant) > 0"),
        ("Q5", [m_img_eleph, m_aud_eleph],
         "UNION of two per-relation HAVING-MAX memberships"),
        ("Q6", [an.emit_map_q("q6_img_monkey", "IMAGEDATA", "has_monkey"),
                an.emit_map_q("q6_aud_monkey", "AUDIODATA", "is_monkey")],
         "NOT EXISTS anti-join, emitted maps (out of fragment, ties Naive)"),
        ("Q7", [m_img_zebra, m_img_impala],
         "conjunction of two HAVING-MAX memberships (gold INTERSECT)"),
        ("Q8", [m_img_eleph, m_aud_eleph, m_img_monkey, m_aud_monkey],
         "(UNION) INTERSECT (UNION) of four HAVING-MAX memberships"),
        ("Q9", [m_img_monkey, m_aud_monkey],
         "cross-modal INTERSECT of two HAVING-MAX memberships"),
        ("Q10v", [an.membership_q("zebra_stations", "IMAGEDATA", "has_zebra",
                                  keys=("city", "station_id"))],
         "GROUP BY city, station_id HAVING MAX(has_zebra) > 0"),
    ]
    recs = []
    for qid, plan, shape in plans:
        measure(recs, qid, "wildlife", make_engine, schema, counter, plan, B, SEED,
                shape=shape,
                note=("plan of %d subqueries run in order on ONE engine, as "
                      "experiments/sembench_animals.py does; the reported "
                      "iterations/times are the sum over the subqueries"
                      % len(plan)) if len(plan) > 1 else "")
    return {"group": "wildlife",
            "config": {"dataset": "SemBench animals sf_200",
                       "n_images": len(img_rows), "n_audio": len(aud_rows),
                       "virtual_cells_in_schema": 4 * len(img_rows) + 3 * len(aud_rows),
                       "batch_size": B, "seed": SEED, "backend": "duckdb",
                       "allocator": ALLOCATOR_LABEL,
                       "oracle": "gold Species / Animal label, deterministic dict "
                                 "lookup, counted",
                       "skipped": {"Q3/Q4/Q10": "out-of-fragment argmax as written; "
                                                "the harness runs the in-fragment "
                                                "membership variants Q3v/Q4v/Q10v, "
                                                "which are measured here"}},
            "queries": recs, "writeback": [], "sweeps": []}


def part_movie():
    import experiments.sembench_movie as mv
    B, SEED = mv.BATCH, mv.SEED
    movies, reviews, gold = mv.load_data()
    counter = EnrichmentCounter()
    schema, text_real = mv.build(counter, gold)

    def make_engine():
        e = Engine()
        create_schema(e, schema, text_real=text_real)
        load_rows(e, schema.relation("REVIEWS"), reviews)
        load_rows(e, schema.relation("MOVIES"), movies)
        return e

    recs = []
    measure(recs, "Q1", "movie", make_engine, schema, counter, [mv.QUERIES["Q1"]],
            B, SEED, shape="selection on a virtual predicate over all reviews")
    for qid, op in (("Q5", "="), ("Q6", "<>"), ("Q7", "<>")):
        q = mv.pair_enrich_query(qid, mv.ANT)
        measure(recs, qid, "movie", make_engine, schema, counter, [q], B, SEED,
                extra_sql=mv.pair_sql(op, mv.ANT),
                shape=f"decomposed self-join (sentiment {op}) over one movie's "
                      f"reviews: enrich once, join relationally",
                note="the enrichment query is measured; the pair self-join is "
                     "evaluated relationally over the materialized state and its "
                     "answer is asserted equal to Offline's")
    return {"group": "movie",
            "config": {"dataset": "SemBench movie sf_2000",
                       "n_reviews": len(reviews), "n_movies": len(movies),
                       "pair_movie": mv.ANT,
                       "batch_size": B, "seed": SEED, "backend": "duckdb",
                       "allocator": ALLOCATOR_LABEL,
                       "oracle": "gold scoreSentiment label, deterministic dict "
                                 "lookup, counted"},
            "queries": recs, "writeback": [], "sweeps": []}


def part_ecomm():
    import experiments.sembench_ecomm as ec
    B, SEED = ec.BATCH_SIZE, ec.SEED
    if not os.path.exists(ec.PARQUET):
        raise SystemExit(f"BLOCKED: missing {ec.PARQUET}")
    rows, gold, domains = ec.load_gold()
    S = ec.specs(domains)

    recs, offs, sw, wb = [], {}, [], []
    for spec in S:
        counter = EnrichmentCounter()
        schema = ec.build_schema(counter, gold, domains, spec["rel_fields"])

        def make_engine(schema=schema):
            e = Engine()
            create_schema(e, schema)
            for rel in schema.relations:
                load_rows(e, rel, rows)
            return e

        _r, off = measure(recs, spec["qid"], "ecommerce", make_engine, schema,
                          counter, [spec["query"]], B, SEED, shape=spec["lever"])
        if spec["qid"] == "Q13":
            wb.append(writeback_compare("ecomm_Q13", make_engine, schema, counter,
                                        [spec["query"]], B, SEED, off))
            sw.append(sweep("ecomm_Q13", make_engine, schema, counter,
                            [spec["query"]], SEED, off))
    return {"group": "ecommerce",
            "config": {"dataset": "SemBench ecomm (Fashion Product Images), "
                                  "official sf_4000 sample",
                       "n_products": len(rows),
                       "queries_run": [s["qid"] for s in S],
                       "batch_size": B, "seed": SEED, "backend": "duckdb",
                       "allocator": ALLOCATOR_LABEL,
                       "oracle": "dataset gold labels via counted deterministic "
                                 "dict lookup",
                       "skipped": {"Q8": "out of fragment (binary semantic join)",
                                   "Q9": "out of fragment (self-join with id "
                                         "inequality)"}},
            "queries": recs, "writeback": wb, "sweeps": sw}


def part_abcd():
    import experiments.uqe_labelhiding as uq
    from farsight.schema import Aggregate, Predicate, Query, VirtualAttribute
    B, SEED = uq.BATCH_SIZE, uq.SEED
    rows, gold_flow, gold_subflow = uq.load_abcd()
    flow_dom, subflow_dom = uq.domain_of(gold_flow), uq.domain_of(gold_subflow)
    counter = EnrichmentCounter()

    def flow_attr():
        return VirtualAttribute("flow", "CONVOS",
                                uq.cat_oracle(counter, "flow", gold_flow, "convo_id"),
                                cost=1.0, domain_values=flow_dom)

    def subflow_attr():
        return VirtualAttribute("subflow", "CONVOS",
                                uq.cat_oracle(counter, "subflow", gold_subflow,
                                              "convo_id"),
                                cost=1.0, domain_values=subflow_dom)

    def is_account_attr():
        return VirtualAttribute("is_account", "CONVOS",
                                uq.flag_oracle(counter, "is_account", gold_flow,
                                               "convo_id", "account_access"),
                                cost=1.0, domain_min=0.0, domain_max=1.0)

    specs = []
    s = uq.abcd_schema([flow_attr()])
    specs.append(("abcd_a_conj", s, Query("abcd_a_conj", ("CONVOS",), predicates=(
        Predicate("CONVOS", "member_level", "=", "guest", is_virtual=False),
        Predicate("CONVOS", "flow", "=", "product_defect", is_virtual=True)),
        select="CONVOS.convo_id"),
        "conjunctive selection (real pushdown under a virtual filter)"))
    s = uq.abcd_schema([flow_attr(), subflow_attr()])
    specs.append(("abcd_a2_copred", s, Query("abcd_a2_copred", ("CONVOS",), predicates=(
        Predicate("CONVOS", "member_level", "=", "guest", is_virtual=False),
        Predicate("CONVOS", "flow", "=", "product_defect", is_virtual=True),
        Predicate("CONVOS", "subflow", "=", "return_size", is_virtual=True)),
        select="CONVOS.convo_id"),
        "co-predicate pruning (two virtual conjuncts on one relation)"))
    s = uq.abcd_schema([is_account_attr()])
    specs.append(("abcd_b_having", s, Query("abcd_b_having", ("CONVOS",),
        aggregate=Aggregate("CONVOS", ("member_level",), "SUM", "is_account",
                            ">", 25.0, True),
        select="CONVOS.member_level"), "HAVING SUM witness"))
    s = uq.abcd_schema([flow_attr()])
    specs.append(("abcd_c_distinct", s, Query("abcd_c_distinct", ("CONVOS",),
        distinct_key=("CONVOS", "flow"), select="DISTINCT CONVOS.flow"),
        "DISTINCT domain saturation (10-value domain)"))
    s = uq.abcd_schema([subflow_attr()])
    specs.append(("abcd_c2_distinct_subflow", s, Query("abcd_c2_distinct_subflow",
        ("CONVOS",), distinct_key=("CONVOS", "subflow"),
        select="DISTINCT CONVOS.subflow"),
        "DISTINCT domain saturation, 96-value domain"))

    recs = []
    for key, schema, q, shape in specs:
        def make_engine(schema=schema):
            return uq.make_abcd_engine(schema, rows)
        measure(recs, key, "abcd", make_engine, schema, counter, [q], B, SEED,
                shape=shape)
    return {"group": "abcd",
            "config": {"dataset": "ABCD (abcd_v1.1.json.gz, train+dev+test)",
                       "n_conversations": len(rows), "n_flows": len(flow_dom),
                       "n_subflows": len(subflow_dom),
                       "batch_size": B, "seed": SEED, "backend": "duckdb",
                       "allocator": ALLOCATOR_LABEL,
                       "oracle": "gold flow / subflow label, deterministic dict "
                                 "lookup, counted",
                       "engine_note": "ART index on the primary key, as "
                                      "experiments/uqe_labelhiding.py builds it"},
            "queries": recs, "writeback": [], "sweeps": []}


def part_air():
    import experiments.uqe_labelhiding as uq
    from farsight.schema import Aggregate, Predicate, Query, VirtualAttribute
    B, SEED, LIMIT = uq.BATCH_SIZE, uq.SEED, 0
    t_prep = time.time()
    uq.prepare_airdialogue()            # cached normalized parquet, built once
    gold = uq.air_gold(LIMIT)           # the oracle's lookup table, loaded once
    dom = uq.domain_of(gold)
    prep_s = round(time.time() - t_prep, 2)
    counter = EnrichmentCounter()
    print(f"  AirDialogue: {len(gold)} dialogues, domain {dom} "
          f"(prepared once in {prep_s}s)", flush=True)

    def status_attr():
        return VirtualAttribute("status", "DIALOGUES",
                                uq.cat_oracle(counter, "status", gold, "did"),
                                cost=1.0, domain_values=dom)

    def is_book_attr():
        return VirtualAttribute("is_book", "DIALOGUES",
                                uq.flag_oracle(counter, "is_book", gold, "did",
                                               "book"),
                                cost=1.0, domain_min=0.0, domain_max=1.0)

    s_a = uq.air_schema([status_attr()])
    q_a = Query("air_a_conj", ("DIALOGUES",), predicates=(
        Predicate("DIALOGUES", "dep_airport", "=", "DFW", is_virtual=False),
        Predicate("DIALOGUES", "status", "=", "book", is_virtual=True)),
        select="DIALOGUES.did")
    s_b = uq.air_schema([is_book_attr()])
    q_b = Query("air_b_having", ("DIALOGUES",),
                aggregate=Aggregate("DIALOGUES", ("dep_airport",), "SUM",
                                    "is_book", ">", 100.0, True),
                select="DIALOGUES.dep_airport")
    s_c = uq.air_schema([status_attr()])
    q_c = Query("air_c_distinct", ("DIALOGUES",),
                distinct_key=("DIALOGUES", "status"),
                select="DISTINCT DIALOGUES.status")

    specs = [("air_a_conj", s_a, q_a,
              "conjunctive selection (real pushdown under a virtual filter)"),
             ("air_b_having", s_b, q_b,
              "GROUP BY dep_airport HAVING SUM(is_book) > 100 (witness)"),
             ("air_c_distinct", s_c, q_c,
              "DISTINCT domain saturation (5-value domain over 361,822 rows)")]
    recs, offs = [], {}
    for key, schema, q, shape in specs:
        def make_engine(schema=schema):
            return uq.make_air_engine(schema, LIMIT)
        _r, off = measure(recs, key, "airdialogue", make_engine, schema, counter,
                          [q], B, SEED, shape=shape)
        offs[key] = off

    def eng_b():
        return uq.make_air_engine(s_b, LIMIT)

    def eng_c():
        return uq.make_air_engine(s_c, LIMIT)

    wb = [writeback_compare("air_b_having", eng_b, s_b, counter, [q_b], B, SEED,
                            offs["air_b_having"])]
    sw = [sweep("air_b_having", eng_b, s_b, counter, [q_b], SEED,
                offs["air_b_having"]),
          sweep("air_c_distinct", eng_c, s_c, counter, [q_c], SEED,
                offs["air_c_distinct"])]
    return {"group": "airdialogue",
            "config": {"dataset": "AirDialogue (HF mirror google/air_dialogue, "
                                  "train+validation)",
                       "n_dialogues": len(gold), "status_domain": list(dom),
                       "batch_size": B, "seed": SEED, "backend": "duckdb",
                       "allocator": ALLOCATOR_LABEL,
                       "oracle": "gold action.status label, deterministic dict "
                                 "lookup, counted",
                       "data_prepared_once_seconds": prep_s,
                       "engine_note": ("the normalized parquet and the gold dict "
                                       "are built/loaded ONCE for the whole part; "
                                       "each run bulk-loads that same cached "
                                       "parquet into a fresh in-memory table with "
                                       "an ART index on did, as "
                                       "experiments/uqe_labelhiding.py does")},
            "queries": recs, "writeback": wb, "sweeps": sw}


def _ipdb_common():
    import experiments.ipdb_semanticmovies as ip
    for f in ("movie.csv", "review.csv", "movie_info.csv", "info_type.csv"):
        p = os.path.join(ip.DATA, f)
        if not os.path.exists(p):
            raise SystemExit(f"BLOCKED: missing {p}")
    ip.build_staging()
    gg, gl, gn = ip.load_gold()
    counter = EnrichmentCounter()
    schema, text_real = ip.build_schema(counter, gg, gl, gn)
    return ip, counter, schema, text_real, gg, gl, gn


def _part_ipdb(qids, tag):
    ip, counter, schema, text_real, gg, gl, gn = _ipdb_common()
    B, SEED = ip.BATCH_SIZE, ip.SEED

    def make_engine():
        return ip.make_engine(schema, text_real)

    recs = []
    for qid in qids:
        measure(recs, qid, "ipdb", make_engine, schema, counter,
                [ip.QUERIES[qid]], B, SEED, shape=ip.SHAPES.get(qid, ""))
    return {"group": tag,
            "config": {"dataset": "iPDB SemanticMovies (public dump, full)",
                       "n_movies": len(gg), "n_reviews": len(gn),
                       "virtual_cells_in_schema": 2 * len(gg) + len(gn),
                       "queries_run": list(qids),
                       "batch_size": B, "seed": SEED, "backend": "duckdb",
                       "allocator": ALLOCATOR_LABEL,
                       "oracle": "gold movie.genre / movie.lang / review.sentiment, "
                                 "deterministic dict lookup, counted",
                       "engine_note": "ART indexes on MOVIE.rid and REVIEW.rid, as "
                                      "experiments/ipdb_semanticmovies.py builds them"},
            "queries": recs, "writeback": [], "sweeps": []}


def part_ipdb():
    return _part_ipdb(["q1", "q2", "q3", "q4", "FV2", "FV3"], "ipdb")


def part_ipdb_fv1():
    return _part_ipdb(["FV1"], "ipdb_fv1")


PARTS = {"workload": part_workload, "medical": part_medical,
         "animals": part_animals, "movie": part_movie, "ecomm": part_ecomm,
         "abcd": part_abcd, "air": part_air, "ipdb": part_ipdb,
         "ipdb_fv1": part_ipdb_fv1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=sorted(PARTS))
    ap.add_argument("--out-dir", default=RESULTS_DIR)
    args = ap.parse_args()

    t0 = time.time()
    lo_before = load1()
    print(f"=== part {args.part} :: loadavg(1m) before = {lo_before} ===", flush=True)
    out = PARTS[args.part]()
    lo_after = load1()
    out["part"] = args.part
    out["loadavg_1min_before"] = lo_before
    out["loadavg_1min_after"] = lo_after
    out["wall_seconds"] = round(time.time() - t0, 1)
    out["started_at"] = time.strftime("%Y-%m-%dT%H:%M:%S",
                                      time.localtime(t0))
    out["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    import duckdb
    out["duckdb_version"] = duckdb.__version__
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"overhead_{args.part}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n=== part {args.part} done in {out['wall_seconds']}s :: "
          f"loadavg(1m) after = {lo_after} -> {path}", flush=True)


if __name__ == "__main__":
    main()
