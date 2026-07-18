"""SemBench medical workload: the FULL gold-query suite (Q1..Q7).

This extends experiments/sembench_medical.py (which modelled only the headline
Q5) to every canonical medical gold query that ships with a gold SQL file in
sembench/files/medical/query/gold_sql/ (Q1..Q7; Q8/Q9/Q10 are natural-language
only, over skin-mole modalities with no gold SQL, so they are out of scope).

Methodology is identical to sembench_medical.py and the other sembench_*.py
harnesses. The virtual (model-computed) attributes are the diagnoses derived
from unstructured inputs: text_diagnosis (symptom text), audio_diagnosis (lung
audio), x_ray_diagnosis (chest x-ray), is_sick. The real (stored) attributes are
age, gender, smoking_history, did_family_have_cancer. A model call is one virtual
cell. A value-set predicate (= 'allergy', NOT IN (...), IN (...)) is encoded as a
0/1 indicator virtual attribute whose oracle is the dataset's own gold label, so
the indicator is an exact re-encoding of the gold predicate and the count
comparison isolates pruning from any real image/audio/text model. Every Farsight
answer is asserted equal to Offline AND to the verbatim gold SQL run over the
labelled CSV in DuckDB; every Farsight call count is asserted <= Naive and <=
OperatorPipeline.

Run:
    .venv/bin/python experiments/sembench_medical_full.py
"""

from __future__ import annotations

import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from farsight import Engine, EnrichmentCounter, run_farsight, run_naive, run_offline
from farsight.strategies import run_operator_pipeline
from farsight.database import create_schema, load_rows
from farsight.schema import Predicate, Query, Relation, Schema, VirtualAttribute
import farsight.sqlsynth as sq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MED_DIR = os.path.abspath(os.path.join(ROOT, "..", "sembench", "files", "medical"))
CSV = os.path.join(MED_DIR, "data", "patient_data_with_labels.csv")
GOLD_DIR = os.path.join(MED_DIR, "query", "gold_sql")

BATCH = 256
SEED = 0

REAL_COLS = ("patient_id", "age", "gender", "smoking_history", "did_family_have_cancer")
TEXT_REAL = {("PATIENTS", "gender"), ("PATIENTS", "smoking_history")}
# gold SELECT column order (matched so per-row comparison is exact)
SELECT5 = ("PATIENTS.age, PATIENTS.gender, PATIENTS.smoking_history, "
           "PATIENTS.did_family_have_cancer, PATIENTS.patient_id")

# gold value-set constants (the "normal / none" sets each modality uses)
AUDIO_ABNORMAL_NORMALSET = {"none", "normal"}        # Q5 audio NOT IN (...)
XRAY_ABNORMAL_NORMALSET = {"none", "00_normal"}      # Q3/Q5 xray NOT IN (...)
NORMAL_IN_SET = {"normal", "00_normal"}              # Q6 modality IN (...)


def load_patients():
    rows = []
    gold = {"text": {}, "audio": {}, "xray": {}, "sick": {}}
    with open(CSV) as f:
        for r in csv.DictReader(f):
            pid = int(r["patient_id"])
            rows.append({
                "patient_id": pid,
                "age": float(r["age"]),
                "gender": r["gender"],
                "smoking_history": r["smoking_history"],
                "did_family_have_cancer": float(r["did_family_have_cancer"]),
            })
            gold["text"][pid] = r["text_diagnosis"]
            gold["audio"][pid] = r["audio_diagnosis"]
            gold["xray"][pid] = r["x_ray_diagnosis"]
            gold["sick"][pid] = (r["is_sick"] == "True")
    return rows, gold


def indicator_oracle(counter, attr, predicate):
    """A counted 0/1 oracle: one model call per cell, value from the gold label."""
    def f(row):
        counter.record(attr)
        return 1.0 if predicate(row["patient_id"]) else 0.0
    return f


def make_va(name, counter, predicate):
    return VirtualAttribute(name, "PATIENTS",
                            indicator_oracle(counter, name, predicate),
                            cost=1.0, domain_min=0.0, domain_max=1.0)


def build_schema(vas):
    patients = Relation("PATIENTS", "patient_id", REAL_COLS, tuple(vas))
    return Schema((patients,))


def gold_connection():
    import duckdb
    con = duckdb.connect()
    con.execute(f"CREATE TABLE patients AS SELECT * FROM read_csv_auto('{CSV}', header=true)")
    con.execute("CREATE TABLE patient_df AS SELECT * FROM patients")  # Q7 names it patient_df
    return con


def gold_sql(qid):
    sql = open(os.path.join(GOLD_DIR, f"{qid}.sql")).read().strip()
    # Q5 quotes its string literal with double quotes ("Never"), which DuckDB
    # reads as an identifier; single quotes are the same string literal. Pure
    # quoting fix, not a semantic change.
    if qid == "Q5":
        sql = sql.replace('"', "'")
    return sql


def _norm_val(x):
    if x is None:
        return "NULL"
    if isinstance(x, float):
        return str(int(x)) if x.is_integer() else f"{x:.6f}"
    return str(x)


def norm_rows(rows):
    return sorted(tuple(_norm_val(x) for x in r) for r in rows)


def make_engine_fn(schema, rows):
    def make_engine():
        e = Engine()
        create_schema(e, schema, text_real=TEXT_REAL)
        load_rows(e, schema.relation("PATIENTS"), rows)
        return e
    return make_engine


def run_strategies(make_engine, schema, counter, q, extra_sql=None, no_copred=False):
    strats = (("offline", run_offline, {}), ("naive", run_naive, {}),
              ("pipeline", run_operator_pipeline, {}),
              ("farsight", run_farsight, {"batch_size": BATCH, "seed": SEED}))
    out = {}
    for name, fn, kw in strats:
        e = make_engine()
        counter.reset()
        res = fn(e, q, schema, counter, **kw)
        extra = norm_rows(e.query(extra_sql)) if extra_sql else None
        e.close()
        out[name] = {"calls": res.enrich_count, "answer": res.answer,
                     "counts": dict(res.counts), "extra": extra}
    assert out["farsight"]["answer"] == out["offline"]["answer"], \
        f"{q.name}: Farsight answer != Offline (deterministic oracle)"
    if extra_sql:
        assert out["farsight"]["extra"] == out["offline"]["extra"], \
            f"{q.name}: Farsight extra-SQL answer != Offline"
    assert out["farsight"]["calls"] <= out["naive"]["calls"], \
        f"{q.name}: Farsight {out['farsight']['calls']} > Naive {out['naive']['calls']}"
    assert out["farsight"]["calls"] <= out["pipeline"]["calls"], \
        f"{q.name}: Farsight {out['farsight']['calls']} > Pipeline {out['pipeline']['calls']}"

    if no_copred:
        _orig = sq._copredicate_guards
        sq._copredicate_guards = lambda *a, **k: []
        try:
            e = make_engine(); counter.reset()
            r = run_farsight(e, q, schema, counter, batch_size=BATCH, seed=SEED)
            out["farsight_no_copred"] = {"calls": r.enrich_count, "counts": dict(r.counts)}
            e.close()
        finally:
            sq._copredicate_guards = _orig
    return out


def main():
    rows, gold = load_patients()
    counter = EnrichmentCounter()
    n = len(rows)
    n_never = sum(1 for r in rows if r["smoking_history"] == "Never")
    n_noncur = sum(1 for r in rows if r["smoking_history"] != "Current")
    n_fam = sum(1 for r in rows if r["did_family_have_cancer"] == 1.0)
    print(f"patients={n}  never-smokers={n_never}  non-Current={n_noncur}  "
          f"family-cancer={n_fam}  (gold-label oracle, one call per virtual cell)")

    gcon = gold_connection()
    results = {}

    def record(qid, shape, lever, classification, out, gold_rows, gold_match, extra=None):
        calls = {k: out[k]["calls"] for k in ("offline", "naive", "pipeline", "farsight")}
        rec = {"shape": shape, "lever": lever, "classification": classification,
               "in_fragment": classification != "out-of-fragment-tie",
               "calls": calls,
               "faithful": bool(gold_match),
               "farsight_eq_offline": True,
               "farsight_le_naive": calls["farsight"] <= calls["naive"],
               "farsight_le_pipeline": calls["farsight"] <= calls["pipeline"],
               "gold_answer_rows": gold_rows}
        if extra:
            rec.update(extra)
        assert gold_match, f"{qid}: harness answer differs from verbatim gold SQL"
        results[qid] = rec
        print(f"\n{qid}  [{classification}]  {shape}")
        print(f"  offline={calls['offline']}  naive={calls['naive']}  "
              f"pipeline={calls['pipeline']}  farsight={calls['farsight']}  "
              f"faithful={rec['faithful']}  <=naive={rec['farsight_le_naive']}  "
              f"<=pipeline={rec['farsight_le_pipeline']}")
        return rec

    # ---- Q1: single virtual filter (floor) ----
    va = make_va("text_allergy", counter, lambda p: gold["text"][p] == "allergy")
    schema = build_schema([va])
    q = Query("medical_q1", ("PATIENTS",),
              predicates=(Predicate("PATIENTS", "text_allergy", "=", 1, is_virtual=True),),
              select=SELECT5)
    out = run_strategies(make_engine_fn(schema, rows), schema, counter, q)
    grows = norm_rows(gcon.execute(gold_sql("Q1")).fetchall())
    record("Q1", "text_diagnosis='allergy'",
           "single virtual selection; every scanned cell necessary",
           "floor-tie", out, len(grows), norm_rows(out["offline"]["answer"]) == grows)

    # ---- Q2: real pushdown + virtual = 'normal' ----
    va = make_va("audio_normal", counter, lambda p: gold["audio"][p] == "normal")
    schema = build_schema([va])
    q = Query("medical_q2", ("PATIENTS",), predicates=(
        Predicate("PATIENTS", "smoking_history", "!=", "Current", is_virtual=False),
        Predicate("PATIENTS", "audio_normal", "=", 1, is_virtual=True)),
        select=SELECT5)
    out = run_strategies(make_engine_fn(schema, rows), schema, counter, q)
    grows = norm_rows(gcon.execute(gold_sql("Q2")).fetchall())
    record("Q2", "smoking!='Current' (real) AND audio='normal' (virtual)",
           "real-predicate pushdown: audio only on non-Current survivors; Pipeline "
           "pushes the same real filter, so Farsight == Pipeline < Naive",
           "real-prune", out, len(grows), norm_rows(out["offline"]["answer"]) == grows)

    # ---- Q3: real pushdown + virtual NOT IN, LIMIT 5 ----
    va = make_va("xray_abnormal", counter,
                 lambda p: gold["xray"][p] not in XRAY_ABNORMAL_NORMALSET)
    schema = build_schema([va])
    q = Query("medical_q3", ("PATIENTS",), predicates=(
        Predicate("PATIENTS", "did_family_have_cancer", "=", 1, is_virtual=False),
        Predicate("PATIENTS", "xray_abnormal", "=", 1, is_virtual=True)),
        select=SELECT5)
    limit_sql = (f"SELECT {SELECT5} FROM PATIENTS PATIENTS "
                 f"WHERE PATIENTS.did_family_have_cancer = 1 "
                 f"AND PATIENTS.xray_abnormal = 1 LIMIT 5")
    out = run_strategies(make_engine_fn(schema, rows), schema, counter, q, extra_sql=limit_sql)
    grows_full = norm_rows(gcon.execute(
        "SELECT age, gender, smoking_history, did_family_have_cancer, patient_id "
        "FROM patients WHERE did_family_have_cancer = 1 "
        "AND x_ray_diagnosis NOT IN ('00_normal','none')").fetchall())
    grows_limit = norm_rows(gcon.execute(gold_sql("Q3")).fetchall())
    full_match = norm_rows(out["offline"]["answer"]) == grows_full
    limit_match = out["offline"]["extra"] == grows_limit
    record("Q3", "did_family=1 (real) AND xray NOT IN (normal) (virtual) LIMIT 5",
           "real-predicate pushdown: xray only on family-cancer survivors; Farsight "
           "== Pipeline < Naive (a bare LIMIT prunes in no system)",
           "real-prune", out, len(grows_limit), full_match and limit_match,
           extra={"full_where_set_rows": len(grows_full),
                  "full_where_set_match": bool(full_match),
                  "limit5_gold_match": bool(limit_match)})

    # ---- Q4: AVG(age) over virtual filter (floor) ----
    va = make_va("text_acne", counter, lambda p: gold["text"][p] == "acne")
    schema = build_schema([va])
    q = Query("medical_q4", ("PATIENTS",),
              predicates=(Predicate("PATIENTS", "text_acne", "=", 1, is_virtual=True),),
              select="AVG(PATIENTS.age) AS average_acne_age")
    out = run_strategies(make_engine_fn(schema, rows), schema, counter, q)
    grows = norm_rows(gcon.execute(gold_sql("Q4")).fetchall())
    record("Q4", "AVG(age) WHERE text_diagnosis='acne'",
           "AVG over a real column under a virtual filter: every text_diagnosis cell "
           "needed to know which rows enter the average",
           "floor-tie", out, len(grows), norm_rows(out["offline"]["answer"]) == grows)

    # ---- Q5: HEADLINE co-predicate conjunction ----
    audio_ab = make_va("audio_abnormal", counter,
                       lambda p: gold["audio"][p] not in AUDIO_ABNORMAL_NORMALSET)
    xray_ab = make_va("xray_abnormal", counter,
                      lambda p: gold["xray"][p] not in XRAY_ABNORMAL_NORMALSET)
    schema = build_schema([audio_ab, xray_ab])
    q = Query("medical_q5", ("PATIENTS",), predicates=(
        Predicate("PATIENTS", "smoking_history", "=", "Never", is_virtual=False),
        Predicate("PATIENTS", "audio_abnormal", "=", 1, is_virtual=True),
        Predicate("PATIENTS", "xray_abnormal", "=", 1, is_virtual=True)),
        select="PATIENTS.patient_id")
    out = run_strategies(make_engine_fn(schema, rows), schema, counter, q, no_copred=True)
    gq5 = gcon.execute(gold_sql("Q5")).fetchall()
    gold_group, gold_count = gq5[0][0], gq5[0][1]
    far_count = len(out["farsight"]["answer"])
    q5_match = (gold_group == "Never" and gold_count == far_count
                and far_count == len(out["offline"]["answer"]))
    record("Q5", "never-smoker (real) AND audio abnormal AND xray abnormal (2 virtual)",
           "conjunctive co-predicate pruning: a patient ruled out by one materialised "
           "modality is never diagnosed by the other; Farsight < Pipeline < Naive",
           "copredicate-prune", out, gold_count, q5_match,
           extra={"farsight_no_copred_calls": out["farsight_no_copred"]["calls"],
                  "farsight_per_attr": out["farsight"]["counts"],
                  "gold_count": gold_count})
    print(f"  Farsight NO co-pred = {out['farsight_no_copred']['calls']}  "
          f"(== Pipeline, isolates the co-predicate rule's effect)")

    # ---- Q6: OUT OF FRAGMENT disjunction ----
    is_sick = make_va("is_sick_ind", counter, lambda p: gold["sick"][p])
    text_nm = make_va("text_normal_ind", counter, lambda p: gold["text"][p] in NORMAL_IN_SET)
    audio_nm = make_va("audio_normal_ind", counter, lambda p: gold["audio"][p] in NORMAL_IN_SET)
    xray_nm = make_va("xray_normal_ind", counter, lambda p: gold["xray"][p] in NORMAL_IN_SET)
    schema = build_schema([is_sick, text_nm, audio_nm, xray_nm])
    # Top-level disjunction of virtual predicates is OUT OF the conjunctive
    # monotone fragment; no necessity-filter lever prunes, so every referenced
    # cell is necessary. We emit all four attributes (emitted-cell floor):
    # Farsight materialises all == Naive, and the disjunction + ORDER BY + LIMIT
    # is evaluated relationally by the gold SQL over the materialized state.
    q = Query("medical_q6", ("PATIENTS",),
              select=("PATIENTS.is_sick_ind, PATIENTS.text_normal_ind, "
                      "PATIENTS.audio_normal_ind, PATIENTS.xray_normal_ind"))
    or_sql = (f"SELECT {SELECT5} FROM PATIENTS PATIENTS "
              f"WHERE PATIENTS.is_sick_ind = 1 AND (PATIENTS.text_normal_ind = 1 "
              f"OR PATIENTS.audio_normal_ind = 1 OR PATIENTS.xray_normal_ind = 1) "
              f"ORDER BY PATIENTS.age ASC, PATIENTS.patient_id LIMIT 1")
    out = run_strategies(make_engine_fn(schema, rows), schema, counter, q, extra_sql=or_sql)
    grows = norm_rows(gcon.execute(gold_sql("Q6")).fetchall())
    record("Q6", "is_sick AND (text OR audio OR xray normal) ORDER BY age LIMIT 1",
           "top-level disjunction of virtual predicates is OUT OF FRAGMENT: no pruning "
           "lever applies, Farsight materialises every referenced cell (== Naive) and "
           "evaluates the disjunction relationally; never worse than baseline",
           "out-of-fragment-tie", out, len(grows), out["offline"]["extra"] == grows)

    # ---- Q7: AVG(age) WHERE is_sick (floor) ----
    is_sick7 = make_va("is_sick_ind", counter, lambda p: gold["sick"][p])
    schema = build_schema([is_sick7])
    q = Query("medical_q7", ("PATIENTS",),
              predicates=(Predicate("PATIENTS", "is_sick_ind", "=", 1, is_virtual=True),),
              select="AVG(PATIENTS.age) AS avg_sick_age")
    out = run_strategies(make_engine_fn(schema, rows), schema, counter, q)
    grows = norm_rows(gcon.execute(gold_sql("Q7")).fetchall())
    record("Q7", "AVG(age) WHERE is_sick",
           "AVG over a real column under a virtual filter: every is_sick cell needed "
           "to know which rows enter the average",
           "floor-tie", out, len(grows), norm_rows(out["offline"]["answer"]) == grows)

    gcon.close()

    n_faithful = sum(1 for r in results.values() if r["faithful"])
    n_le = sum(1 for r in results.values()
               if r["farsight_le_naive"] and r["farsight_le_pipeline"])
    assert n_faithful == len(results), "some query not faithful"
    assert n_le == len(results), "some query worse than a baseline"
    print(f"\nCOVERAGE: {len(results)}/7 gold queries execute-and-assert (was 1 = Q5 "
          f"only).  faithful={n_faithful}/{len(results)}  "
          f"never-worse-than-baseline={n_le}/{len(results)}")

    return {"dataset": "SemBench medical (patient_data_with_labels.csv)",
            "n_patients": n, "never_smokers": n_never, "non_current": n_noncur,
            "family_cancer": n_fam, "batch_size": BATCH, "seed": SEED,
            "oracle": "gold diagnosis label -> 0/1 indicator, deterministic, counted",
            "gold_queries_covered": sorted(results.keys()),
            "coverage_note": ("Q8/Q9/Q10 are natural-language only (skin-mole "
                              "modalities), no gold SQL, out of scope"),
            "queries": results}


if __name__ == "__main__":
    out = main()
    rd = os.path.join(ROOT, "results")
    os.makedirs(rd, exist_ok=True)
    path = os.path.join(rd, "sembench_medical_full_results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {path}")
