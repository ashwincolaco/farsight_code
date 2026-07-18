"""SemBench medical workload (text/table reduction): Farsight's conjunctive
co-predicate pruning vs a semantic-operator pipeline, on the gold queries.

SemBench's medical scenario diagnoses patients from chest X-rays (image), lung
sounds (audio), and symptom text. The call-count comparison is structural: it
depends on how many per-row diagnoses each system requests, not on the diagnosis
itself. So we use the dataset's own gold diagnosis labels as a deterministic
oracle, run the gold SQL queries, and count diagnosis calls. This isolates the
pruning from any image/audio model.

Gold Q5 conjoins two semantic predicates (abnormal lung audio AND abnormal chest
X-ray) under a real filter (never-smokers). Farsight's co-predicate rule enriches
the X-ray diagnosis only on the patients whose audio was already abnormal; a
semantic-operator pipeline diagnoses both for every never-smoker.

Run:
    .venv/bin/python experiments/sembench_medical.py
"""

from __future__ import annotations

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from farsight import Engine, EnrichmentCounter, run_farsight, run_naive, run_offline
from farsight.strategies import run_operator_pipeline
from farsight.database import create_schema, load_rows
from farsight.schema import Predicate, Query, Relation, Schema, VirtualAttribute
import farsight.sqlsynth as sq

MED = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "..", "sembench", "files", "medical", "data",
                   "patient_data_with_labels.csv")

AUDIO_NORMAL = {"none", "normal"}
XRAY_NORMAL = {"none", "00_normal"}


def load_patients():
    rows, gold_audio, gold_xray = [], {}, {}
    with open(os.path.abspath(MED)) as f:
        for r in csv.DictReader(f):
            pid = int(r["patient_id"])
            rows.append({
                "patient_id": pid,
                "age": float(r["age"]),
                "gender": r["gender"],
                "smoking_history": r["smoking_history"],
                "did_family_have_cancer": float(r["did_family_have_cancer"]),
            })
            gold_audio[pid] = r["audio_diagnosis"]
            gold_xray[pid] = r["x_ray_diagnosis"]
    return rows, gold_audio, gold_xray


def abnormal_oracle(counter, attr, gold, normal):
    def f(row):
        counter.record(attr)
        return 1.0 if gold.get(row["patient_id"], "none") not in normal else 0.0
    return f


def build(counter, gold_audio, gold_xray):
    audio_ab = VirtualAttribute("audio_abnormal", "PATIENTS",
        abnormal_oracle(counter, "audio_abnormal", gold_audio, AUDIO_NORMAL),
        cost=1.0, domain_min=0.0, domain_max=1.0)
    xray_ab = VirtualAttribute("xray_abnormal", "PATIENTS",
        abnormal_oracle(counter, "xray_abnormal", gold_xray, XRAY_NORMAL),
        cost=1.0, domain_min=0.0, domain_max=1.0)
    patients = Relation("PATIENTS", "patient_id",
        ("patient_id", "age", "gender", "smoking_history", "did_family_have_cancer"),
        (audio_ab, xray_ab))
    return Schema((patients,)), {("PATIENTS", "gender"), ("PATIENTS", "smoking_history")}


def q5():
    # gold Q5: never-smokers with abnormal lung audio AND abnormal chest x-ray
    return Query("medical_q5", ("PATIENTS",), predicates=(
        Predicate("PATIENTS", "smoking_history", "=", "Never", is_virtual=False),
        Predicate("PATIENTS", "audio_abnormal", "=", 1, is_virtual=True),
        Predicate("PATIENTS", "xray_abnormal", "=", 1, is_virtual=True)),
        select="PATIENTS.patient_id")


def main():
    rows, gold_audio, gold_xray = load_patients()
    counter = EnrichmentCounter()
    schema, text_real = build(counter, gold_audio, gold_xray)

    def make_engine():
        e = Engine()
        create_schema(e, schema, text_real=text_real)
        load_rows(e, schema.relation("PATIENTS"), rows)
        return e

    n_never = sum(1 for r in rows if r["smoking_history"] == "Never")
    print(f"patients={len(rows)}  never-smokers={n_never}  (gold-label oracle)")

    q = q5()
    def run(fn, **kw):
        e = make_engine(); counter.reset()
        res = fn(e, q, schema, counter, **kw) if kw else fn(e, q, schema, counter)
        e.close(); return res

    off = run(run_offline)
    nai = run(run_naive)
    op = run(run_operator_pipeline)
    far = run(run_farsight, batch_size=256, seed=0)
    _orig = sq._copredicate_guards
    sq._copredicate_guards = lambda *a, **k: []
    far_ng = run(run_farsight, batch_size=256, seed=0)
    sq._copredicate_guards = _orig

    print(f"  Offline                calls={off.enrich_count:6d}  rows={len(off.answer)}")
    print(f"  Naive                  calls={nai.enrich_count:6d}  rows={len(nai.answer)}")
    print(f"  OperatorPipeline(LOTUS) calls={op.enrich_count:6d}  rows={len(op.answer)}")
    print(f"  Farsight NO co-pred    calls={far_ng.enrich_count:6d}  per-attr={dict(far_ng.counts)}")
    print(f"  Farsight + co-pred     calls={far.enrich_count:6d}  per-attr={dict(far.counts)}  rows={len(far.answer)}")
    exact = far.answer == off.answer
    print(f"  exact (Farsight == Offline): {exact}")
    saved = op.enrich_count - far.enrich_count
    print(f"  Farsight vs operator pipeline: {op.enrich_count} -> {far.enrich_count} "
          f"({100*saved/op.enrich_count:.0f}% fewer diagnosis calls)")
    assert exact, "Farsight must equal Offline (deterministic oracle)"
    return {"patients": len(rows), "never_smokers": n_never,
            "offline": off.enrich_count, "naive": nai.enrich_count,
            "operator": op.enrich_count, "farsight": far.enrich_count,
            "farsight_no_copred": far_ng.enrich_count, "answer_rows": len(far.answer)}


if __name__ == "__main__":
    import json
    out = main()
    rd = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    os.makedirs(rd, exist_ok=True)
    with open(os.path.join(rd, "sembench_medical_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("wrote results/sembench_medical_results.json")
