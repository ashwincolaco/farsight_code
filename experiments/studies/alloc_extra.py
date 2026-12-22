"""Allocator comparison on the multi-attribute rows that allocators.py did not run.

results/studies/allocators.json covers fifteen rows. Those fifteen are exactly
the cases that experiments/studies/allocators.py's six hand-written builders
emit (synthetic, ml, medical, ecomm x 10, abcd, ipdb). This driver closes the
gap: it runs the SAME four allocators, plus RateRank, on every remaining query in
the overhead run (results/studies/overhead.json, 47 queries) that
references two or more virtual attributes, and on the one appendix query outside
that set that references four.

  proportional             farsight.allocate.allocate_budget          (paper Eq. 1)
  round_robin              farsight.allocate.allocate_round_robin
  selective_first          experiments.ipdb_alloc_followup.allocate_selective_first
  selective_first_reverse  same rule, ties broken by REVERSE attribute name
  rate_rank                experiments.studies.adaptive_alloc.RateRank

Rows:
  wildlife Q5, Q6, Q7, Q8, Q9   SemBench animals; each is a PLAN of 2-4
                                subqueries, each subquery referencing ONE virtual
                                attribute (experiments/studies/overhead.py
                                part_animals builds the same plans). Q7 is the
                                Table 3 row "SemBench wildlife, zebra n impala
                                cities".
  medical_full Q6               experiments/sembench_medical_full.py Q6, the
                                out-of-fragment disjunction: one query that
                                EMITS four virtual attributes, so the allocator
                                really does see four pending attributes.

Batch sizes and seeds are the harnesses' own (wildlife B=64 seed=7,
medical_full B=256 seed=0). Every Farsight run is asserted equal to
``run_offline`` on a fresh engine of the same data, per subquery, raw tuple-list
equality, exactly as allocators.py and overhead.py do.

Run:
    .venv/bin/python experiments/studies/alloc_extra.py --row wildlife
    .venv/bin/python experiments/studies/alloc_extra.py --row medical_full
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import duckdb  # noqa: E402

_orig_connect = duckdb.connect


def _connect_4threads(*a, **k):
    con = _orig_connect(*a, **k)
    try:
        con.execute("SET threads TO 4")
    except Exception:
        pass
    return con


duckdb.connect = _connect_4threads

from farsight import Engine, EnrichmentCounter, run_farsight, run_offline  # noqa: E402
from farsight.allocate import allocate_budget, allocate_round_robin  # noqa: E402
from farsight.database import create_schema, load_rows  # noqa: E402
from farsight.sqlsynth import synthesize_probe  # noqa: E402
from experiments.ipdb_alloc_followup import allocate_selective_first  # noqa: E402
from experiments.studies.adaptive_alloc import RateRank  # noqa: E402

OUT_DIR = os.path.join(ROOT, "results", "studies")


def allocate_selective_first_reverse(sizes, costs, B):
    """selective-first with the tie broken by REVERSE attribute name.

    Verbatim from experiments/studies/allocators.py."""
    out = {a: 0 for a in sizes}
    pending = {a: n for a, n in sizes.items() if n > 0}
    if not pending or B <= 0:
        return out
    m = min(pending.values())
    a = max(k for k, v in pending.items() if v == m)
    out[a] = min(B, pending[a])
    return out


# A factory per allocator: RateRank is stateful, so each subquery's loop gets a
# fresh instance (each subquery is an independent probe-and-prune run).
ALLOCATORS = [
    ("proportional", lambda: allocate_budget),
    ("round_robin", lambda: allocate_round_robin),
    ("selective_first", lambda: allocate_selective_first),
    ("selective_first_reverse", lambda: allocate_selective_first_reverse),
    ("rate_rank", lambda: RateRank("rate_rank")),
]


def run_case(case):
    """Run Offline once and Farsight under each allocator on fresh engines.

    ``case['queries']`` is a PLAN: the subqueries are run in order on ONE engine,
    as experiments/sembench_animals.py and overhead.py part_animals do."""
    plan, schema, counter = case["queries"], case["schema"], case["counter"]
    make_engine, B, seed = case["make_engine"], case["batch_size"], case["seed"]
    print(f"\n=== {case['row']} (B={B}, seed={seed}, {len(plan)} subquer"
          f"{'y' if len(plan) == 1 else 'ies'}) ===", flush=True)

    t0 = time.perf_counter()
    e = make_engine()
    off_answers, off_cells, off_counts = [], 0, {}
    for q in plan:
        counter.reset()
        r = run_offline(e, q, schema, counter)
        off_answers.append(r.answer)
        off_cells += r.enrich_count
        for k, v in r.counts.items():
            off_counts[k] = off_counts.get(k, 0) + v
    e.close()
    t_off = time.perf_counter() - t0
    print(f"  offline cells={off_cells} ({t_off:.1f}s)", flush=True)

    # iteration-1 probe sizes per subquery, on the untouched database
    per_sub = []
    e = make_engine()
    for q in plan:
        attrs = q.referenced_virtual(schema)
        sizes = {a.name: len(e.query_one_column(synthesize_probe(q, schema, a)))
                 for a in attrs}
        per_sub.append({"subquery": q.name,
                        "virtual_attributes": [f"{a.relation}.{a.name}" for a in attrs],
                        "n_virtual_attributes": len(attrs),
                        "initial_probe_sizes": sizes,
                        "iteration1_allocation": {
                            name: f()(dict(sizes),
                                      {a.name: a.cost for a in attrs}, B)
                            for name, f in ALLOCATORS}})
    e.close()
    for s in per_sub:
        print(f"  {s['subquery']}: attrs={s['virtual_attributes']} "
              f"probe={s['initial_probe_sizes']}", flush=True)

    runs = {}
    for name, factory in ALLOCATORS:
        t0 = time.perf_counter()
        e = make_engine()
        cells, iters, counts, answers = 0, 0, {}, []
        for q in plan:
            counter.reset()
            r = run_farsight(e, q, schema, counter, batch_size=B, seed=seed,
                             allocator=factory())
            cells += r.enrich_count
            iters += r.iterations
            answers.append(r.answer)
            for k, v in r.counts.items():
                counts[k] = counts.get(k, 0) + v
        e.close()
        wall = time.perf_counter() - t0
        exact = answers == off_answers
        runs[name] = {"allocator": name, "total_cells": cells,
                      "per_attribute_cells": counts, "iterations": iters,
                      "answer_rows": sum(len(a) for a in answers),
                      "exact_equals_offline": exact,
                      "wall_seconds": round(wall, 2)}
        print(f"  {name:24s} cells={cells:7d} iters={iters:5d} exact={exact} "
              f"per_attr={counts} ({wall:.1f}s)", flush=True)
        assert exact, f"{case['row']}/{name}: Farsight answer != Offline"

    totals = sorted(r["total_cells"] for r in runs.values())
    return {"row": case["row"], "table3_row": case["table3_row"],
            "in_overhead_47": case["in_overhead_47"],
            "description": case["description"],
            "coupling": case["coupling"],
            "batch_size": B, "seed": seed,
            "n_subqueries": len(plan), "subqueries": per_sub,
            "distinct_virtual_attributes_in_row":
                sorted({a for s in per_sub for a in s["virtual_attributes"]}),
            "max_attributes_in_one_subquery":
                max(s["n_virtual_attributes"] for s in per_sub),
            "offline": {"total_cells": off_cells,
                        "per_attribute_cells": off_counts,
                        "wall_seconds": round(t_off, 2)},
            "runs": runs,
            "all_allocators_equal": totals[0] == totals[-1],
            "spread_cells": totals[-1] - totals[0]}


# --------------------------------------------------------------------------- #
# Rows
# --------------------------------------------------------------------------- #

def build_wildlife():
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
        ("Q5", [m_img_eleph, m_aud_eleph],
         "UNION of two per-relation HAVING-MAX memberships", None),
        ("Q6", [an.emit_map_q("q6_img_monkey", "IMAGEDATA", "has_monkey"),
                an.emit_map_q("q6_aud_monkey", "AUDIODATA", "is_monkey")],
         "NOT EXISTS anti-join, emitted maps (out of fragment, ties Naive)", None),
        ("Q7", [m_img_zebra, m_img_impala],
         "conjunction of two HAVING-MAX memberships (gold INTERSECT)",
         "SemBench wildlife, zebra n impala cities"),
        ("Q8", [m_img_eleph, m_aud_eleph, m_img_monkey, m_aud_monkey],
         "(UNION) INTERSECT (UNION) of four HAVING-MAX memberships", None),
        ("Q9", [m_img_monkey, m_aud_monkey],
         "cross-modal INTERSECT of two HAVING-MAX memberships", None),
    ]
    for qid, plan, shape, t3 in plans:
        yield dict(row=f"wildlife_{qid}", table3_row=t3, in_overhead_47=True,
                   description=shape,
                   coupling=("the row's virtual attributes sit in SEPARATE "
                             "subqueries, one attribute each; the attributes are "
                             "combined by a relational UNION / INTERSECT / "
                             "anti-join over materialized state, so no probe of "
                             "one attribute can shrink a probe of another"),
                   queries=plan, schema=schema, counter=counter,
                   make_engine=make_engine, batch_size=B, seed=SEED)


def build_medical_full():
    import experiments.sembench_medical_full as mf
    from farsight.schema import Query
    rows, gold = mf.load_patients()
    counter = EnrichmentCounter()
    vas = [mf.make_va("is_sick_ind", counter, lambda p: gold["sick"][p]),
           mf.make_va("text_normal_ind", counter,
                      lambda p: gold["text"][p] in mf.NORMAL_IN_SET),
           mf.make_va("audio_normal_ind", counter,
                      lambda p: gold["audio"][p] in mf.NORMAL_IN_SET),
           mf.make_va("xray_normal_ind", counter,
                      lambda p: gold["xray"][p] in mf.NORMAL_IN_SET)]
    schema = mf.build_schema(vas)
    q = Query("medical_q6", ("PATIENTS",),
              select=("PATIENTS.is_sick_ind, PATIENTS.text_normal_ind, "
                      "PATIENTS.audio_normal_ind, PATIENTS.xray_normal_ind"))
    yield dict(row="medical_full_Q6", table3_row=None, in_overhead_47=False,
               description=("sembench_medical_full Q6: is_sick AND (text OR audio "
                            "OR xray normal), the out-of-fragment disjunction; the "
                            "query EMITS all four virtual attributes and the "
                            "disjunction is evaluated relationally"),
               coupling=("four virtual attributes in ONE query, so the allocator "
                         "does split the batch; but all four are emitted, so every "
                         "cell is necessary and the total is the emitted-cell floor"),
               queries=[q], schema=schema, counter=counter,
               make_engine=mf.make_engine_fn(schema, rows),
               batch_size=mf.BATCH, seed=mf.SEED)


def build_allocation():
    """The Appendix A.4 budget-allocation microbenchmark (experiments/allocation.py).

    A two-attribute JOIN whose attributes have very different costs: CHEAP
    (cost 0.5) on the 600-row BIG side, PRICEY (cost 8.0) on the 60-row SMALL
    side, joined on GID with a virtual predicate on each side. results/
    allocation.json compares only greedy (proportional) and round-robin; this
    runs the same query under all five allocators, and asserts the answer
    against run_offline (allocation.py asserts only that the two allocators
    return the same NUMBER of answer rows)."""
    import experiments.allocation as al
    counter = EnrichmentCounter()
    schema, query, big_rows, small_rows = al._build(counter)

    def make_engine():
        e = Engine()
        al._load(e, schema, big_rows, small_rows)
        return e

    yield dict(row="appendix_a4_cheap_pricey_join", table3_row=None,
               in_overhead_47=False,
               description=("experiments/allocation.py alloc_two_attr: BIG.CHEAP > 0.1 "
                            "AND SMALL.PRICEY > 0.1 over a GID equijoin; 600 BIG rows, "
                            "60 SMALL rows, cost(CHEAP)=0.5, cost(PRICEY)=8.0; the "
                            "query behind Appendix A.4's allocation figure"),
               coupling=("two virtual attributes in ONE query, on the two sides of a "
                         "join, so a failure on either side removes the partner's rows "
                         "from the other side's probe: allocation CAN move the total"),
               queries=[query], schema=schema, counter=counter,
               make_engine=make_engine, batch_size=32, seed=7)


BUILDERS = {"wildlife": build_wildlife, "medical_full": build_medical_full,
            "allocation": build_allocation}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--row", required=True, choices=sorted(BUILDERS))
    args = ap.parse_args()
    t_start = time.perf_counter()
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"alloc_extra_{args.row}.json")
    out = {"row_group": args.row, "rows": [], "python": sys.version.split()[0],
           "allocators": [n for n, _ in ALLOCATORS]}
    for case in BUILDERS[args.row]():
        out["rows"].append(run_case(case))
        out["wall_seconds"] = round(time.perf_counter() - t_start, 1)
        with open(path, "w") as f:
            json.dump(out, f, indent=1)
    print(f"\nwrote {path} in {out['wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
