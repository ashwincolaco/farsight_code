"""The allocation table (Table 6): cells per allocator on the coupled queries.

The fifteen queries where two or more virtual attributes share a probe (the
rows of results/studies/allocators.json, built by the same builders in
experiments/studies/allocators.py), each under four allocators:

  proportional       farsight.allocate.allocate_budget (Equation 1)
  selective_first    experiments.ipdb_alloc_followup.allocate_selective_first
                     (smallest probe first, ties by attribute name ascending)
  selective_first_reverse   same rule, ties by attribute name descending
  rate_rank          run_farsight's default (a fresh RateRankAllocator per run)

at the harness seed (the value the paper prints) and at seeds 0..4, on a fresh
engine per run, with the paper's batch sizes. Every answer is asserted equal to
run_offline's on a fresh engine of the same data. At the harness seed the rate
rank run is repeated with the standalone experiment class (RateRank of
experiments/studies/adaptive_alloc.py) and asserted identical, run for run.

Run one row group per process:
    .venv/bin/python experiments/paper/allocation.py --group synthetic
    ... --group ml | medical | abcd | ipdb | ecomm [--qids Q1,Q2]
Out: results/paper/allocation_<group>[_<tag>].json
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

# Several row groups run at once: keep each connection at 4 threads. Counts do
# not depend on it (probe results are sorted before sampling).
_orig_connect = duckdb.connect


def _connect_4threads(*a, **k):
    con = _orig_connect(*a, **k)
    con.execute("SET threads TO 4")
    return con


duckdb.connect = _connect_4threads

from farsight import run_farsight, run_offline  # noqa: E402
from farsight.allocate import allocate_budget  # noqa: E402
from farsight.sqlsynth import synthesize_probe  # noqa: E402
from experiments.ipdb_alloc_followup import allocate_selective_first  # noqa: E402
from experiments.studies import allocators as A  # noqa: E402
from experiments.studies.adaptive_alloc import RateRank  # noqa: E402

OUT_DIR = os.path.join(ROOT, "results", "paper")

ALLOCATORS = [
    ("proportional", lambda: allocate_budget),
    ("selective_first", lambda: allocate_selective_first),
    ("selective_first_reverse", lambda: A.allocate_selective_first_reverse),
    ("rate_rank", lambda: None),                  # run_farsight's default
]


def run_one(case, allocator, seed, off_answer):
    e = case["make_engine"]()
    case["counter"].reset()
    t0 = time.perf_counter()
    r = run_farsight(e, case["query"], case["schema"], case["counter"],
                     batch_size=case["batch_size"], seed=seed, allocator=allocator)
    wall = time.perf_counter() - t0
    e.close()
    exact = r.answer == off_answer
    assert exact, f"{case['row']} seed={seed}: Farsight answer != Offline"
    return r, {"cells": r.enrich_count, "per_attr": dict(r.counts),
               "iterations": r.iterations, "exact_vs_offline": exact,
               "wall_s": round(wall, 2)}


def run_case(case, seeds):
    q, schema, counter = case["query"], case["schema"], case["counter"]
    B, hseed = case["batch_size"], case["seed"]
    print(f"\n=== {case['row']} (B={B}, harness seed={hseed}) ===", flush=True)
    t0 = time.perf_counter()
    e = case["make_engine"]()
    counter.reset()
    off = run_offline(e, q, schema, counter)
    e.close()
    print(f"  offline cells={off.enrich_count} rows={len(off.answer)} "
          f"({time.perf_counter() - t0:.1f}s)", flush=True)

    attrs = q.referenced_virtual(schema)
    e = case["make_engine"]()
    sizes = {a.name: len(e.query_one_column(synthesize_probe(q, schema, a))) for a in attrs}
    e.close()

    all_seeds = [hseed] + [s for s in seeds if s != hseed]
    runs = {name: {} for name, _ in ALLOCATORS}
    for seed in all_seeds:
        for name, factory in ALLOCATORS:
            r, rec = run_one(case, factory(), seed, off.answer)
            runs[name][str(seed)] = rec
            print(f"  seed={seed} {name:24s} cells={rec['cells']:7d} "
                  f"iters={rec['iterations']:5d} ({rec['wall_s']}s)", flush=True)
            if name == "rate_rank" and seed == hseed:
                exp = RateRank("rate_rank")
                r_exp, rec_exp = run_one(case, exp, seed, off.answer)
                same = (r_exp.enrich_count == r.enrich_count
                        and dict(r_exp.counts) == dict(r.counts)
                        and r_exp.iterations == r.iterations
                        and r_exp.answer == r.answer)
                assert same, f"{case['row']}: core rate rank != experiment class"
                runs[name][str(seed)]["identical_to_experiment_class"] = True

    def summary(name):
        vals = sorted(runs[name][str(s)]["cells"] for s in seeds)
        n = len(vals)
        med = vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2
        return {"harness_seed_cells": runs[name][str(hseed)]["cells"],
                "harness_seed_iterations": runs[name][str(hseed)]["iterations"],
                "seeds": list(seeds), "cells_by_seed": [runs[name][str(s)]["cells"]
                                                        for s in seeds],
                "median": med, "min": vals[0], "max": vals[-1]}

    return {
        "row": case["row"], "table3_row": case["table3_row"], "query": q.name,
        "description": case.get("description", ""), "batch_size": B,
        "harness_seed": hseed, "seeds_swept": list(seeds),
        "virtual_attributes": [f"{a.relation}.{a.name}" for a in attrs],
        "initial_probe_sizes": sizes,
        "offline": {"cells": off.enrich_count, "per_attr": dict(off.counts),
                    "answer_rows": len(off.answer)},
        "runs": runs,
        "summary": {name: summary(name) for name, _ in ALLOCATORS},
        "assertion": ("every run's answer asserted equal to run_offline's on a fresh "
                      "engine of the same data; rate rank at the harness seed asserted "
                      "identical to experiments/studies/adaptive_alloc.RateRank"),
        "wall_s": round(time.perf_counter() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=sorted(A.BUILDERS))
    ap.add_argument("--qids", default=None, help="ecomm query ids, comma-separated")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]

    if args.group == "ecomm" and args.qids:
        cases = A.build_ecomm(tuple(args.qids.split(",")))
    else:
        cases = A.BUILDERS[args.group]()
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"allocation_{args.group}"
                                 f"{'_' + args.tag if args.tag else ''}.json")
    t0 = time.perf_counter()
    out = {"group": args.group, "allocators": [n for n, _ in ALLOCATORS],
           "prototype": "sorted probe sampling, batched write-back, rate rank default",
           "rows": []}
    for case in cases:
        out["rows"].append(run_case(case, seeds))
        out["wall_s"] = round(time.perf_counter() - t0, 1)
        with open(path, "w") as f:
            json.dump(out, f, indent=1)
    print(f"\nwrote {path} ({out['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
