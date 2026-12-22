"""Merge the overhead_<part>.json files into results/studies/overhead.json.

Run:
    .venv/bin/python experiments/studies/merge_overhead.py
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

RESULTS_DIR = os.path.join(ROOT, "results", "studies")
JSON_PATH = os.path.join(RESULTS_DIR, "overhead.json")

ORDER = ["workload", "medical", "animals", "movie", "ecomm", "abcd", "air",
         "ipdb", "ipdb_fv1"]

SHORT = {
    "synthetic": "synthetic", "medical": "medical", "wildlife": "wildlife",
    "movie": "movie", "ecommerce": "ecomm", "abcd": "abcd",
    "airdialogue": "air", "ipdb": "ipdb", "ipdb_fv1": "ipdb",
}

GROUP_TITLE = {
    "synthetic": "Synthetic structural workload (experiments/workload.py)",
    "medical": "SemBench medical Q5",
    "wildlife": "SemBench wildlife (animals)",
    "movie": "SemBench movie",
    "ecommerce": "SemBench e-commerce",
    "abcd": "ABCD",
    "airdialogue": "AirDialogue",
    "ipdb": "iPDB SemanticMovies",
    "ipdb_fv1": "iPDB SemanticMovies FV1",
}


def _extremes(queries):
    """Argmax records, so the prose can cite a worst case by name."""
    def pick(field, positive_only=True):
        pool = [q for q in queries
                if q.get(field) is not None and (q["cells"] > 0 or not positive_only)]
        if not pool:
            return None
        q = max(pool, key=lambda x: x[field])
        return {"group": q["group"], "key": q["key"], "value": q[field],
                "cells": q["cells"], "iterations": q["iterations"]}
    return {
        "max_cells": pick("cells"),
        "max_iterations": pick("iterations"),
        "max_probe_time": pick("probe_time"),
        "max_mean_probe_seconds_per_iteration": pick("mean_probe_seconds_per_iteration"),
        "max_farsight_own_time": pick("farsight_own_time"),
        "max_own_over_served_llm": pick("own_over_served_llm"),
        "max_own_over_distilbert": pick("own_over_distilbert"),
    }



PUBLISHED = {
    "workload": ("results.json", "workload"),
    "medical": ("sembench_medical_full_results.json", "medical"),
    "animals": ("sembench_animals_results.json", "animals"),
    "movie": ("sembench_movie_results.json", "movie"),
    "ecomm": ("sembench_ecomm_results.json", "ecomm"),
    "abcd": ("uqe_labelhiding.json", "uqe"),
    "air": ("uqe_labelhiding.json", "uqe"),
    "ipdb": ("ipdb_semanticmovies_results.json", "ipdb"),
    "ipdb_fv1": ("ipdb_semanticmovies_results.json", "ipdb"),
}


def _published_index():
    """(part, key) -> (farsight calls, farsight iterations or None) from the
    harness runs already committed under results/."""
    R = os.path.join(ROOT, "results")
    idx = {}

    def load(name):
        path = os.path.join(R, name)
        if not os.path.exists(path):
            return None
        with open(path) as f:
            return json.load(f)

    d = load("results.json")
    if d:
        for r in d["rows"]:
            if r["strategy"] == "Farsight":
                idx[("workload", r["query"])] = (r["enrich_calls"], r["iterations"])
    d = load("sembench_medical_full_results.json")
    if d and "Q5" in d["queries"]:
        idx[("medical", "medical_Q5")] = (d["queries"]["Q5"]["calls"]["farsight"], None)
    d = load("sembench_animals_results.json")
    if d:
        for k, v in d["queries"].items():
            if "calls" in v:
                idx[("animals", k)] = (v["calls"]["farsight"],
                                       v.get("farsight_iterations"))
    d = load("sembench_movie_results.json")
    if d:
        for k, v in d["queries"].items():
            c = v.get("calls", {}).get("farsight")
            if c is not None:
                idx[("movie", k)] = (c, None)
    d = load("sembench_ecomm_results.json")
    if d:
        for q in d["queries"]:
            if q.get("in_fragment"):
                idx[("ecomm", q["qid"])] = (q["calls"]["farsight"],
                                            q.get("farsight_iterations"))
    d = load("uqe_labelhiding.json")
    if d:
        for q in d["queries"]:
            part = "air" if q["id"].startswith("air_") else "abcd"
            idx[(part, q["id"])] = (q["counts"]["farsight"],
                                    q.get("farsight_iterations"))
    d = load("ipdb_semanticmovies_results.json")
    if d:
        for k, v in d["queries"].items():
            c = v.get("calls", {}).get("farsight")
            if c is not None:
                part = "ipdb_fv1" if k == "FV1" else "ipdb"
                idx[(part, k)] = (c, v.get("farsight_iterations"))
    return idx


def _crosscheck(queries):
    """Do this report's cell counts reproduce the harness runs in results/?"""
    idx = _published_index()
    per, n_ok, n_checked = [], 0, 0
    for q in queries:
        ref = idx.get((q["part"], q["key"]))
        if ref is None:
            per.append({"part": q["part"], "key": q["key"],
                        "published_farsight_cells": None,
                        "cells_here": q["cells"], "checked": False})
            continue
        n_checked += 1
        ok = ref[0] == q["cells"]
        iters_ok = None if ref[1] is None else (ref[1] == q["iterations"])
        n_ok += 1 if ok else 0
        per.append({"part": q["part"], "key": q["key"],
                    "published_farsight_cells": ref[0],
                    "published_farsight_iterations": ref[1],
                    "cells_here": q["cells"], "iterations_here": q["iterations"],
                    "cells_equal": ok, "iterations_equal": iters_ok,
                    "checked": True})
    return {
        "source": ("the harness runs already committed under results/ "
                   "(results.json, sembench_*_results.json, uqe_labelhiding.json, "
                   "ipdb_semanticmovies_results.json)"),
        "queries_checked": n_checked,
        "queries_matching_published_cell_count": n_ok,
        "mismatches": [r for r in per if r.get("checked") and not r["cells_equal"]],
        "per_query": per,
    }


def build():
    import duckdb
    parts, missing = {}, []
    for p in ORDER:
        path = os.path.join(RESULTS_DIR, f"overhead_{p}.json")
        if os.path.exists(path):
            with open(path) as f:
                parts[p] = json.load(f)
        else:
            missing.append(p)

    queries, writeback, sweeps = [], [], []
    for p in ORDER:
        if p not in parts:
            continue
        d = parts[p]
        for q in d["queries"]:
            q = dict(q)
            q["part"] = p
            queries.append(q)
        for w in d.get("writeback", []):
            w = dict(w)
            w["part"] = p
            writeback.append(w)
        for s in d.get("sweeps", []):
            s = dict(s)
            s["part"] = p
            sweeps.append(s)

    out = {
        "experiment": "overhead",
        "question": ("Farsight's own cost at "
                     "scale. Per query, at the paper's batch size and the "
                     "harness's seed: probe iterations, probe time, row-fetch "
                     "time, write-back time, model time, final-query time, "
                     "cells enriched, answer exactness, and wall-clock."),
        "machine": {
            "cores": int(subprocess.check_output(["nproc"]).decode().strip()),
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "duckdb_version": duckdb.__version__,
            "backend": "duckdb, in-memory",
        },
        "method": {
            "runs_per_measurement": 1,
            "timing": "wall-clock seconds from a SINGLE run of each configuration",
            "instrumentation": ("farsight.strategies.Result: iterations, "
                                "probe_time, enrich_time (= fetch_time + "
                                "model_time + writeback_time), final_time"),
            "write_back": ("one batched UPDATE per batch "
                           "(farsight.database.write_back_many), which is what "
                           "Section 6.2 of the paper describes"),
            "workers": 1,
            "allocator": "run_farsight default (rate rank)",
            "exactness": ("every Farsight run asserted equal to run_offline on a "
                          "fresh engine of the same data; the per-query record "
                          "carries the assertion text and exact=true"),
            "oracle": ("every harness oracle is a deterministic dict lookup of the "
                       "dataset's own gold label, so model_time is near zero and "
                       "the measurement isolates Farsight's engine-side cost"),
            "engine_build_excluded": ("engine construction and data load are timed "
                                      "separately as engine_build_seconds and are "
                                      "NOT part of wall_seconds"),
        },
        "projected_model_latencies": {
            "served_llm_ms_per_cell": 43.9,
            "distilbert_ms_per_cell": 3.7,
            "note": ("projected model time is cells x latency, arithmetic on the "
                     "MEASURED cell count; no timing is extrapolated. "
                     "farsight_own_time = probe_time + fetch_time + "
                     "writeback_time."),
        },
        "parts": {p: {k: v for k, v in parts[p].items()
                      if k not in ("queries", "writeback", "sweeps")}
                  for p in parts},
        "parts_missing": missing,
        "queries": queries,
        "writeback_comparison": writeback,
        "batch_size_sweeps": sweeps,
        "totals": {
            "queries_measured": len(queries),
            "all_exact": all(q["exact"] for q in queries),
            "total_cells_enriched_by_farsight": sum(q["cells"] for q in queries),
            "total_farsight_wall_seconds": sum(q["wall_seconds"] for q in queries),
            "total_probe_seconds": sum(q["probe_time"] for q in queries),
            "total_fetch_seconds": sum(q["fetch_time"] for q in queries),
            "total_writeback_seconds": sum(q["writeback_time"] for q in queries),
            "total_model_seconds_measured": sum(q["model_time"] for q in queries),
            "total_final_seconds": sum(q["final_time"] for q in queries),
            "extremes": _extremes(queries),
        },
        "crosscheck_vs_published_harness_runs": _crosscheck(queries),
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(JSON_PATH, "w") as f:
        json.dump(out, f, indent=2)
    return JSON_PATH


if __name__ == "__main__":
    print("wrote", build())
