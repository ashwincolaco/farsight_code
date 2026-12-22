"""Merge the per-row allocator runs into results/studies/allocators.json.

Reads results/studies/allocators_<group>*.json (written by allocators.py) and
attaches each row's rival count from the existing results files, with the file
and key path it came from.
"""

from __future__ import annotations

import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(RES, "studies")

ALLOC_ORDER = ["proportional", "round_robin", "selective_first",
               "selective_first_reverse"]

ALLOC_DESC = {
    "proportional": "farsight.allocate.allocate_budget: B_i proportional to "
                    "|nf[A_i]|/cost(f_i), Equation 1 of the paper",
    "round_robin": "farsight.allocate.allocate_round_robin: split B equally "
                   "across attributes with pending cells",
    "selective_first": "experiments.ipdb_alloc_followup.allocate_selective_first: "
                       "whole batch to the attribute with the smallest nonzero "
                       "probe result, ties broken by attribute name (ascending)",
    "selective_first_reverse": "same rule, ties broken by REVERSE attribute name "
                               "(descending), so tied rows show the other outcome",
}


def _jload(rel):
    with open(os.path.join(RES, rel)) as f:
        return json.load(f)


def rivals():
    """Rival counts pulled from the existing results files, with provenance."""
    out = {}

    r = _jload("results.json")
    hit = [x for x in r["rows"] if x["query"] == "defect_complaint_join"
           and x["strategy"] == "OperatorPipeline"]
    out["synthetic_defect_complaint_join"] = {
        "system": "pipeline model (P)", "cells": hit[0]["enrich_calls"],
        "source": "results/results.json rows[query=defect_complaint_join,"
                  "strategy=OperatorPipeline].enrich_calls"}

    m = _jload("ml_results.json")
    g = [x for x in m["groups"] if "Conjunction" in x["query"]][0]
    out["amazon_ml_conjunction"] = {
        "system": "pipeline model (P)", "cells": g["calls"]["OperatorPipeline"],
        "source": "results/ml_results.json groups[query='Conjunction: complaint "
                  "AND low rating'].calls.OperatorPipeline"}

    p = _jload("palimpzest_baseline.json")
    out["sembench_medical_q5"] = {
        "system": "Palimpzest (Z), measured",
        "cells": p["queries"]["sembench_medical_q5"]["measured"]["stub_requests"],
        "source": "results/palimpzest_baseline.json queries.sembench_medical_q5."
                  "measured.stub_requests"}
    out["sembench_ecomm_Q13"] = {
        "system": "Palimpzest (Z), measured",
        "cells": p["queries"]["sembench_ecomm_q13"]["measured"]["stub_requests"],
        "source": "results/palimpzest_baseline.json queries.sembench_ecomm_q13."
                  "measured.stub_requests"}

    e = _jload("sembench_ecomm_results.json")
    for q in e["queries"]:
        if not q.get("in_fragment"):
            continue
        key = f"sembench_ecomm_{q['qid']}"
        if key in out:
            continue
        out[key] = {"system": "pipeline model (P)", "cells": q["calls"]["pipeline"],
                    "source": f"results/sembench_ecomm_results.json "
                              f"queries[{q['qid']}].calls.pipeline"}

    u = _jload("uqe_labelhiding.json")
    q = [x for x in u["queries"] if x["id"] == "abcd_a2_copred"][0]
    out["abcd_two_conjunct"] = {
        "system": "pipeline model (P)", "cells": q["counts"]["operator"],
        "source": "results/uqe_labelhiding.json queries[abcd_a2_copred].counts.operator"}

    i = _jload("ipdb_semanticmovies_results.json")
    fv1 = i["queries"]["FV1"]
    out["ipdb_fv1"] = {
        "system": "iPDB (i), measured", "cells": fv1["ipdb_measured"]["tuples"],
        "requests": fv1["ipdb_measured"]["requests"],
        "source": "results/ipdb_semanticmovies_results.json queries.FV1."
                  "ipdb_measured.tuples"}
    return out


def prior_farsight():
    """The Farsight (proportional) count already on file for the same row, as a
    reproduction cross-check."""
    out = {}
    r = _jload("results.json")
    hit = [x for x in r["rows"] if x["query"] == "defect_complaint_join"
           and x["strategy"] == "Farsight"][0]
    out["synthetic_defect_complaint_join"] = (hit["enrich_calls"],
        "results/results.json rows[defect_complaint_join,Farsight].enrich_calls")
    m = _jload("ml_results.json")
    g = [x for x in m["groups"] if "Conjunction" in x["query"]][0]
    out["amazon_ml_conjunction"] = (g["calls"]["Farsight"],
        "results/ml_results.json groups[Conjunction].calls.Farsight")
    med = _jload("sembench_medical_results.json")
    out["sembench_medical_q5"] = (med["farsight"],
        "results/sembench_medical_results.json farsight")
    e = _jload("sembench_ecomm_results.json")
    for q in e["queries"]:
        if q.get("in_fragment"):
            out[f"sembench_ecomm_{q['qid']}"] = (q["calls"]["farsight"],
                f"results/sembench_ecomm_results.json queries[{q['qid']}].calls.farsight")
    u = _jload("uqe_labelhiding.json")
    q = [x for x in u["queries"] if x["id"] == "abcd_a2_copred"][0]
    out["abcd_two_conjunct"] = (q["counts"]["farsight"],
        "results/uqe_labelhiding.json queries[abcd_a2_copred].counts.farsight")
    i = _jload("ipdb_semanticmovies_results.json")
    out["ipdb_fv1"] = (i["queries"]["FV1"]["calls"]["farsight"],
        "results/ipdb_semanticmovies_results.json queries.FV1.calls.farsight")
    return out


def main():
    parts = sorted(glob.glob(os.path.join(OUT, "allocators_*.json")))
    parts = [p for p in parts if os.path.basename(p) != "allocators.json"]
    rows, walls = [], {}
    for p in parts:
        with open(p) as f:
            d = json.load(f)
        walls[os.path.basename(p)] = d.get("wall_seconds")
        rows.extend(d["rows"])

    rv, prior = rivals(), prior_farsight()
    for r in rows:
        r["rival"] = rv.get(r["row"])
        if r["row"] in prior:
            c, src = prior[r["row"]]
            r["prior_farsight_proportional"] = {
                "cells": c, "source": src,
                "matches_this_run": c == r["runs"]["proportional"]["total_cells"]}

    order = ["synthetic_defect_complaint_join", "amazon_ml_conjunction",
             "sembench_medical_q5", "sembench_ecomm_Q1", "sembench_ecomm_Q2",
             "sembench_ecomm_Q5", "sembench_ecomm_Q6", "sembench_ecomm_Q7",
             "sembench_ecomm_Q10", "sembench_ecomm_Q11", "sembench_ecomm_Q12",
             "sembench_ecomm_Q13", "sembench_ecomm_Q14", "abcd_two_conjunct",
             "ipdb_fv1"]
    rows.sort(key=lambda r: order.index(r["row"]) if r["row"] in order else 99)

    summary = {}
    for r in rows:
        cells = {k: r["runs"][k]["total_cells"] for k in ALLOC_ORDER}
        sizes = r["initial_probe_sizes"]
        mn = min(sizes.values())
        tied = sorted(a for a, v in sizes.items() if v == mn)
        summary[r["row"]] = {
            "cells": cells,
            "best_allocator": ("tie (all equal)" if len(set(cells.values())) == 1
                               else min(cells, key=lambda k: cells[k])),
            "worst_allocator": ("tie (all equal)" if len(set(cells.values())) == 1
                                else max(cells, key=lambda k: cells[k])),
            "min_cells": min(cells.values()), "max_cells": max(cells.values()),
            "spread_cells": max(cells.values()) - min(cells.values()),
            "worst_over_best": round(max(cells.values()) / min(cells.values()), 3),
            "proportional_over_best": round(
                cells["proportional"] / min(cells.values()), 3),
            "selective_first_tie_at_iteration_1": len(tied) > 1,
            "smallest_initial_probe_attributes": tied,
        }
    wins = {k: sum(1 for v in summary.values()
                   if v["cells"][k] == v["min_cells"]) for k in ALLOC_ORDER}
    losses = {k: sum(1 for v in summary.values()
                     if v["cells"][k] == v["max_cells"]) for k in ALLOC_ORDER}

    doc = {
        "experiment": "allocators",
        "question": ("on every Table 3 row whose "
                     "virtual attributes are coupled, what does each budget "
                     "allocator cost?"),
        "allocators": ALLOC_DESC,
        "invariant": ("allocation is a scheduling policy only: every run below is "
                      "asserted to return the same answer as run_offline on a "
                      "fresh engine of the same data (exact_equals_offline)"),
        "rows": rows,
        "summary_per_row": summary,
        "rows_where_allocator_is_cheapest": wins,
        "rows_where_allocator_is_most_expensive": losses,
        "n_rows": len(rows),
        "wall_seconds_per_group": walls,
        "wall_seconds_total_sequential": round(
            sum(v for v in walls.values() if v), 1),
        "all_exact": all(run["exact_equals_offline"]
                         for r in rows for run in r["runs"].values()),
    }
    with open(os.path.join(OUT, "allocators.json"), "w") as f:
        json.dump(doc, f, indent=1)
    print(f"wrote {OUT}/allocators.json ({len(rows)} rows)")


if __name__ == "__main__":
    main()
