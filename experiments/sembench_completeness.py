"""SemBench completeness roll-up: the queries the four in-fragment harnesses had
left out, now RUN and asserted.

This aggregates the machine-readable outputs of the harnesses that actually
execute and assert these queries:
  - ecomm Q8, Q9  -> results/sembench_ecomm_binary_results.json
                     (farsight.binary.run_direct_binary, gold-label binary stub)
  - animals Q6    -> results/sembench_animals_results.json  (entry "Q6")
                     (NOT EXISTS anti-join, faithful tie with Naive)

It re-checks the two invariants on the recorded numbers (faithful:
answer==gold==offline; and farsight <= baseline) and writes a single completeness
record for the appendix. Every number is copied verbatim from an
asserted harness run. Run those harnesses first (this script re-runs them if the
JSONs are missing).

Blocked scenarios (evidenced, not run): the MMQA and cars scenarios ship no local
base tables (files/mmqa/data and files/cars/data are gitignored and absent; the
cars README names the missing labels file files/cars/data/full_data/
car_data_denormalized.csv), so their gold labels cannot be derived locally. They
are recorded here as blockers, not as numbers.

Run:
    .venv/bin/python experiments/sembench_ecomm_binary.py
    .venv/bin/python experiments/sembench_animals.py
    .venv/bin/python experiments/sembench_completeness.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
PY = sys.executable


def _load(name, producer):
    path = os.path.join(RESULTS, name)
    if not os.path.exists(path):
        subprocess.run([PY, os.path.join(ROOT, "experiments", producer)], check=True)
    with open(path) as f:
        return json.load(f)


# One-line predicate summaries (documentation only; the numbers come from the
# harness JSONs).
PREDICATES = {
    "Q8": "text-to-image join: image fits the (>=3000-char) product description",
    "Q9": "image-image self-join: same category & dominant colour, distinct products",
    "Q6": "anti-join: cities with a monkey image AND no monkey audio (NOT EXISTS)",
}


def rows():
    eb = _load("sembench_ecomm_binary_results.json", "sembench_ecomm_binary.py")
    an = _load("sembench_animals_results.json", "sembench_animals.py")

    out = []
    for q in eb["queries"]:
        far, nai, pipe = q["farsight"], q["naive"], q["pipeline"]
        faithful = bool(q["faithful"])
        le = far <= nai
        assert faithful and le, f"ecomm {q['qid']} invariant failed"
        out.append(dict(scenario="ecomm", qid=q["qid"], predicate=PREDICATES[q["qid"]],
                        path="run_direct_binary (Section-4 binary fallback)",
                        farsight=far, naive=nai, pipeline=pipe,
                        faithful=faithful, le_baseline=le,
                        note="separable-or-not binary join; ties the pipeline "
                             "(real pushdown), far below naive all-pairs"))

    q6 = an["queries"]["Q6"]
    c = q6["calls"]
    far, nai, pipe = c["farsight"], c["naive"], c["pipeline"]
    faithful = bool(q6["exact"])
    le = far <= nai
    assert faithful and le and far == nai, "animals Q6 tie invariant failed"
    out.append(dict(scenario="animals", qid="Q6", predicate=PREDICATES["Q6"],
                    path="full materialization of referenced cells (out-of-fragment fallback)",
                    farsight=far, naive=nai, pipeline=pipe,
                    faithful=faithful, le_baseline=le,
                    note="non-monotone anti-join: faithful TIE with naive "
                         "(the honest never-worse-than-baseline case)"))
    return out


BLOCKERS = [
    dict(scenario="mmqa", n_gold_queries=16,
         reason="no local base tables: files/mmqa/data is gitignored and absent; "
                "no raw_results/ground_truth either. Only per-system output CSVs "
                "and a 6-entity website demo sample exist locally, not the "
                "gold-labeled sf_100..sf_800 multimodal tables.",
         missing="files/mmqa/data/ (base tables + gold labels)"),
    dict(scenario="cars", n_gold_queries=10,
         reason="no local base tables: files/cars/data is gitignored and absent. "
                "The README designates files/cars/data/full_data/"
                "car_data_denormalized.csv as the ground-truth/labels file; it is "
                "not present. Only query answer sets (raw_results/ground_truth/"
                "Q*.csv, positive rows only) exist, not the labeled base table.",
         missing="files/cars/data/full_data/car_data_denormalized.csv"),
]


def main():
    covered = rows()
    print(f"{'scenario':>8} {'qid':>4}  {'farsight':>9} {'naive':>10} {'pipeline':>9} "
          f"{'faithful':>8} {'<=base':>7}")
    for r in covered:
        print(f"{r['scenario']:>8} {r['qid']:>4}  {r['farsight']:>9} {r['naive']:>10} "
              f"{r['pipeline']:>9} {str(r['faithful']):>8} {str(r['le_baseline']):>7}")
    print("\nBLOCKED (no local labeled base tables):")
    for b in BLOCKERS:
        print(f"  {b['scenario']:>6} ({b['n_gold_queries']} gold queries) "
              f"-- missing {b['missing']}")

    out = dict(
        summary="Queries previously excluded from the in-fragment SemBench "
                "harnesses, now RUN and asserted (faithful and never worse than "
                "baseline). Numbers copied from asserted harness runs.",
        invariants=["answer == gold == offline (faithful)",
                    "farsight <= naive (never worse than the all-pairs baseline)"],
        newly_covered=covered,
        blocked=BLOCKERS)
    path = os.path.join(RESULTS, "sembench_completeness.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {os.path.relpath(path, ROOT)}")
    return out


if __name__ == "__main__":
    main()
