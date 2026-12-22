"""Table 3 rows outside the overhead harness.

experiments/studies/overhead.py regenerates 47 deterministic-oracle queries
(Table 3's synthetic, wildlife, movie one-film, e-commerce, medical, ABCD,
AirDialogue and iPDB rows). This driver regenerates the rest by calling the
paper's own harnesses unchanged, under run_farsight's default allocator:

  ml        experiments/ml_enrichment_exp.py run_amazon (no transformer panel)
            and run_categorical (AG News, 20 Newsgroups n_train=8000): the
            Amazon complaint count (HAVING) and conjunction rows, the distinct
            topics rows. Every strategy on a fresh engine and a cold oracle cache.
  movie     experiments/sembench_movie.py main(): Q1 (all positive reviews),
            the one-film pair rows Q5/Q6/Q7 and the all-films pair row.
  fallback  the seven out-of-fragment queries: wildlife Q1, Q2, Q6 through
            experiments/sembench_animals.py main(), wildlife Q3, Q4, Q10 through
            experiments/studies/inventory.py run_wildlife_argmax(), medical Q6
            through experiments/sembench_medical_full.py main().

The harnesses assert Farsight == Offline (fresh engines) and, where they have
one, the benchmark's gold SQL; the ml part asserts it here.

Run:  .venv/bin/python experiments/paper/table3_extra.py --part ml|movie|fallback
Out:  results/paper/table3_<part>.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

OUT_DIR = os.path.join(ROOT, "results", "paper")
ALLOCATOR = "run_farsight default: a fresh farsight.allocate.RateRankAllocator per run"


def part_ml():
    import experiments.ml_enrichment_exp as ml
    from experiments.ml_dataset import load_20newsgroups, load_agnews
    groups = []
    ml.run_amazon(4000, 1000, 500, False, groups)        # the harness defaults
    ml.run_categorical(load_agnews, groups)
    ml.run_categorical(load_20newsgroups, groups, n_train=8000)
    assert all(g["exact"] for g in groups), "a Farsight answer != Offline"
    return {"harness": "experiments/ml_enrichment_exp.py (run_amazon with n_reviews=4000, "
                       "n_train=1000, popular_threshold=500, no transformer; "
                       "run_categorical AG News and 20 Newsgroups n_train=8000)",
            "batch_size": 64, "seed": 0, "groups": groups,
            "assertion": "per query, Farsight's answer == Offline's (fresh engine, "
                         "cold oracle cache per strategy); all true"}


def part_movie():
    import experiments.sembench_movie as mv
    out = mv.main()
    return {"harness": "experiments/sembench_movie.py main()", **out}


def part_fallback():
    import experiments.sembench_animals as an
    import experiments.sembench_medical_full as med
    from experiments.studies.inventory import run_wildlife_argmax
    animals = an.main()
    argmax = run_wildlife_argmax()
    medical = med.main()
    rows = []
    for qid in ("Q1", "Q2", "Q6"):
        e = animals["queries"][qid]
        rows.append({"benchmark": "SemBench wildlife", "qid": qid, "shape": e["shape"],
                     "in_fragment": e["in_fragment"], "calls": e["calls"],
                     "farsight_eq_naive": e["calls"]["farsight"] == e["calls"]["naive"],
                     "gold_match": bool(e.get("exact")),
                     "source": "experiments/sembench_animals.py main()"})
    for qid in ("Q3", "Q4", "Q10"):
        e = argmax[qid]
        rows.append({"benchmark": "SemBench wildlife", "qid": qid, "shape": e["shape"],
                     "in_fragment": False, "calls": e["calls"],
                     "farsight_eq_naive": e["farsight_eq_naive"],
                     "gold_match": e["gold_match"],
                     "farsight_eq_offline_asserted": e["farsight_eq_offline_asserted"],
                     "source": "experiments/studies/inventory.py run_wildlife_argmax()"})
    e = medical["queries"]["Q6"]
    rows.append({"benchmark": "SemBench medical", "qid": "Q6", "shape": e["shape"],
                 "in_fragment": e["in_fragment"], "calls": e["calls"],
                 "farsight_eq_naive": e["calls"]["farsight"] == e["calls"]["naive"],
                 "gold_match": e["faithful"],
                 "source": "experiments/sembench_medical_full.py main()"})
    return {"rows": rows,
            "all_farsight_eq_naive": all(r["farsight_eq_naive"] for r in rows),
            "all_gold_match": all(r["gold_match"] for r in rows),
            "animals_full": animals, "animals_argmax": argmax, "medical_full": medical}


PARTS = {"ml": part_ml, "movie": part_movie, "fallback": part_fallback}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=sorted(PARTS))
    args = ap.parse_args()
    t0 = time.perf_counter()
    out = PARTS[args.part]()
    out["allocator"] = ALLOCATOR
    out["wall_s"] = round(time.perf_counter() - t0, 1)
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"table3_{args.part}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1, default=str)
    print(f"wrote {path} ({out['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
