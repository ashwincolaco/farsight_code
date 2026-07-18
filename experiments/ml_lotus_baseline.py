"""Real LOTUS baseline for the ML-enrichment queries (per-row call-count compare).

LOTUS is LLM-native: it has no non-LLM (sklearn/transformer) path, so the only
apples-to-apples quantity against the ML harness is the resource Farsight prunes,
namely the number of per-row model calls each system issues on the same data and
queries. We make the comparison FAIR to LOTUS: because LOTUS is embedded in
pandas, a competent user pushes the relational join/filter BEFORE the semantic
operator, so on relationally-expressible pruning (selection, join) LOTUS sees only
the surviving rows. The difference appears on WITNESS-based pruning (HAVING over a
virtual aggregate, DISTINCT over a virtual categorical), where the necessary set is
not a relational predicate a user can push, so LOTUS must label every candidate row
while Farsight's probe prunes them.

Each LOTUS semantic operator issues exactly one model call per row it processes
(sem_filter, sem_map). We VERIFY this by running real LOTUS on a sample and
checking calls == sample size, then report the structural full-data count
(= size of the post-pushdown scanned set), which is what a full LOTUS run issues.
This keeps real LM usage bounded while the reported counts are exact.

Run (model served at :8000):
    .venv/bin/python experiments/ml_lotus_baseline.py --sample 600
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from farsight.llm_enrichment import DEFAULT_BASE_URL, DEFAULT_MODEL, wait_for_server
from experiments.lotus_baseline import CallCounter, configure_lotus
from experiments.real_dataset import load_real_data
from experiments.ml_dataset import load_agnews, load_20newsgroups

RESULTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

COMPLAINT_LANGEX = ("The review {body_text} describes a product defect, failure, "
                    "or something that did not work as expected (a complaint)")
LOWRATING_LANGEX = ("Judging only from its text, the review {body_text} expresses "
                    "a low opinion (a star rating of 2 or below out of 5)")
TOPIC_INSTR = "Classify the topic of this text in one word: {text}"

POPULAR_THRESHOLD = 500


def _verify_and_scale(df, scanned_n, op, instr, counter, sample):
    """Run LOTUS on min(sample, len(df)) rows, verify one call per row, and return
    the structural full count = scanned_n (what a full LOTUS run issues)."""
    n = min(sample, len(df))
    sub = df.head(n)
    counter.calls = 0
    t0 = time.perf_counter()
    if op == "sem_filter":
        sub.sem_filter(instr)
    else:
        sub.sem_map(instr)
    wall = time.perf_counter() - t0
    measured = counter.calls
    return {"lotus_calls": int(scanned_n), "measured": int(measured),
            "sample": int(n), "one_call_per_row": measured == n,
            "wall_s_sample": round(wall, 2)}


def run(sample, base_url, model):
    import pandas as pd

    if not wait_for_server(base_url, model, timeout=600):
        raise RuntimeError(f"model server not reachable at {base_url}")
    print("server is up.")
    _, lm = configure_lotus(base_url, model)
    counter = CallCounter()
    counter.wrap(lm)

    out = []

    # ---------- Amazon: join (fair pushdown) + having (no pushdown) ----------
    reviews, products = load_real_data(n_reviews=4000)
    evalr = reviews[1000:]
    rev = pd.DataFrame(evalr)
    prod = pd.DataFrame(products)
    pop = prod[prod["num_ratings_real"] >= POPULAR_THRESHOLD][["product_id"]]
    joined = rev.merge(pop, on="product_id", how="inner")
    print(f"[Amazon] eval reviews={len(rev)} reviews-on-popular={len(joined)}")

    r = _verify_and_scale(joined, len(joined), "sem_filter", COMPLAINT_LANGEX,
                          counter, sample)
    r.update(dataset="Amazon/Magazine", query="Join: complaints\non popular products",
             lever="join-closure", note="fair pushdown: pandas join before sem_filter")
    out.append(r); print(f"  join (boolean):  LOTUS {r['lotus_calls']} calls "
                         f"(sample {r['sample']} -> {r['measured']}, 1/row={r['one_call_per_row']})")

    r = _verify_and_scale(rev, len(rev), "sem_filter", COMPLAINT_LANGEX, counter, sample)
    r.update(dataset="Amazon/Magazine", query="Group-By/Having:\n>=2 complaints",
             lever="HAVING-SUM", note="no relational pushdown for a virtual-aggregate HAVING")
    out.append(r); print(f"  having (boolean):LOTUS {r['lotus_calls']} calls "
                         f"(label every review)")

    r = _verify_and_scale(joined, len(joined), "sem_filter", LOWRATING_LANGEX,
                          counter, sample)
    r.update(dataset="Amazon/Magazine", query="Join: low predicted\nrating on popular",
             lever="join-closure", note="fair pushdown: pandas join before sem_filter")
    out.append(r); print(f"  join (numeric):  LOTUS {r['lotus_calls']} calls")

    # ---------- Categorical: distinct topics (no pushdown) ----------
    for loader, dsname in ((load_agnews, "AG-News"), (load_20newsgroups, "20-Newsgroups")):
        docs = pd.DataFrame(loader()["eval_rows"])
        r = _verify_and_scale(docs, len(docs), "sem_map", TOPIC_INSTR, counter, sample)
        r.update(dataset=dsname, query="Distinct topics", lever="DISTINCT",
                 note="LOTUS sem_map labels every doc; no DISTINCT-witness pruning")
        out.append(r); print(f"[{dsname}] distinct: LOTUS {r['lotus_calls']} calls "
                             f"(sample {r['sample']} -> {r['measured']}, 1/row={r['one_call_per_row']})")

    return {"model": model, "base_url": base_url, "sample": sample,
            "popular_threshold": POPULAR_THRESHOLD, "rows": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=600)
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()

    data = run(args.sample, args.base_url, args.model)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "ml_lotus_results.json")
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    all_one = all(r["one_call_per_row"] for r in data["rows"])
    print(f"\nall one-call-per-row verified: {all_one}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
