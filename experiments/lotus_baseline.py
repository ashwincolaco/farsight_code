"""Real LOTUS head-to-head on the SAME data, model, and queries.

LOTUS (https://github.com/lotus-data/lotus) is the semantic-operator system the
paper contrasts with. Here we run the REAL lotus-ai package (not the in-harness
OperatorPipeline model), pointed at the SAME locally-served model via litellm
(``model="openai/<model>"``, ``api_base="http://localhost:8000/v1"``,
``api_key="dummy"``), and express the same two queries with LOTUS semantic
operators:

    selection : df.sem_filter("{body_text} <langex>")  after a pandas filter on
                rating_real (the real predicate), so ordinary relational filtering
                does the pushdown and sem_filter only sees rows that pass it.
    join      : pandas-filter PRODUCTS by num_ratings_real, inner-join to REVIEWS
                on product_id, then sem_filter the survivors' body_text.

The langex is the SAME English question as Farsight's enrichment prompt, so the
model decides identically. We count the REAL number of LM calls LOTUS makes by
reading the local server's request counter through a tiny counting proxy is
overkill; instead we count via LOTUS's own usage stats when available, and
ALWAYS via a request-counting wrapper we install around the served endpoint by
querying ``/metrics`` deltas. The robust, model-agnostic method we use here is a
**counting proxy at the litellm layer**: we monkeypatch the LM's completion entry
point to increment a counter per call. If that hook is unavailable we fall back to
``lm.stats`` / ``lm.print_total_usage`` totals.

Run (after the model is served and after experiments/real_data.py has cached the
dataset):
    .venv/bin/python experiments/lotus_baseline.py --n-reviews 1500
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from farsight.llm_enrichment import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    wait_for_server,
)
from experiments.real_dataset import IS_COMPLAINT_QUESTION, load_real_data  # noqa: F401
from experiments.real_data import POPULAR_THRESHOLD, RATING_THRESHOLD

RESULTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

# LOTUS langex: a per-row natural-language predicate over {body_text}. Phrased to
# match IS_COMPLAINT_QUESTION so the model's yes/no decision is the same one
# Farsight's enrichment asks for.
LANGEX = ("The review {body_text} describes a product defect, failure, or "
          "something that did not work as expected (a complaint)")


class CallCounter:
    """Counts the REAL number of LM round-trips LOTUS sends to the served model.

    We wrap ``LM._process_uncached_messages``, the method LOTUS calls with the
    list of prompts that are NOT already in its cache (i.e. the prompts that
    actually hit the model). Each element of that list is one independent prompt
    the served model receives, so summing the list lengths is exactly the number
    of model calls, and is directly comparable to Farsight's per-cell call count.
    Wrapping a normal (non-dunder) method works on the instance; the earlier
    attempt to reassign ``lm.__call__`` did not, because Python resolves dunder
    methods on the class, not the instance."""

    def __init__(self):
        self.calls = 0

    def wrap(self, lm):
        orig = lm._process_uncached_messages

        def counting(uncached_data, *a, **k):
            try:
                self.calls += len(uncached_data)
            except Exception:
                self.calls += 1
            return orig(uncached_data, *a, **k)

        lm._process_uncached_messages = counting
        return lm


def configure_lotus(base_url: str, model: str):
    import lotus
    from lotus.models import LM

    lm = LM(
        model=f"openai/{model}",
        api_base=base_url,
        api_key="dummy",
        temperature=0.0,
    )
    lotus.settings.configure(lm=lm)
    return lotus, lm


def run(n_reviews: int, category: str, base_url: str, model: str):
    import pandas as pd

    reviews, products = load_real_data(category=category, n_reviews=n_reviews)
    print(f"dataset: Amazon-Reviews-2023/{category}  "
          f"reviews={len(reviews)} products={len(products)}")

    if not wait_for_server(base_url, model, timeout=600):
        raise RuntimeError(f"model server not reachable at {base_url}")
    print("server is up.")

    lotus, lm = configure_lotus(base_url, model)
    counter = CallCounter()
    counter.wrap(lm)

    rev_df = pd.DataFrame(reviews)
    prod_df = pd.DataFrame(products)

    results = {}

    # ---- selection: low-rated complaints ----
    counter.calls = 0
    t0 = time.perf_counter()
    sel_in = rev_df[rev_df["rating_real"] <= RATING_THRESHOLD]
    sel_out = sel_in.sem_filter(LANGEX)
    results["selection_low_rated_complaints"] = {
        "lm_calls": counter.calls,
        "scanned_after_real_filter": int(len(sel_in)),
        "answer_rows": int(len(sel_out)),
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    print(f"selection: lm_calls={counter.calls} scanned={len(sel_in)} "
          f"answer={len(sel_out)}")

    # ---- join: complaints on popular products ----
    counter.calls = 0
    t0 = time.perf_counter()
    prod_pop = prod_df[prod_df["num_ratings_real"] >= POPULAR_THRESHOLD]
    joined = rev_df.merge(prod_pop[["product_id"]], on="product_id", how="inner")
    join_out = joined.sem_filter(LANGEX)
    results["join_complaints_on_popular"] = {
        "lm_calls": counter.calls,
        "scanned_after_real_filter": int(len(joined)),
        "answer_rows": int(len(join_out)),
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    print(f"join: lm_calls={counter.calls} scanned={len(joined)} "
          f"answer={len(join_out)}")

    return {
        "dataset": f"Amazon-Reviews-2023/{category}",
        "n_reviews": len(reviews),
        "n_products": len(products),
        "model": model,
        "base_url": base_url,
        "temperature": 0.0,
        "langex": LANGEX,
        "results": results,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-reviews", type=int, default=1500)
    ap.add_argument("--category", default="Magazine_Subscriptions")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()

    out = run(args.n_reviews, args.category, args.base_url, args.model)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "lotus_results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
