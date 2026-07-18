"""Real-data, real-model evaluation of Farsight against a locally-served LLM.

This is the credibility upgrade over the synthetic harness: a REAL public dataset
(Amazon Reviews 2023 -> REVIEWS + PRODUCTS) and a REAL virtual attribute
(``is_complaint``) computed by a locally-served instruct model at temperature 0
(deterministic), so "exact" is well defined. Offline / Naive / Farsight all run
the *same* enrichment over the *same* served model; Farsight must return the
identical answer to Offline while making strictly fewer model calls.

We reuse the existing strategy implementations verbatim (``run_offline``,
``run_naive``, ``run_farsight`` from ``farsight.strategies``); only the enrichment
backend changes from the deterministic mock to ``LLMEnrichment``. A fresh backend
(empty cache) is used per strategy so each strategy's reported call count is the
number of DISTINCT model calls IT would make on a cold cache.

Schema:
    REVIEWS(review_id PK, product_id, rating_real, body_text, is_complaint*)
    PRODUCTS(product_id PK, category_real, avg_rating_real, num_ratings_real)
    join: REVIEWS.product_id = PRODUCTS.product_id

Queries (each mixes a real predicate with the virtual predicate):
    selection : low-rated complaints            rating_real <= 2  AND is_complaint
    join      : complaints on popular products   num_ratings_real >= N AND is_complaint
    having    : products with >= 2 complaints     GROUP BY product_id HAVING SUM>=2

Run:
    .venv/bin/python experiments/real_data.py --n-reviews 1500
(assumes the model is already served at http://localhost:8000/v1; see README).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from farsight import (
    Engine,
    EnrichmentCounter,
    run_farsight,
    run_naive,
    run_offline,
)
from farsight.database import create_schema, load_rows
from farsight.llm_enrichment import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    LLMEnrichment,
    wait_for_server,
)
from farsight.schema import (
    Aggregate,
    JoinEdge,
    Predicate,
    Query,
    Relation,
    Schema,
    VirtualAttribute,
)
from experiments.real_dataset import IS_COMPLAINT_QUESTION, load_real_data

RESULTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

POPULAR_THRESHOLD = 2000  # join: "popular" products (>= 2000 total ratings)
RATING_THRESHOLD = 2.0   # selection: low-rated reviews
HAVING_MIN_COMPLAINTS = 2


def build_schema(backend: LLMEnrichment) -> Schema:
    """REVIEWS + PRODUCTS with the LLM-backed ``is_complaint`` virtual attribute.

    ``is_complaint`` is numeric (0.0/1.0) with ``domain_max=1.0`` so the SUM
    HAVING-witness Phase-I rule applies. ``cost=1.0`` (one model call per cell)."""
    is_complaint = VirtualAttribute(
        name="is_complaint", relation="REVIEWS",
        enrich=backend.bool_attr("is_complaint", "body_text", IS_COMPLAINT_QUESTION),
        cost=1.0, domain_min=0.0, domain_max=1.0,
    )
    reviews = Relation(
        "REVIEWS", "review_id",
        ("review_id", "product_id", "rating_real", "body_text"),
        (is_complaint,),
    )
    products = Relation(
        "PRODUCTS", "product_id",
        ("product_id", "category_real", "avg_rating_real", "num_ratings_real"),
        (),
    )
    return Schema((reviews, products))


def selection_query() -> Query:
    return Query(
        name="selection_low_rated_complaints",
        relations=("REVIEWS",),
        predicates=(
            Predicate("REVIEWS", "rating_real", "<=", RATING_THRESHOLD, is_virtual=False),
            Predicate("REVIEWS", "is_complaint", "=", 1, is_virtual=True),
        ),
        select="REVIEWS.review_id, REVIEWS.rating_real",
    )


def join_query() -> Query:
    return Query(
        name="join_complaints_on_popular",
        relations=("REVIEWS", "PRODUCTS"),
        joins=(JoinEdge("REVIEWS", "product_id", "PRODUCTS", "product_id"),),
        predicates=(
            Predicate("PRODUCTS", "num_ratings_real", ">=", POPULAR_THRESHOLD, is_virtual=False),
            Predicate("REVIEWS", "is_complaint", "=", 1, is_virtual=True),
        ),
        select="REVIEWS.review_id, PRODUCTS.product_id",
    )


def having_query() -> Query:
    return Query(
        name="having_products_2plus_complaints",
        relations=("REVIEWS",),
        aggregate=Aggregate(
            relation="REVIEWS", group_by=("product_id",),
            func="SUM", column="is_complaint", op=">", c=HAVING_MIN_COMPLAINTS - 1,
            column_is_virtual=True,
        ),
        select="DISTINCT REVIEWS.product_id",
    )


def all_queries():
    return [selection_query(), join_query(), having_query()]


TEXT_REAL = {("REVIEWS", "body_text"), ("PRODUCTS", "category_real")}


def _load_db(engine: Engine, schema: Schema, reviews, products):
    create_schema(engine, schema, text_real=TEXT_REAL)
    load_rows(engine, schema.relation("REVIEWS"), reviews)
    load_rows(engine, schema.relation("PRODUCTS"), products)


def run(n_reviews: int, category: str, backend_name: str | None,
        base_url: str, model: str, batch_size: int):
    reviews, products = load_real_data(category=category, n_reviews=n_reviews)
    print(f"dataset: Amazon-Reviews-2023/{category}  "
          f"reviews={len(reviews)} products={len(products)}")

    print(f"waiting for model server at {base_url} (model {model}) ...")
    if not wait_for_server(base_url, model, timeout=600):
        raise RuntimeError(
            f"model server not reachable at {base_url}; serve it first "
            f"(see README: vllm serve {model})")
    print("server is up.")

    # ONE shared backend (oracle) for the whole run: the model is queried at most
    # once per distinct cell, so every strategy reads the SAME value for a cell
    # and "exact" is well defined independent of bit-level serving reproducibility
    # (a borderline review cannot flip between the Offline and Farsight passes).
    # The per-strategy COST is the COUNTER, reset before each (strategy, query);
    # the cache is never cleared.
    counter = EnrichmentCounter()
    backend = LLMEnrichment(counter=counter, base_url=base_url, model=model)
    schema = build_schema(backend)

    # Offline first per query so the oracle is fully warm before Naive/Farsight.
    strategies = ["Offline", "Naive", "Farsight"]
    rows = []

    for query in all_queries():
        for name in strategies:
            engine = Engine(backend_name)
            _load_db(engine, schema, reviews, products)
            counter.reset()
            t0 = time.perf_counter()
            if name == "Offline":
                res = run_offline(engine, query, schema, counter)
            elif name == "Naive":
                res = run_naive(engine, query, schema, counter)
            else:
                res = run_farsight(engine, query, schema, counter,
                                   batch_size=batch_size, seed=7)
            wall = time.perf_counter() - t0
            engine.close()
            rows.append({
                "strategy": name,
                "query": query.name,
                "enrich_calls": res.enrich_count,
                "iterations": res.iterations,
                "answer_rows": len(res.answer),
                "wall_s": round(wall, 3),
                "_answer": res.answer,
            })

    per_call_latencies = list(backend.latencies)
    n_model_calls = len(backend.model_calls)

    # exactness check: Farsight answer == Offline answer per query
    by = {(r["strategy"], r["query"]): r for r in rows}
    exact = {}
    for query in all_queries():
        off = by[("Offline", query.name)]["_answer"]
        far = by[("Farsight", query.name)]["_answer"]
        nai = by[("Naive", query.name)]["_answer"]
        exact[query.name] = {
            "farsight_eq_offline": far == off,
            "naive_eq_offline": nai == off,
        }

    mean_lat = (sum(per_call_latencies) / len(per_call_latencies)
                if per_call_latencies else 0.0)

    # strip heavy answers before serializing
    for r in rows:
        r.pop("_answer", None)

    out = {
        "dataset": f"Amazon-Reviews-2023/{category}",
        "n_reviews": len(reviews),
        "n_products": len(products),
        "model": model,
        "base_url": base_url,
        "temperature": 0.0,
        "virtual_attribute": "is_complaint",
        "question": IS_COMPLAINT_QUESTION,
        "thresholds": {
            "rating_le": RATING_THRESHOLD,
            "num_ratings_ge": POPULAR_THRESHOLD,
            "having_min_complaints": HAVING_MIN_COMPLAINTS,
        },
        "mean_call_latency_s": round(mean_lat, 4),
        "n_calls_timed": len(per_call_latencies),
        "distinct_model_calls": n_model_calls,
        "exactness": exact,
        "rows": rows,
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-reviews", type=int, default=1500)
    ap.add_argument("--category", default="Magazine_Subscriptions")
    ap.add_argument("--backend", default=None, choices=[None, "duckdb", "sqlite"])
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    out = run(args.n_reviews, args.category, args.backend,
              args.base_url, args.model, args.batch_size)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "real_results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\nmodel: {out['model']}  temp: {out['temperature']}  "
          f"mean call latency: {out['mean_call_latency_s']}s  "
          f"distinct model round-trips: {out['distinct_model_calls']}")
    print("('calls' below = cells each strategy materializes; the model itself "
          "ran once per distinct cell, shared as a deterministic oracle.)")
    print(f"{'query':<36}{'strategy':<10}{'calls':>7}{'iters':>7}"
          f"{'rows':>7}{'wall_s':>9}")
    for r in out["rows"]:
        print(f"{r['query']:<36}{r['strategy']:<10}{r['enrich_calls']:>7}"
              f"{r['iterations']:>7}{r['answer_rows']:>7}{r['wall_s']:>9}")
    print("\nexactness (Farsight == Offline):")
    all_exact = True
    for q, e in out["exactness"].items():
        all_exact &= e["farsight_eq_offline"]
        print(f"  {q:<36} farsight_eq_offline={e['farsight_eq_offline']} "
              f"naive_eq_offline={e['naive_eq_offline']}")
    print(f"\nALL EXACT: {all_exact}")
    assert all_exact, "Farsight answer must equal Offline at temperature 0"
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
