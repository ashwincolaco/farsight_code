"""Real ML-enrichment evaluation across multiple datasets and attribute types.

The synthetic harness (``run.py``) uses mock ``f_{A_i}`` and the real-LLM harness
(``real_data.py``) prompts a served model. This harness uses ordinary trained ML
models as the enrichment oracle, to show that Farsight's probe-and-prune saving is
a property of expensive enrichment, not of LLMs:

  Amazon Reviews 2023 (REVIEWS join PRODUCTS)
    is_complaint   BOOLEAN   sklearn LogisticRegression(text)   join-closure, HAVING-SUM
    pred_rating    NUMERIC   sklearn Ridge(text)                join-closure
    (is_complaint also via a DistilBERT-SST2 transformer, for the wall-clock panel)
  AG-News           ARTICLES   topic  CATEGORICAL (4 classes)   DISTINCT-witness
  20-Newsgroups     DOCS       topic  CATEGORICAL (20 classes)  DISTINCT-witness

Every model is trained on a split DISJOINT from the rows it later enriches (no
leakage), and ``predict`` is deterministic, so a cell is a true function of its
text and "exact" is well defined. All strategies share one ``MLEnrichment`` per
dataset (the oracle), so each cell has one value for every strategy; the reported
cost is ``enrich_calls`` (cells a strategy materializes on a cold cache, the
cache-independent quantity), and per-call wall time is reported separately.

Run:
    .venv/bin/python experiments/ml_enrichment_exp.py            # sklearn + transformer
    .venv/bin/python experiments/ml_enrichment_exp.py --no-transformer
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from farsight import Engine, EnrichmentCounter, run_farsight, run_naive, run_offline
from farsight.strategies import run_operator_pipeline
from farsight.database import create_schema, load_rows
from farsight.ml_enrichment import (
    MLEnrichment, fit_text_classifier, fit_text_regressor, hf_pipeline,
)
from farsight.schema import (
    Aggregate, JoinEdge, Predicate, Query, Relation, Schema, VirtualAttribute,
)
from experiments.real_dataset import load_real_data
from experiments.ml_dataset import load_agnews, load_20newsgroups

RESULTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

STRATS = [("Offline", run_offline), ("Naive", run_naive),
          ("OperatorPipeline", run_operator_pipeline), ("Farsight", run_farsight)]

TRANSFORMER_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"


def _free_gpu():
    """Pick the GPU with the most free memory (so the transformer does not fight
    the served vLLM), or None for CPU when CUDA is unavailable."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        free = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
        return int(max(range(len(free)), key=lambda i: free[i]))
    except Exception:
        return None


def _run_query(make_engine, query, schema, counter, backend):
    """Run every strategy on a fresh DB AND a cold oracle cache, so each strategy
    pays its REAL enrichment latency (not a warm-cache lookup). The ML/transformer
    oracle is deterministic (sklearn ``predict`` / temperature-0 transformer), so a
    cell's value is identical whether computed cold or warm; clearing the cache per
    strategy therefore measures true per-strategy wall-clock without affecting the
    Farsight==Offline exactness comparison."""
    answers, out = {}, {}
    for name, fn in STRATS:
        e = make_engine()
        counter.reset()
        backend.cache.clear()
        backend.latencies.clear()
        t0 = time.perf_counter()
        res = fn(e, query, schema, counter)
        wall = time.perf_counter() - t0
        answers[name] = res.answer
        out[name] = {
            "calls": res.enrich_count, "iters": res.iterations,
            "rows": len(res.answer), "wall_s": round(wall, 3),
            "mean_call_ms": round(float(np.mean(backend.latencies)) * 1000, 3)
            if backend.latencies else 0.0,
        }
        e.close()
    exact = answers["Farsight"] == answers["Offline"]
    return out, exact


def _group(dataset, query_label, attr, lever, calls, exact):
    return {"dataset": dataset, "query": query_label, "attr": attr,
            "lever": lever,
            "calls": {k: v["calls"] for k, v in calls.items()},
            "wall_s": {k: v["wall_s"] for k, v in calls.items()},
            "iters": calls["Farsight"]["iters"],
            "answer_rows": calls["Farsight"]["rows"],
            "exact": exact,
            "mean_call_ms": calls["Offline"]["mean_call_ms"]}


# --------------------------------------------------------------------------- #
# Amazon Reviews: boolean + numeric attributes, join / having pruning.
# --------------------------------------------------------------------------- #

def run_amazon(n_reviews, n_train, popular_threshold, with_transformer, groups):
    reviews, products = load_real_data(n_reviews=n_reviews)
    train, evalr = reviews[:n_train], reviews[n_train:]
    print(f"\n[Amazon/Magazine] train={len(train)} eval={len(evalr)} "
          f"products={len(products)}")

    clf = fit_text_classifier([r["body_text"] for r in train],
                              [1 if r["rating_real"] <= 2.0 else 0 for r in train])
    reg = fit_text_regressor([r["body_text"] for r in train],
                             [r["rating_real"] for r in train])
    # held-out oracle quality (incidental to exactness, reported for credibility)
    yt = np.array([1 if r["rating_real"] <= 2.0 else 0 for r in evalr])
    acc = float(np.mean(clf.predict([r["body_text"] for r in evalr]) == yt))
    mae = float(np.mean(np.abs(reg.predict([r["body_text"] for r in evalr])
                               - np.array([r["rating_real"] for r in evalr]))))
    print(f"  oracle quality: is_complaint acc={acc:.3f}  pred_rating MAE={mae:.3f}")

    counter = EnrichmentCounter()
    backend = MLEnrichment(counter=counter)
    is_complaint = VirtualAttribute(
        "is_complaint", "REVIEWS",
        backend.classifier_attr("is_complaint", clf, "body_text", "review_id"),
        cost=1.0, domain_min=0.0, domain_max=1.0)
    pred_rating = VirtualAttribute(
        "pred_rating", "REVIEWS",
        backend.regressor_attr("pred_rating", reg, "body_text", "review_id",
                               clamp=(1.0, 5.0)),
        cost=1.0, domain_min=1.0, domain_max=5.0)
    reviews_rel = Relation("REVIEWS", "review_id",
                           ("review_id", "product_id", "rating_real", "body_text"),
                           (is_complaint, pred_rating))
    products_rel = Relation("PRODUCTS", "product_id",
                            ("product_id", "category_real", "avg_rating_real",
                             "num_ratings_real"), ())
    schema = Schema((reviews_rel, products_rel))
    text_real = {("REVIEWS", "body_text"), ("PRODUCTS", "category_real")}

    def make_engine():
        e = Engine()
        create_schema(e, schema, text_real=text_real)
        load_rows(e, reviews_rel, evalr)
        load_rows(e, products_rel, products)
        return e

    P = popular_threshold
    queries = [
        ("Join: complaints\non popular products", "boolean", "join-closure",
         Query("amazon_join_complaints", ("REVIEWS", "PRODUCTS"),
               joins=(JoinEdge("REVIEWS", "product_id", "PRODUCTS", "product_id"),),
               predicates=(Predicate("PRODUCTS", "num_ratings_real", ">=", P, is_virtual=False),
                           Predicate("REVIEWS", "is_complaint", "=", 1, is_virtual=True)),
               select="REVIEWS.review_id, PRODUCTS.product_id")),
        ("Group-By/Having:\n>=2 complaints", "boolean", "HAVING-SUM",
         Query("amazon_having_complaints", ("REVIEWS",),
               aggregate=Aggregate("REVIEWS", ("product_id",), "SUM",
                                   "is_complaint", ">", 1.0, True),
               select="DISTINCT REVIEWS.product_id")),
        ("Join: low predicted\nrating on popular", "numeric", "join-closure",
         Query("amazon_join_lowpred", ("REVIEWS", "PRODUCTS"),
               joins=(JoinEdge("REVIEWS", "product_id", "PRODUCTS", "product_id"),),
               predicates=(Predicate("PRODUCTS", "num_ratings_real", ">=", P, is_virtual=False),
                           Predicate("REVIEWS", "pred_rating", "<=", 3.0, is_virtual=True)),
               select="REVIEWS.review_id, PRODUCTS.product_id")),
        ("Conjunction: complaint\nAND low rating", "boolean+numeric", "co-predicate",
         Query("amazon_conjunctive_copredicate", ("REVIEWS",),
               predicates=(Predicate("REVIEWS", "is_complaint", "=", 1, is_virtual=True),
                           Predicate("REVIEWS", "pred_rating", "<=", 2.0, is_virtual=True)),
               select="REVIEWS.review_id")),
    ]
    for label, attr, lever, q in queries:
        calls, exact = _run_query(make_engine, q, schema, counter, backend)
        groups.append(_group("Amazon/Magazine", label, attr, lever, calls, exact))
        print(f"  {q.name:30s} O={calls['Offline']['calls']:5d} "
              f"N={calls['Naive']['calls']:5d} F={calls['Farsight']['calls']:5d} "
              f"rows={calls['Farsight']['rows']:4d} exact={exact}")

    transformer = None
    if with_transformer:
        transformer = _amazon_transformer(evalr, products, schema, reviews_rel,
                                          products_rel, text_real, P)
    return transformer


def _amazon_transformer(evalr, products, schema_sklearn, reviews_rel0, products_rel,
                        text_real, P):
    """Amazon Join query with a DistilBERT-SST2 transformer oracle: identical
    pruning structure (closure is value-independent), but a real ~5ms/call model,
    so the saved calls are saved seconds. Returns the wall-clock panel data."""
    print(f"\n[Amazon/Magazine + transformer] loading {TRANSFORMER_MODEL} ...")
    # GPU 0 typically hosts the served vLLM; use GPU 1 when present to avoid
    # contention (falls back to CPU inside hf_pipeline if no CUDA).
    pipe = hf_pipeline("sentiment-analysis", TRANSFORMER_MODEL, device=_free_gpu())
    counter = EnrichmentCounter()
    backend = MLEnrichment(counter=counter)
    is_complaint = VirtualAttribute(
        "is_complaint", "REVIEWS",
        backend.transformer_bool_attr("is_complaint", pipe, "body_text",
                                      "review_id", "NEGATIVE"),
        cost=1.0, domain_min=0.0, domain_max=1.0)
    reviews_rel = Relation("REVIEWS", "review_id",
                           ("review_id", "product_id", "rating_real", "body_text"),
                           (is_complaint,))
    schema = Schema((reviews_rel, products_rel))

    def make_engine():
        e = Engine()
        create_schema(e, schema, text_real=text_real)
        load_rows(e, reviews_rel, evalr)
        load_rows(e, products_rel, products)
        return e

    q = Query("amazon_join_complaints", ("REVIEWS", "PRODUCTS"),
              joins=(JoinEdge("REVIEWS", "product_id", "PRODUCTS", "product_id"),),
              predicates=(Predicate("PRODUCTS", "num_ratings_real", ">=", P, is_virtual=False),
                          Predicate("REVIEWS", "is_complaint", "=", 1, is_virtual=True)),
              select="REVIEWS.review_id, PRODUCTS.product_id")
    calls, exact = _run_query(make_engine, q, schema, counter, backend)
    # Each strategy ran on a COLD cache, so wall_s is the real measured latency.
    mean_ms = calls["Offline"]["mean_call_ms"]
    wall = {k: v["wall_s"] for k, v in calls.items()}
    print(f"  transformer mean_call={mean_ms:.1f}ms  "
          f"Offline {calls['Offline']['calls']} calls ({wall['Offline']}s)  "
          f"Farsight {calls['Farsight']['calls']} calls ({wall['Farsight']}s)  exact={exact}")
    return {"model": TRANSFORMER_MODEL, "query": "Join: complaints on popular products",
            "mean_call_ms": mean_ms,
            "calls": {k: v["calls"] for k, v in calls.items()},
            "wall_s": wall, "exact": exact}


# --------------------------------------------------------------------------- #
# Categorical datasets: topic attribute, DISTINCT-witness pruning.
# --------------------------------------------------------------------------- #

def run_categorical(loader, groups, n_train=None):
    data = loader()
    name, pk, textcol = data["name"], data["pk"], data["text_column"]
    classes = data["classes"]
    train_texts, train_labels = data["train_texts"], data["train_labels"]
    if n_train:
        train_texts, train_labels = train_texts[:n_train], train_labels[:n_train]
    evalr = data["eval_rows"]
    print(f"\n[{name}] train={len(train_texts)} eval={len(evalr)} "
          f"classes={len(classes)}")

    clf = fit_text_classifier(train_texts, train_labels)
    # DISTINCT-witness soundness needs every value the model can emit to be a
    # declared domain value; assert it rather than rely on it implicitly.
    assert set(map(str, clf.classes_)) <= set(classes), \
        "model classes must be a subset of declared domain_values"
    counter = EnrichmentCounter()
    backend = MLEnrichment(counter=counter)
    rel_name = "DOCS"
    topic = VirtualAttribute(
        "topic", rel_name,
        backend.categorical_attr("topic", clf, textcol, pk),
        cost=1.0, domain_values=tuple(classes))
    rel = Relation(rel_name, pk, (pk, textcol, "n_words"), (topic,))
    schema = Schema((rel,))
    text_real = {(rel_name, textcol)}

    def make_engine():
        e = Engine()
        create_schema(e, schema, text_real=text_real)
        load_rows(e, rel, evalr)
        return e

    queries = [
        ("Distinct topics", "categorical", "DISTINCT",
         Query(f"{name}_distinct_topic", (rel_name,),
               distinct_key=(rel_name, "topic"), select="DISTINCT DOCS.topic")),
        ("Distinct topics\n(long docs)", "categorical", "DISTINCT + pushdown",
         Query(f"{name}_distinct_topic_long", (rel_name,),
               predicates=(Predicate(rel_name, "n_words", ">=", 30, is_virtual=False),),
               distinct_key=(rel_name, "topic"), select="DISTINCT DOCS.topic")),
    ]
    for label, attr, lever, q in queries:
        calls, exact = _run_query(make_engine, q, schema, counter, backend)
        groups.append(_group(name, label, attr, lever, calls, exact))
        print(f"  {q.name:34s} O={calls['Offline']['calls']:5d} "
              f"N={calls['Naive']['calls']:5d} F={calls['Farsight']['calls']:5d} "
              f"rows={calls['Farsight']['rows']:3d} exact={exact}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-reviews", type=int, default=4000)
    ap.add_argument("--n-train", type=int, default=1000)
    ap.add_argument("--popular-threshold", type=int, default=500)
    ap.add_argument("--no-transformer", action="store_true")
    ap.add_argument("--out-dir", default=RESULTS_DIR)
    args = ap.parse_args()

    groups = []
    transformer = run_amazon(args.n_reviews, args.n_train, args.popular_threshold,
                             not args.no_transformer, groups)
    run_categorical(load_agnews, groups)
    run_categorical(load_20newsgroups, groups, n_train=8000)

    out = {"backend": Engine().backend, "groups": groups, "transformer": transformer}
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, "ml_results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    all_exact = all(g["exact"] for g in groups) and (
        transformer is None or transformer["exact"])
    print(f"\nALL EXACT: {all_exact}")
    assert all_exact, "every Farsight answer must equal Offline"
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
