"""Exactness gate with a REAL trained ML oracle (not the mock).

These tests train actual scikit-learn models (logistic-regression classifier,
ridge regressor) on a tiny in-memory text corpus and run them through the
unchanged Farsight machinery. They assert the paper's core guarantee on a real
model and every query shape: Farsight (and the Static / Naive baselines) return
exactly the Offline answer. Data is in-memory, so the test is offline, fast, and
deterministic; the point is that the oracle is a genuine ML ``predict``, so the
exactness argument is exercised beyond the deterministic mock.
"""

from __future__ import annotations

import pytest

from farsight import (
    Engine, EnrichmentCounter, run_farsight, run_naive, run_offline,
)
from farsight.strategies import run_operator_pipeline, run_static
from farsight.database import create_schema, load_rows
from farsight.ml_enrichment import (
    MLEnrichment, fit_text_classifier, fit_text_regressor,
)
from farsight.schema import (
    Aggregate, JoinEdge, Predicate, Query, Relation, Schema, VirtualAttribute,
)

COMPLAINT = ["broke after one day", "defective stopped working", "poor quality fell apart",
             "terrible it failed immediately", "cheap junk does not work",
             "arrived damaged and useless", "stopped functioning awful product"]
PRAISE = ["great product i love it", "works perfectly very happy", "excellent quality recommend",
          "fantastic value works well", "wonderful highly recommend this", "amazing love it so much",
          "perfect exactly as described great"]


def _corpus():
    """Deterministic reviews over a few products; rating tracks complaint words."""
    reviews, products = [], []
    rid = 1
    # 6 products, each gets several complaint + praise reviews (so HAVING groups
    # have >1 review and DISTINCT/join pruning have something to prune)
    for pid in range(1, 7):
        products.append({"product_id": pid, "num_ratings_real": 100 * pid})
        for k in range(4):
            reviews.append({"review_id": rid, "product_id": pid,
                            "rating_real": 1.0, "body_text": COMPLAINT[(rid + k) % len(COMPLAINT)]})
            rid += 1
            reviews.append({"review_id": rid, "product_id": pid,
                            "rating_real": 5.0, "body_text": PRAISE[(rid + k) % len(PRAISE)]})
            rid += 1
    return reviews, products


def _amazon_schema():
    reviews, products = _corpus()
    train_t = COMPLAINT + PRAISE
    train_y = [1] * len(COMPLAINT) + [0] * len(PRAISE)
    clf = fit_text_classifier(train_t, train_y)
    reg = fit_text_regressor(train_t, [1.0] * len(COMPLAINT) + [5.0] * len(PRAISE))

    counter = EnrichmentCounter()
    backend = MLEnrichment(counter=counter)
    is_complaint = VirtualAttribute(
        "is_complaint", "REVIEWS",
        backend.classifier_attr("is_complaint", clf, "body_text", "review_id"),
        cost=1.0, domain_min=0.0, domain_max=1.0)
    pred_rating = VirtualAttribute(
        "pred_rating", "REVIEWS",
        backend.regressor_attr("pred_rating", reg, "body_text", "review_id", clamp=(1.0, 5.0)),
        cost=1.0, domain_min=1.0, domain_max=5.0)
    reviews_rel = Relation("REVIEWS", "review_id",
                           ("review_id", "product_id", "rating_real", "body_text"),
                           (is_complaint, pred_rating))
    products_rel = Relation("PRODUCTS", "product_id",
                            ("product_id", "num_ratings_real"), ())
    schema = Schema((reviews_rel, products_rel))
    text_real = {("REVIEWS", "body_text")}

    def make_engine():
        e = Engine()
        create_schema(e, schema, text_real=text_real)
        load_rows(e, reviews_rel, reviews)
        load_rows(e, products_rel, products)
        return e

    return make_engine, schema, counter, backend


def _assert_all_exact(make_engine, query, schema, counter, backend, batch_size=64):
    answers = {}
    for name, fn in [("Offline", run_offline), ("Naive", run_naive),
                     ("OperatorPipeline", run_operator_pipeline),
                     ("Static", run_static), ("Farsight", run_farsight)]:
        e = make_engine()
        counter.reset()
        backend.cache.clear()
        if name == "Farsight":
            res = fn(e, query, schema, counter, batch_size=batch_size)
        else:
            res = fn(e, query, schema, counter)
        answers[name] = (res.answer, res.enrich_count)
        e.close()
    off = answers["Offline"][0]
    for name in ("Naive", "OperatorPipeline", "Static", "Farsight"):
        assert answers[name][0] == off, f"{name} != Offline for {query.name}"
    # Farsight must never enrich more than Naive (structural pruning is monotone)
    assert answers["Farsight"][1] <= answers["Naive"][1]
    return answers


def test_ml_join_boolean_exact():
    make_engine, schema, counter, backend = _amazon_schema()
    q = Query("ml_join_complaints", ("REVIEWS", "PRODUCTS"),
              joins=(JoinEdge("REVIEWS", "product_id", "PRODUCTS", "product_id"),),
              predicates=(Predicate("PRODUCTS", "num_ratings_real", ">=", 400, is_virtual=False),
                          Predicate("REVIEWS", "is_complaint", "=", 1, is_virtual=True)),
              select="REVIEWS.review_id, PRODUCTS.product_id")
    a = _assert_all_exact(make_engine, q, schema, counter, backend)
    assert a["Farsight"][1] < a["Naive"][1]   # the join real predicate prunes


def test_ml_having_boolean_exact():
    make_engine, schema, counter, backend = _amazon_schema()
    q = Query("ml_having_complaints", ("REVIEWS",),
              aggregate=Aggregate("REVIEWS", ("product_id",), "SUM", "is_complaint", ">", 1.0, True),
              select="DISTINCT REVIEWS.product_id")
    _assert_all_exact(make_engine, q, schema, counter, backend)


def test_ml_conjunctive_copredicate_guard():
    """Conjunctive two-attribute query: the co-predicate guard prunes one attribute
    on rows where the other virtual predicate already failed. Exact, and strictly
    fewer calls than materializing both columns."""
    make_engine, schema, counter, backend = _amazon_schema()
    q = Query("ml_conjunctive", ("REVIEWS",),
              predicates=(Predicate("REVIEWS", "is_complaint", "=", 1, is_virtual=True),
                          Predicate("REVIEWS", "pred_rating", "<=", 2.0, is_virtual=True)),
              select="REVIEWS.review_id")
    a = _assert_all_exact(make_engine, q, schema, counter, backend, batch_size=8)
    # the learned-filter rule fires: Farsight enriches fewer cells than Naive,
    # which materializes both virtual columns on every scanned row
    assert a["Farsight"][1] < a["Naive"][1]


def test_ml_numeric_join_exact():
    make_engine, schema, counter, backend = _amazon_schema()
    q = Query("ml_join_lowpred", ("REVIEWS", "PRODUCTS"),
              joins=(JoinEdge("REVIEWS", "product_id", "PRODUCTS", "product_id"),),
              predicates=(Predicate("PRODUCTS", "num_ratings_real", ">=", 400, is_virtual=False),
                          Predicate("REVIEWS", "pred_rating", "<=", 2.0, is_virtual=True)),
              select="REVIEWS.review_id, PRODUCTS.product_id")
    a = _assert_all_exact(make_engine, q, schema, counter, backend)
    assert a["Farsight"][1] < a["Naive"][1]


# --------------------------------------------------------------------------- #
# Categorical attribute: DISTINCT-witness pruning with a real multiclass model.
# --------------------------------------------------------------------------- #

TOPIC_DOCS = {
    "Sports": ["the team won the game", "great match score goal", "player league season win"],
    "Business": ["stock market economy bank", "company profit revenue trade", "investors shares price"],
    "Tech": ["computer software ai chip", "new app code internet", "device gadget hardware tech"],
    "World": ["government election country", "president policy nation vote", "border treaty diplomacy"],
}


def _categorical_schema():
    train_t, train_y = [], []
    for label, docs in TOPIC_DOCS.items():
        for d in docs:
            train_t.append(d)
            train_y.append(label)
    clf = fit_text_classifier(train_t, train_y, min_df=1)  # tiny corpus
    classes = sorted(TOPIC_DOCS)

    # eval docs: many rows so DISTINCT pruning has something to prune
    rows = []
    rid = 1
    for label, docs in TOPIC_DOCS.items():
        for _ in range(30):          # > batch size so DISTINCT pruning can manifest
            d = docs[rid % len(docs)]
            rows.append({"doc_id": rid, "text": d, "n_words": len(d.split())})
            rid += 1

    counter = EnrichmentCounter()
    backend = MLEnrichment(counter=counter)
    topic = VirtualAttribute("topic", "DOCS",
                             backend.categorical_attr("topic", clf, "text", "doc_id"),
                             cost=1.0, domain_values=tuple(classes))
    rel = Relation("DOCS", "doc_id", ("doc_id", "text", "n_words"), (topic,))
    schema = Schema((rel,))

    def make_engine():
        e = Engine()
        create_schema(e, schema, text_real={("DOCS", "text")})
        load_rows(e, rel, rows)
        return e

    return make_engine, schema, counter, backend


def test_ml_distinct_categorical_exact():
    make_engine, schema, counter, backend = _categorical_schema()
    q = Query("ml_distinct_topic", ("DOCS",),
              distinct_key=("DOCS", "topic"), select="DISTINCT DOCS.topic")
    a = _assert_all_exact(make_engine, q, schema, counter, backend, batch_size=16)
    # once all four topics are witnessed, remaining NULL cells are pruned
    assert a["Farsight"][1] < a["Naive"][1]


def test_ml_distinct_categorical_pushdown_exact():
    make_engine, schema, counter, backend = _categorical_schema()
    q = Query("ml_distinct_topic_long", ("DOCS",),
              predicates=(Predicate("DOCS", "n_words", ">=", 4, is_virtual=False),),
              distinct_key=("DOCS", "topic"), select="DISTINCT DOCS.topic")
    _assert_all_exact(make_engine, q, schema, counter, backend, batch_size=16)
