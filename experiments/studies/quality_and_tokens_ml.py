"""quality_and_tokens, part 1: ML-oracle quality.

How accurate are the ML oracles, and what do the end-to-end query answers look
like when the oracle is a trained classifier instead of the gold label?

We retrain each oracle EXACTLY as experiments/ml_enrichment_exp.py does (same
loaders, same splits, same seeds, same fit_text_classifier/fit_text_regressor),
measure held-out quality against the gold labels, then run each ML-oracle query
of Table 3 twice: once with the trained-model oracle (Farsight, asserted equal
to Offline) and once with a gold-label oracle (Offline), and score the answer
rows of the first against the second.

No LLM calls, no GPU. DuckDB is pinned to 4 threads.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

import numpy as np

from farsight import Engine, EnrichmentCounter, run_farsight, run_offline
from farsight.database import create_schema, load_rows
from farsight.ml_enrichment import MLEnrichment, fit_text_classifier, fit_text_regressor
from farsight.schema import (
    Aggregate, JoinEdge, Predicate, Query, Relation, Schema, VirtualAttribute,
)
from experiments.ml_dataset import load_agnews, load_20newsgroups
from experiments.real_dataset import load_real_data

CODE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(CODE_DIR, "results", "studies", "_qt_ml.json")

# harness defaults (experiments/ml_enrichment_exp.py main())
N_REVIEWS, N_TRAIN, POPULAR = 4000, 1000, 500
NEWS_N_TRAIN = 8000            # run_categorical(load_20newsgroups, n_train=8000)
COMPLAINT_RATING_CUTOFF = 2.0  # is_complaint label rule in the harness


def engine4() -> Engine:
    e = Engine()
    if e.backend == "duckdb":
        e.execute("SET threads TO 4")
    return e


def prf(pred, gold):
    pred, gold = set(pred), set(gold)
    tp = len(pred & gold)
    p = tp / len(pred) if pred else (1.0 if not gold else 0.0)
    r = tp / len(gold) if gold else (1.0 if not pred else 0.0)
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"n_pred": len(pred), "n_gold": len(gold), "tp": tp,
            "precision": round(p, 6), "recall": round(r, 6), "f1": round(f, 6)}


def macro_f1(y_true, y_pred, labels):
    fs = []
    per = {}
    for c in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        per[c] = {"precision": round(pr, 6), "recall": round(rc, 6),
                  "f1": round(f, 6), "support": tp + fn}
        fs.append(f)
    return float(np.mean(fs)), per


def run_pair(make_engine, query, schema_clf, schema_gold, counter):
    """Farsight under the trained oracle (asserted == Offline) vs Offline under
    the gold oracle. Returns (clf_answer, gold_answer, meta)."""
    e = make_engine(schema_clf)
    off = run_offline(e, query, schema_clf, counter)
    e.close()
    e = make_engine(schema_clf)
    fs = run_farsight(e, query, schema_clf, counter)
    e.close()
    exact = fs.answer == off.answer
    e = make_engine(schema_gold)
    gold = run_offline(e, query, schema_gold, counter)
    e.close()
    meta = {"farsight_equals_offline": bool(exact),
            "offline_calls": off.enrich_count, "farsight_calls": fs.enrich_count,
            "farsight_iterations": fs.iterations,
            "rows_clf_oracle": len(fs.answer), "rows_gold_oracle": len(gold.answer)}
    assert exact, f"{query.name}: Farsight answer != Offline answer"
    return fs.answer, gold.answer, meta


# --------------------------------------------------------------------------- #
# Amazon
# --------------------------------------------------------------------------- #

def amazon(out):
    t0 = time.perf_counter()
    reviews, products = load_real_data(n_reviews=N_REVIEWS)
    train, evalr = reviews[:N_TRAIN], reviews[N_TRAIN:]
    ytr = [1 if r["rating_real"] <= COMPLAINT_RATING_CUTOFF else 0 for r in train]
    clf = fit_text_classifier([r["body_text"] for r in train], ytr)
    reg = fit_text_regressor([r["body_text"] for r in train],
                             [r["rating_real"] for r in train])
    print(f"[amazon] train={len(train)} eval={len(evalr)} products={len(products)}")

    texts = [r["body_text"] for r in evalr]
    y_gold = [1 if r["rating_real"] <= COMPLAINT_RATING_CUTOFF else 0 for r in evalr]
    y_hat = [int(v) for v in clf.predict(texts)]
    acc = float(np.mean(np.array(y_hat) == np.array(y_gold)))
    mf1, per = macro_f1(y_gold, y_hat, [0, 1])
    raw = reg.predict(texts)
    clamped = np.clip(raw, 1.0, 5.0)          # the oracle clamps to [1,5]
    gold_r = np.array([r["rating_real"] for r in evalr], dtype=float)
    out["oracles"]["amazon_is_complaint"] = {
        "dataset": "Amazon Reviews 2023, Magazine_Subscriptions, "
                   f"first {N_REVIEWS} reviews with text (cached)",
        "model": "TfidfVectorizer(min_df=2, ngram_range=(1,2), max_features=50000, "
                 "sublinear_tf=True) + LogisticRegression(max_iter=2000, C=4.0, "
                 "random_state=0)",
        "train_rows": len(train), "eval_rows": len(evalr),
        "split": "reviews[:1000] train / reviews[1000:] held out (harness default)",
        "label_rule": "is_complaint = 1 iff rating_real <= 2.0, else 0 "
                      "(the harness's training label; the same rule on the "
                      "held-out rows' true star rating is the gold label)",
        "accuracy": round(acc, 6), "macro_f1": round(mf1, 6),
        "per_class": per,
        "positive_rate_gold": round(float(np.mean(y_gold)), 6),
        "positive_rate_pred": round(float(np.mean(y_hat)), 6)}
    out["oracles"]["amazon_pred_rating"] = {
        "dataset": "same rows as amazon_is_complaint",
        "model": "same TF-IDF + Ridge(alpha=1.0); oracle clamps to [1,5]",
        "train_rows": len(train), "eval_rows": len(evalr),
        "mae_clamped": round(float(np.mean(np.abs(clamped - gold_r))), 6),
        "mae_raw": round(float(np.mean(np.abs(raw - gold_r))), 6),
        "rmse_clamped": round(float(np.sqrt(np.mean((clamped - gold_r) ** 2))), 6),
        "gold": "rating_real (the true star rating)"}
    print(f"  is_complaint acc={acc:.4f} macroF1={mf1:.4f}; "
          f"pred_rating MAE={out['oracles']['amazon_pred_rating']['mae_clamped']:.4f}")

    counter = EnrichmentCounter()
    backend = MLEnrichment(counter=counter)
    gold_backend = MLEnrichment(counter=counter)
    by_id = {r["review_id"]: r for r in evalr}

    # gold oracles: read the row's own true rating
    def gold_is_complaint(row):
        counter.record("is_complaint")
        return 1.0 if by_id[row["review_id"]]["rating_real"] <= COMPLAINT_RATING_CUTOFF else 0.0

    def gold_pred_rating(row):
        counter.record("pred_rating")
        return float(by_id[row["review_id"]]["rating_real"])

    def build(ic_enrich, pr_enrich):
        ic = VirtualAttribute("is_complaint", "REVIEWS", ic_enrich, cost=1.0,
                              domain_min=0.0, domain_max=1.0)
        pr = VirtualAttribute("pred_rating", "REVIEWS", pr_enrich, cost=1.0,
                              domain_min=1.0, domain_max=5.0)
        rev = Relation("REVIEWS", "review_id",
                       ("review_id", "product_id", "rating_real", "body_text"),
                       (ic, pr))
        prod = Relation("PRODUCTS", "product_id",
                        ("product_id", "category_real", "avg_rating_real",
                         "num_ratings_real"), ())
        return Schema((rev, prod))

    schema_clf = build(
        backend.classifier_attr("is_complaint", clf, "body_text", "review_id"),
        backend.regressor_attr("pred_rating", reg, "body_text", "review_id",
                               clamp=(1.0, 5.0)))
    schema_gold = build(gold_is_complaint, gold_pred_rating)
    text_real = {("REVIEWS", "body_text"), ("PRODUCTS", "category_real")}

    def make_engine(schema):
        e = engine4()
        create_schema(e, schema, text_real=text_real)
        load_rows(e, schema.relation("REVIEWS"), evalr)
        load_rows(e, schema.relation("PRODUCTS"), products)
        return e

    queries = [
        ("amazon_having_complaints", "Amazon, per-product complaint count",
         "HAVING (Table 3)", True,
         Query("amazon_having_complaints", ("REVIEWS",),
               aggregate=Aggregate("REVIEWS", ("product_id",), "SUM",
                                   "is_complaint", ">", 1.0, True),
               select="DISTINCT REVIEWS.product_id")),
        ("amazon_conjunctive_copredicate",
         "Amazon, complaint AND low predicted rating", "conjunction (Table 3)", True,
         Query("amazon_conjunctive_copredicate", ("REVIEWS",),
               predicates=(Predicate("REVIEWS", "is_complaint", "=", 1, is_virtual=True),
                           Predicate("REVIEWS", "pred_rating", "<=", 2.0, is_virtual=True)),
               select="REVIEWS.review_id")),
        ("amazon_join_complaints", "Amazon (ML oracle), complaints on popular products",
         "join-closure (ML analogue of the vLLM popular-products-join row)", False,
         Query("amazon_join_complaints", ("REVIEWS", "PRODUCTS"),
               joins=(JoinEdge("REVIEWS", "product_id", "PRODUCTS", "product_id"),),
               predicates=(Predicate("PRODUCTS", "num_ratings_real", ">=", POPULAR, is_virtual=False),
                           Predicate("REVIEWS", "is_complaint", "=", 1, is_virtual=True)),
               select="REVIEWS.review_id, PRODUCTS.product_id")),
        ("amazon_join_lowpred", "Amazon (ML oracle), low predicted rating on popular",
         "join-closure (ML analogue of the vLLM low-rated-selection row)", False,
         Query("amazon_join_lowpred", ("REVIEWS", "PRODUCTS"),
               joins=(JoinEdge("REVIEWS", "product_id", "PRODUCTS", "product_id"),),
               predicates=(Predicate("PRODUCTS", "num_ratings_real", ">=", POPULAR, is_virtual=False),
                           Predicate("REVIEWS", "pred_rating", "<=", 3.0, is_virtual=True)),
               select="REVIEWS.review_id, PRODUCTS.product_id")),
    ]
    for qid, label, lever, in_t3, q in queries:
        a_clf, a_gold, meta = run_pair(make_engine, q, schema_clf, schema_gold, counter)
        rec = {"qid": qid, "label": label, "lever": lever, "in_table3": in_t3,
               "dataset": "Amazon/Magazine (3,000 held-out reviews, 1,075 products)",
               "answer_prf": prf(a_clf, a_gold), **meta}
        out["queries"].append(rec)
        print(f"  {qid:34s} P={rec['answer_prf']['precision']:.3f} "
              f"R={rec['answer_prf']['recall']:.3f} F1={rec['answer_prf']['f1']:.3f} "
              f"exact={meta['farsight_equals_offline']}")
    print(f"[amazon] {time.perf_counter()-t0:.1f}s")


# --------------------------------------------------------------------------- #
# Categorical topic datasets
# --------------------------------------------------------------------------- #

def _clean(text, cap=1500):
    return re.sub(r"\s+", " ", (text or "").strip())[:cap]


def agnews_gold(data):
    from datasets import load_dataset
    ds = load_dataset("ag_news")["test"]
    classes = data["classes"]
    labels, texts = ds["label"], ds["text"]
    gold, mism = {}, 0
    for i, row in enumerate(data["eval_rows"]):
        if _clean(texts[i]) != row["text"]:
            mism += 1
        gold[row["article_id"]] = classes[labels[i]]
    return gold, mism


def news20_gold(data):
    from sklearn.datasets import fetch_20newsgroups
    te = fetch_20newsgroups(subset="test", remove=("headers", "footers", "quotes"),
                            random_state=7)
    names = list(te.target_names)
    kept = [(names[t], _clean(d)) for d, t in zip(te.data, te.target)
            if len(_clean(d).split()) >= 5]
    gold, mism = {}, 0
    for row, (lab, txt) in zip(data["eval_rows"], kept):
        if txt != row["text"]:
            mism += 1
        gold[row["doc_id"]] = lab
    return gold, mism


def categorical(loader, gold_fn, key, out, n_train=None):
    t0 = time.perf_counter()
    data = loader()
    name, pk, textcol, classes = (data["name"], data["pk"], data["text_column"],
                                  data["classes"])
    tt, tl = data["train_texts"], data["train_labels"]
    if n_train:
        tt, tl = tt[:n_train], tl[:n_train]
    evalr = data["eval_rows"]
    clf = fit_text_classifier(tt, tl)
    gold_map, mism = gold_fn(data)
    print(f"[{name}] train={len(tt)} eval={len(evalr)} classes={len(classes)} "
          f"gold_text_mismatches={mism}")
    assert mism == 0, f"{name}: gold alignment mismatch on {mism} rows"

    y_hat = [str(v) for v in clf.predict([r[textcol] for r in evalr])]
    y_gold = [gold_map[r[pk]] for r in evalr]
    acc = float(np.mean([a == b for a, b in zip(y_hat, y_gold)]))
    mf1, per = macro_f1(y_gold, y_hat, classes)
    out["oracles"][key] = {
        "dataset": f"{name} ({data['domain']}), harness cache "
                   f"results/ml_data_{key}.json",
        "model": "TF-IDF(1,2) + LogisticRegression(max_iter=2000, C=4.0, seed=0)",
        "train_rows": len(tt), "eval_rows": len(evalr), "classes": len(classes),
        "gold": "dataset's own topic label for the held-out row",
        "accuracy": round(acc, 6), "macro_f1": round(mf1, 6), "per_class": per}
    print(f"  acc={acc:.4f} macroF1={mf1:.4f}")

    counter = EnrichmentCounter()
    backend = MLEnrichment(counter=counter)

    def gold_enrich(row):
        counter.record("topic")
        return gold_map[row[pk]]

    def build(enrich):
        topic = VirtualAttribute("topic", "DOCS", enrich, cost=1.0,
                                 domain_values=tuple(classes))
        rel = Relation("DOCS", pk, (pk, textcol, "n_words"), (topic,))
        return Schema((rel,))

    schema_clf = build(backend.categorical_attr("topic", clf, textcol, pk))
    schema_gold = build(gold_enrich)
    text_real = {("DOCS", textcol)}

    def make_engine(schema):
        e = engine4()
        create_schema(e, schema, text_real=text_real)
        load_rows(e, schema.relation("DOCS"), evalr)
        return e

    queries = [
        (f"{key}_distinct_topic", f"{name}, distinct topics", "saturation (Table 3)",
         True, Query(f"{name}_distinct_topic", ("DOCS",),
                     distinct_key=("DOCS", "topic"), select="DISTINCT DOCS.topic")),
        (f"{key}_distinct_topic_long", f"{name}, distinct topics (long docs)",
         "saturation + pushdown", False,
         Query(f"{name}_distinct_topic_long", ("DOCS",),
               predicates=(Predicate("DOCS", "n_words", ">=", 30, is_virtual=False),),
               distinct_key=("DOCS", "topic"), select="DISTINCT DOCS.topic")),
    ]
    for qid, label, lever, in_t3, q in queries:
        a_clf, a_gold, meta = run_pair(make_engine, q, schema_clf, schema_gold, counter)
        rec = {"qid": qid, "label": label, "lever": lever, "in_table3": in_t3,
               "dataset": f"{name}, {len(evalr)} held-out documents",
               "answer_prf": prf(a_clf, a_gold),
               "answer_clf_oracle": sorted(r[0] for r in a_clf),
               "answer_gold_oracle": sorted(r[0] for r in a_gold), **meta}
        out["queries"].append(rec)
        print(f"  {qid:34s} P={rec['answer_prf']['precision']:.3f} "
              f"R={rec['answer_prf']['recall']:.3f} F1={rec['answer_prf']['f1']:.3f} "
              f"exact={meta['farsight_equals_offline']}")
    print(f"[{name}] {time.perf_counter()-t0:.1f}s")


def main():
    t0 = time.perf_counter()
    out = {"oracles": {}, "queries": [],
           "notes": {
               "answer_scoring": "answer rows under the trained-model oracle scored "
                                 "against the answer rows under a gold-label oracle; "
                                 "precision/recall/F1 over the set of returned rows",
               "system_independence": "every exact system (Farsight, LOTUS, iPDB, "
                                      "Palimpzest, pipeline) reads the same oracle and "
                                      "returns the same answer, so these answer-quality "
                                      "numbers are identical for all of them; only cell "
                                      "counts differ",
               "cache": "one MLEnrichment cache is shared across strategies (the oracle "
                        "is deterministic), so Farsight and Offline read identical cell "
                        "values; the harness clears it per strategy only to time cold calls",
           }}
    amazon(out)
    categorical(load_agnews, agnews_gold, "agnews", out)
    categorical(load_20newsgroups, news20_gold, "20news", out, n_train=NEWS_N_TRAIN)
    out["wall_seconds"] = round(time.perf_counter() - t0, 1)
    out["all_farsight_equals_offline"] = all(
        q["farsight_equals_offline"] for q in out["queries"])
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {OUT}  ({out['wall_seconds']}s)")


if __name__ == "__main__":
    main()
