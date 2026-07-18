"""Robustness of DISTINCT-saturation pruning: seed variance and a skewed domain.

Two questions about Farsight's DISTINCT-witness rule (Section 4.2), which prunes a
NULL cell once every declared domain value is already witnessed among surviving
rows. The witness fires only after all values are seen, so the query-time call
count is a coupon-collector quantity: it depends on (a) the random order in which
Farsight samples cells (the ``seed`` argument to ``run_farsight``) and (b) how the
values are distributed across rows.

1. SEED VARIANCE. Run the Farsight strategy with seeds 0..9 (same batch size B=64)
   on two DISTINCT queries and record calls/iterations per seed:
     - the synthetic ``distinct_on_virtual`` query (workload.distinct_query), and
     - the AG-News distinct-topics query (ml_enrichment_exp.run_categorical's
       first query, no pushdown).

2. SKEWED DOMAIN. For the synthetic query, replace the (near-uniform) DEFECT_LEVEL
   assignment with a Zipf-like skew over the SAME declared 3-value domain
   (Low ~90%, Medium ~9.5%, High ~0.5%), and rerun seeds 0..9. The rare class must
   be witnessed before pruning can start, so the count inflates.

Reuses the existing setup verbatim: workload.make_schema / generate_data /
distinct_query and run._load_db for the synthetic case; ml_dataset.load_agnews,
ml_enrichment.fit_text_classifier / MLEnrichment for AG-News. Only the skewed
DEFECT_LEVEL enrichment is new. Writes results/distinct_variance.json.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from farsight import Engine, EnrichmentCounter, run_farsight, run_offline
from farsight.database import create_schema, load_rows
from farsight.ml_enrichment import MLEnrichment, fit_text_classifier
from farsight.schema import Query, Relation, Schema, VirtualAttribute

from experiments.workload import (
    DEFECT_VALUES,
    NEGATIVITY_MAX,
    _defect_value,
    _negativity_value,
    distinct_query,
    generate_data,
    make_schema,
)
from experiments.run import _load_db
from experiments.ml_dataset import load_agnews

RESULTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

SEEDS = list(range(10))
B = 64
N_PRODUCTS = 2000
DATA_SEED = 7          # same data run.py generates for the distinct_on_virtual row
PRICE_CUT = 6000       # distinct_query's real predicate PRODUCTS.PRICE > 6000

# Skew thresholds over a per-mille hash of PID (independent of PRICE, so the
# distribution among the PRICE>PRICE_CUT survivors matches the overall one).
SKEW_PERMILLE = {"Low": (0, 900), "Medium": (900, 995), "High": (995, 1000)}


def _defect_value_skewed(row: dict) -> str:
    """Zipf-like DEFECT_LEVEL over the SAME 3-value domain as _defect_value, but
    heavily skewed: Low 90%, Medium 9.5%, High 0.5%."""
    h = (row["PID"] * 2654435761) % 1000
    if h < 900:
        return "Low"
    if h < 995:
        return "Medium"
    return "High"


def make_skewed_schema(counter: EnrichmentCounter) -> Schema:
    """workload.make_schema with the skewed DEFECT_LEVEL oracle; everything else
    (NEGATIVITY, relation shapes, declared domain_values) is unchanged."""
    def negativity_fn(row):
        counter.record("NEGATIVITY")
        return _negativity_value(row)

    def defect_fn(row):
        counter.record("DEFECT_LEVEL")
        return _defect_value_skewed(row)

    negativity = VirtualAttribute("NEGATIVITY", "REVIEWS", negativity_fn, cost=1.5,
                                  domain_min=0.0, domain_max=NEGATIVITY_MAX)
    defect = VirtualAttribute("DEFECT_LEVEL", "PRODUCTS", defect_fn, cost=1.0,
                              domain_values=DEFECT_VALUES)
    products = Relation("PRODUCTS", "PID", ("PID", "PRICE", "BRAND"), (defect,))
    reviews = Relation("REVIEWS", "RID", ("RID", "PID", "LENGTH"), (negativity,))
    return Schema((products, reviews))


# --------------------------------------------------------------------------- #

def _summ(per_seed: list[dict]) -> dict:
    calls = [r["calls"] for r in per_seed]
    iters = [r["iters"] for r in per_seed]
    return {
        "min_calls": min(calls), "median_calls": statistics.median(calls),
        "max_calls": max(calls),
        "min_iters": min(iters), "median_iters": statistics.median(iters),
        "max_iters": max(iters),
    }


def _run_seeds(build_engine, schema, query, counter) -> list[dict]:
    """Run Farsight for each seed on a FRESH database (all cells NULL) and record
    calls/iterations. run_farsight resets the counter internally each run."""
    per_seed = []
    for s in SEEDS:
        engine = build_engine()
        res = run_farsight(engine, query, schema, counter, batch_size=B, seed=s)
        engine.close()
        per_seed.append({"seed": s, "calls": res.enrich_count,
                         "iters": res.iterations, "answer_rows": len(res.answer)})
    return per_seed


def _exact(build_engine, schema, query, counter) -> tuple[bool, list]:
    """Offline ground truth (enrich everything) vs a single Farsight run, for a
    correctness gate: the answers must match and must contain the rare class."""
    e = build_engine()
    off = run_offline(e, query, schema, counter).answer
    e.close()
    e = build_engine()
    far = run_farsight(e, query, schema, counter, batch_size=B, seed=0).answer
    e.close()
    return off == far, off


def run_synthetic(schema_factory, defect_fn) -> dict:
    counter = EnrichmentCounter()
    schema = schema_factory(counter)
    products, reviews = generate_data(n_products=N_PRODUCTS, seed=DATA_SEED)
    query = distinct_query()

    def build_engine():
        e = Engine()
        _load_db(e, schema, products, reviews)
        return e

    survivors = [p for p in products if p["PRICE"] > PRICE_CUT]
    dist_all = Counter(defect_fn(p) for p in products)
    dist_surv = Counter(defect_fn(p) for p in survivors)

    per_seed = _run_seeds(build_engine, schema, query, counter)
    exact, answer = _exact(build_engine, schema, query, counter)
    return {
        "per_seed": per_seed,
        "summary": _summ(per_seed),
        "n_products": N_PRODUCTS,
        "n_survivors": len(survivors),
        "class_dist_all": dict(dist_all),
        "class_dist_survivors": dict(dist_surv),
        "answer": [list(r) for r in answer],
        "exact_vs_offline": exact,
    }


def run_agnews() -> dict:
    data = load_agnews()
    classes = data["classes"]
    pk, textcol = data["pk"], data["text_column"]
    evalr = data["eval_rows"]
    clf = fit_text_classifier(data["train_texts"], data["train_labels"])
    assert set(map(str, clf.classes_)) <= set(classes)

    counter = EnrichmentCounter()
    backend = MLEnrichment(counter=counter)
    rel_name = "DOCS"
    topic = VirtualAttribute("topic", rel_name,
                             backend.categorical_attr("topic", clf, textcol, pk),
                             cost=1.0, domain_values=tuple(classes))
    rel = Relation(rel_name, pk, (pk, textcol, "n_words"), (topic,))
    schema = Schema((rel,))
    text_real = {(rel_name, textcol)}
    query = Query("AG-News_distinct_topic", (rel_name,),
                  distinct_key=(rel_name, "topic"), select="DISTINCT DOCS.topic")

    def build_engine():
        e = Engine()
        create_schema(e, schema, text_real=text_real)
        load_rows(e, rel, evalr)
        backend.cache.clear()
        backend.latencies.clear()
        return e

    # Predicted class distribution over the eval rows (context for the count).
    pred_dist = Counter(str(x) for x in clf.predict([r[textcol] for r in evalr]))

    per_seed = _run_seeds(build_engine, schema, query, counter)
    exact, answer = _exact(build_engine, schema, query, counter)
    return {
        "per_seed": per_seed,
        "summary": _summ(per_seed),
        "n_docs": len(evalr),
        "n_classes": len(classes),
        "classes": list(classes),
        "predicted_class_dist": dict(pred_dist),
        "answer": [list(r) for r in answer],
        "exact_vs_offline": exact,
    }


def main():
    print("== synthetic DISTINCT: uniform ==")
    uniform = run_synthetic(make_schema, _defect_value)
    print(f"  survivors={uniform['n_survivors']}  dist={uniform['class_dist_survivors']}")
    print(f"  {uniform['summary']}  exact={uniform['exact_vs_offline']}")

    print("== synthetic DISTINCT: skewed ==")
    skewed = run_synthetic(make_skewed_schema, _defect_value_skewed)
    print(f"  survivors={skewed['n_survivors']}  dist={skewed['class_dist_survivors']}")
    print(f"  {skewed['summary']}  exact={skewed['exact_vs_offline']}")

    print("== AG-News distinct-topics: uniform ==")
    agnews = run_agnews()
    print(f"  docs={agnews['n_docs']}  pred_dist={agnews['predicted_class_dist']}")
    print(f"  {agnews['summary']}  exact={agnews['exact_vs_offline']}")

    out = {
        "config": {
            "batch_size": B,
            "seeds": SEEDS,
            "allocator": "allocate_budget",
            "synthetic": {
                "n_products": N_PRODUCTS,
                "data_seed": DATA_SEED,
                "price_cut": PRICE_CUT,
                "domain_size": len(DEFECT_VALUES),
                "domain_values": list(DEFECT_VALUES),
                "skew_permille": {k: list(v) for k, v in SKEW_PERMILLE.items()},
                "skew_target_pct": {"Low": 90.0, "Medium": 9.5, "High": 0.5},
            },
            "agnews": {"domain_size": agnews["n_classes"],
                       "domain_values": agnews["classes"]},
        },
        "synthetic_distinct": {"uniform": uniform, "skewed": skewed},
        "agnews_distinct_topics": {"uniform": agnews},
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "distinct_variance.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
