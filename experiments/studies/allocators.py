"""Allocator comparison on every Table 3 row whose virtual attributes are coupled.

What does the budget-allocation policy cost when several virtual attributes are
coupled (co-predicate guards, shared join keys, shared groups)? This driver runs the SAME probe-and-prune loop
(``farsight.strategies.run_farsight``) on those rows under four allocators:

  proportional            farsight.allocate.allocate_budget          (paper Eq. 1)
  round_robin             farsight.allocate.allocate_round_robin
  selective_first         experiments.ipdb_alloc_followup.allocate_selective_first
  selective_first_reverse same rule, ties broken by REVERSE attribute name

Nothing else changes: same schema, same probes, same seed, same batch size. Every
Farsight answer is asserted equal to ``run_offline``'s on a fresh engine of the
same data, and the assertion is recorded in the output.

Each row also records the iteration-1 probe sizes |nf[A_i]| (computed by running
each attribute's synthesized probe on a fresh engine, which is exactly the state
the loop's first probe sees) and what each allocator does with that first batch,
so a reader can see whether selective-first's first pick was forced or a tie.

Run one row group at a time:
    .venv/bin/python experiments/studies/allocators.py --row synthetic
    ... --row ml | medical | ecomm | abcd | ipdb
Writes results/studies/allocators_<row>.json; merge_allocators.py merges them.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from farsight import EnrichmentCounter, run_farsight, run_offline
from farsight.allocate import allocate_budget, allocate_round_robin
from farsight.sqlsynth import synthesize_probe
from experiments.ipdb_alloc_followup import allocate_selective_first

OUT_DIR = os.path.join(ROOT, "results", "studies")


def allocate_selective_first_reverse(sizes, costs, B):
    """selective-first with the tie broken by REVERSE attribute name.

    Identical to ``allocate_selective_first`` except that when several
    attributes share the smallest nonzero probe size, the LAST one in name
    order is drained first instead of the first. On rows whose iteration-1
    probe sizes are equal this exposes the other outcome of the tie."""
    out = {a: 0 for a in sizes}
    pending = {a: n for a, n in sizes.items() if n > 0}
    if not pending or B <= 0:
        return out
    m = min(pending.values())
    a = max(k for k, v in pending.items() if v == m)
    out[a] = min(B, pending[a])
    return out


ALLOCATORS = [
    ("proportional", allocate_budget),
    ("round_robin", allocate_round_robin),
    ("selective_first", allocate_selective_first),
    ("selective_first_reverse", allocate_selective_first_reverse),
]


# --------------------------------------------------------------------------- #
# Generic runner
# --------------------------------------------------------------------------- #

def run_case(case):
    """Run Offline once and Farsight under each allocator on fresh engines."""
    q, schema, counter = case["query"], case["schema"], case["counter"]
    make_engine, B, seed = case["make_engine"], case["batch_size"], case["seed"]
    print(f"\n=== {case['row']} (B={B}, seed={seed}) ===", flush=True)

    t0 = time.perf_counter()
    e = make_engine()
    counter.reset()
    off = run_offline(e, q, schema, counter)
    e.close()
    t_off = time.perf_counter() - t0
    print(f"  offline calls={off.enrich_count} rows={len(off.answer)} "
          f"({t_off:.1f}s)", flush=True)

    # iteration-1 probe sizes: the loop's first probe runs on this exact state
    attrs = q.referenced_virtual(schema)
    e = make_engine()
    sizes = {a.name: len(e.query_one_column(synthesize_probe(q, schema, a)))
             for a in attrs}
    e.close()
    costs = {a.name: a.cost for a in attrs}
    first_alloc = {name: alloc(dict(sizes), dict(costs), B)
                   for name, alloc in ALLOCATORS}
    print(f"  initial probe sizes: {sizes}", flush=True)
    print(f"  iteration-1 allocation: {first_alloc}", flush=True)

    runs = {}
    for name, alloc in ALLOCATORS:
        t0 = time.perf_counter()
        e = make_engine()
        counter.reset()
        r = run_farsight(e, q, schema, counter, batch_size=B, seed=seed,
                         allocator=alloc)
        e.close()
        wall = time.perf_counter() - t0
        exact = r.answer == off.answer
        runs[name] = {
            "allocator": name,
            "total_cells": r.enrich_count,
            "per_attribute_cells": dict(r.counts),
            "iterations": r.iterations,
            "answer_rows": len(r.answer),
            "exact_equals_offline": exact,
            "wall_seconds": round(wall, 2),
            "probe_seconds": round(r.probe_time, 2),
            "enrich_seconds": round(r.enrich_time, 2),
        }
        print(f"  {name:24s} cells={r.enrich_count:7d} iters={r.iterations:5d} "
              f"exact={exact} per_attr={dict(r.counts)} ({wall:.1f}s)", flush=True)
        assert exact, f"{case['row']}/{name}: Farsight answer != Offline"

    return {
        "row": case["row"],
        "table3_row": case["table3_row"],
        "query": q.name,
        "description": case.get("description", ""),
        "batch_size": B,
        "seed": seed,
        "virtual_attributes": [f"{a.relation}.{a.name}" for a in attrs],
        "attribute_costs": costs,
        "initial_probe_sizes": sizes,
        "iteration1_allocation": first_alloc,
        "offline": {"total_cells": off.enrich_count,
                    "per_attribute_cells": dict(off.counts),
                    "answer_rows": len(off.answer),
                    "wall_seconds": round(t_off, 2)},
        "runs": runs,
        "rival": case.get("rival"),
    }


# --------------------------------------------------------------------------- #
# Row builders (each reuses the existing harness)
# --------------------------------------------------------------------------- #

def build_synthetic():
    from experiments.workload import generate_data, join_query, make_schema
    from experiments.multiquery_reuse import _fresh
    counter = EnrichmentCounter()
    schema = make_schema(counter)
    prods, revs = generate_data(n_products=2000, seed=7)
    yield dict(
        row="synthetic_defect_complaint_join",
        table3_row="Synthetic defect+complaint join",
        description=("workload.join_query(): NEGATIVITY>0.8 AND DEFECT_LEVEL='High' "
                     "AND PRICE>9000 over the join; n_products=2000, 6,895 cells "
                     "(the results/multiquery_reuse.json configuration)"),
        batch_size=64, seed=7,
        make_engine=lambda: _fresh(None, schema, prods, revs),
        query=join_query(), schema=schema, counter=counter,
        rival={"system": "pipeline model (P)", "cells": None,
               "source": "results/results.json"})


def build_ml():
    import numpy as np
    from farsight import Engine
    from farsight.database import create_schema, load_rows
    from farsight.ml_enrichment import MLEnrichment, fit_text_classifier, fit_text_regressor
    from farsight.schema import Predicate, Query, Relation, Schema, VirtualAttribute
    from experiments.real_dataset import load_real_data

    # Same construction as ml_enrichment_exp.run_amazon (which exposes no builder
    # function): n_reviews=4000, n_train=1000 -> 3,000 evaluation reviews.
    reviews, products = load_real_data(n_reviews=4000)
    train, evalr = reviews[:1000], reviews[1000:]
    clf = fit_text_classifier([r["body_text"] for r in train],
                              [1 if r["rating_real"] <= 2.0 else 0 for r in train])
    reg = fit_text_regressor([r["body_text"] for r in train],
                             [r["rating_real"] for r in train])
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

    q = Query("amazon_conjunctive_copredicate", ("REVIEWS",),
              predicates=(Predicate("REVIEWS", "is_complaint", "=", 1, is_virtual=True),
                          Predicate("REVIEWS", "pred_rating", "<=", 2.0, is_virtual=True)),
              select="REVIEWS.review_id")
    yield dict(
        row="amazon_ml_conjunction",
        table3_row="Amazon, complaint AND low predicted rating",
        description=("ml_enrichment_exp Amazon conjunction: is_complaint = 1 AND "
                     f"pred_rating <= 2 over {len(evalr)} held-out reviews; sklearn "
                     "LogisticRegression / Ridge oracles trained on 1,000 disjoint reviews"),
        batch_size=64, seed=0,
        make_engine=make_engine, query=q, schema=schema, counter=counter,
        rival={"system": "pipeline model (P)", "cells": None,
               "source": "results/ml_results.json"})


def build_medical():
    from farsight import Engine
    from farsight.database import create_schema, load_rows
    from experiments.sembench_medical import build, load_patients, q5
    rows, gold_audio, gold_xray = load_patients()
    counter = EnrichmentCounter()
    schema, text_real = build(counter, gold_audio, gold_xray)

    def make_engine():
        e = Engine()
        create_schema(e, schema, text_real=text_real)
        load_rows(e, schema.relation("PATIENTS"), rows)
        return e

    yield dict(
        row="sembench_medical_q5",
        table3_row="SemBench medical, never-smoker AND two modalities",
        description=("sembench_medical gold Q5: smoking_history='Never' AND "
                     f"audio_abnormal=1 AND xray_abnormal=1 over {len(rows)} patients"),
        batch_size=256, seed=0,
        make_engine=make_engine, query=q5(), schema=schema, counter=counter,
        rival={"system": "Palimpzest (Z)", "cells": None,
               "source": "results/palimpzest_baseline.json"})


ECOMM_QIDS = ("Q1", "Q2", "Q5", "Q6", "Q7", "Q12", "Q13", "Q14", "Q10", "Q11")


def build_ecomm(qids=ECOMM_QIDS):
    from farsight import Engine
    from farsight.database import create_schema, load_rows
    from experiments.sembench_ecomm import build_schema, load_gold, specs
    rows, gold, domains = load_gold()
    by_id = {s["qid"]: s for s in specs(domains)}
    for qid in qids:
        spec = by_id[qid]
        counter = EnrichmentCounter()
        schema = build_schema(counter, gold, domains, spec["rel_fields"])

        def make_engine(schema=schema):
            e = Engine()
            create_schema(e, schema)
            for rel in schema.relations:
                load_rows(e, rel, rows)
            return e

        yield dict(
            row=f"sembench_ecomm_{qid}",
            table3_row=("SemBench e-commerce, eight-conjunct filter" if qid == "Q13"
                        else f"SemBench e-commerce {qid} (not a Table 3 row of its own)"),
            description=f"{qid}: {spec['lever']}; {len(rows)} products",
            batch_size=64, seed=7,
            make_engine=make_engine, query=spec["query"], schema=schema,
            counter=counter,
            rival={"system": "Palimpzest (Z)" if qid == "Q13" else "pipeline model (P)",
                   "cells": None,
                   "source": ("results/palimpzest_baseline.json" if qid == "Q13"
                              else "results/sembench_ecomm_results.json")})


def build_abcd():
    from farsight.schema import Predicate, Query
    from experiments.uqe_labelhiding import (
        abcd_schema, cat_oracle, domain_of, load_abcd, make_abcd_engine,
    )
    from farsight.schema import VirtualAttribute
    rows, gold_flow, gold_subflow = load_abcd()
    flow_dom, subflow_dom = domain_of(gold_flow), domain_of(gold_subflow)
    counter = EnrichmentCounter()
    flow = VirtualAttribute("flow", "CONVOS",
                            cat_oracle(counter, "flow", gold_flow, "convo_id"),
                            cost=1.0, domain_values=flow_dom)
    subflow = VirtualAttribute("subflow", "CONVOS",
                               cat_oracle(counter, "subflow", gold_subflow, "convo_id"),
                               cost=1.0, domain_values=subflow_dom)
    schema = abcd_schema([flow, subflow])
    # the uqe_labelhiding abcd_a2_copred query, verbatim
    q = Query("abcd_a2_copred", ("CONVOS",), predicates=(
        Predicate("CONVOS", "member_level", "=", "guest", is_virtual=False),
        Predicate("CONVOS", "flow", "=", "product_defect", is_virtual=True),
        Predicate("CONVOS", "subflow", "=", "return_size", is_virtual=True)),
        select="CONVOS.convo_id")
    yield dict(
        row="abcd_two_conjunct",
        table3_row="ABCD, two-conjunct filter",
        description=("uqe_labelhiding abcd_a2_copred: member_level='guest' AND "
                     f"flow='product_defect' AND subflow='return_size' over {len(rows)} "
                     "conversations"),
        batch_size=64, seed=7,
        make_engine=lambda: make_abcd_engine(schema, rows),
        query=q, schema=schema, counter=counter,
        rival={"system": "pipeline model (P)", "cells": None,
               "source": "results/uqe_labelhiding.json"})


def build_ipdb():
    from experiments.ipdb_semanticmovies import (
        QUERIES, build_schema, build_staging, load_gold, make_engine,
    )
    build_staging()
    gold_genre, gold_lang, gold_neg = load_gold()
    counter = EnrichmentCounter()
    schema, text_real = build_schema(counter, gold_genre, gold_lang, gold_neg)
    yield dict(
        row="ipdb_fv1",
        table3_row="iPDB FV1 (lang='Hindi' AND is_negative), cross-relation co-predicate",
        description=("ipdb_semanticmovies FV1: virtual lang='Hindi' on MOVIE joined "
                     "with virtual is_negative on REVIEW (5,000 movies, 91,763 reviews)"),
        batch_size=64, seed=7,
        make_engine=lambda: make_engine(schema, text_real),
        query=QUERIES["FV1"], schema=schema, counter=counter,
        rival={"system": "iPDB (i)", "cells": None,
               "source": "results/ipdb_semanticmovies_results.json"})


BUILDERS = {"synthetic": build_synthetic, "ml": build_ml, "medical": build_medical,
            "ecomm": build_ecomm, "abcd": build_abcd, "ipdb": build_ipdb}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--row", required=True, choices=sorted(BUILDERS))
    ap.add_argument("--ecomm-qids", default=None,
                    help="comma-separated ecomm query ids (default: all coupled ones)")
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()

    t_start = time.perf_counter()
    if args.row == "ecomm" and args.ecomm_qids:
        cases = build_ecomm(tuple(args.ecomm_qids.split(",")))
    else:
        cases = BUILDERS[args.row]()

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"allocators_{args.row}{args.suffix}.json")
    out = {"row_group": args.row, "rows": [],
           "python": sys.version.split()[0]}
    for case in cases:
        out["rows"].append(run_case(case))
        out["wall_seconds"] = round(time.perf_counter() - t_start, 1)
        with open(path, "w") as f:
            json.dump(out, f, indent=1)
    print(f"\nwrote {path} in {out['wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
