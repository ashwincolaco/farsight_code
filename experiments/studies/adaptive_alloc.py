"""Observation-only tie-breaking in the selective-first allocator.

The selective-first allocator of
``experiments/ipdb_alloc_followup.py`` gives each batch to the attribute with the
smallest non-empty probe result and breaks ties by ATTRIBUTE NAME. On SemBench
medical Q5 both conjuncts start with the same probe size (3,337 never-smokers),
so the name tie-break decides the first batch, and on that query the name order
happens to pick the more selective conjunct. That is luck, not a mechanism.

This script defines and measures tie-breaks that use only observed counts:

  proportional         Equation 1 (farsight.allocate.allocate_budget), for
                       reference.
  selective_name       the existing allocate_selective_first (ties by attribute
                       name, ascending) -- imported, not re-implemented.
  selective_revname    identical but ties by attribute name DESCENDING: the
                       adversarial relabelling of the same query.
  even_split           ties ALWAYS split the batch evenly among the tied
                       attributes (the control: no rate, no name).
  rate                 the first tie splits evenly (nothing has been observed
                       yet); from the next iteration on a tie goes to the
                       attribute with the higher OBSERVED RELEASE RATE, defined
                       as (drop in the OTHER attributes' probe sizes between the
                       previous iteration and this one, attributable to that
                       attribute's enrichments) / (cells enriched on it); a tie
                       of rates falls back to attribute name.

Attribution of a drop, when the previous batch was split over k attributes: for
each attribute j, the part of j's own probe drop beyond the cells enriched ON j
is release caused by the OTHER enriched attributes, and is credited evenly among
them. With k = 1 this is exactly "everything the other filters lost".

Allocation is a scheduling policy: it cannot affect exactness, and every run here
asserts its answer equals ``run_offline``'s on a fresh engine of the same data.

Run (cases are independent; results merge into the same JSON):
    .venv/bin/python experiments/studies/adaptive_alloc.py --cases medical,synthetic,abcd,amazon
    .venv/bin/python experiments/studies/adaptive_alloc.py --cases ecomm --ecomm-qids Q1,Q2,Q13
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import duckdb  # noqa: E402

# Keep this experiment's DuckDB load light: other experiments share the machine.
_orig_connect = duckdb.connect


def _connect_4threads(*a, **k):
    con = _orig_connect(*a, **k)
    try:
        con.execute("SET threads TO 4")
    except Exception:
        pass
    return con


duckdb.connect = _connect_4threads

from farsight import Engine, EnrichmentCounter, run_farsight, run_offline  # noqa: E402
from farsight.allocate import allocate_budget  # noqa: E402
from experiments.ipdb_alloc_followup import allocate_selective_first  # noqa: E402

RESULTS = os.path.join(ROOT, "results", "studies", "adaptive_alloc.json")


def set_results(tag: str) -> None:
    """Each case process writes its own file; a merge step builds the final JSON.
    Concurrent cases must not read-modify-write one shared file."""
    global RESULTS
    if tag:
        RESULTS = os.path.join(ROOT, "results", "studies", f"adaptive_alloc_{tag}.json")


# --------------------------------------------------------------------------- #
# Allocators
# --------------------------------------------------------------------------- #

class TracingAllocator:
    """Wraps an allocation rule and records the per-iteration probe sizes and
    the allocation returned. ``run_farsight`` calls ``allocator(sizes, costs, B)``
    once per iteration, so the trace is the run's observation stream."""

    def __init__(self, label: str):
        self.label = label
        self.trace: list[dict] = []
        self.tie_events: list[dict] = []

    def decide(self, sizes, costs, B):  # pragma: no cover - abstract
        raise NotImplementedError

    def observe(self, sizes):
        pass

    def __call__(self, sizes, costs, B):
        self.observe(sizes)
        out = self.decide(sizes, costs, B)
        self.trace.append({"iter": len(self.trace) + 1,
                           "sizes": dict(sizes), "alloc": dict(out)})
        self._prev_sizes = dict(sizes)
        self._prev_alloc = dict(out)
        return out


class ProportionalAllocator(TracingAllocator):
    def decide(self, sizes, costs, B):
        return allocate_budget(sizes, costs, B)


class SelectiveFirstName(TracingAllocator):
    """The existing allocator, imported verbatim (ties by attribute name)."""

    def decide(self, sizes, costs, B):
        return allocate_selective_first(sizes, costs, B)


class SelectiveFirstRevName(TracingAllocator):
    """Same rule, ties by attribute name DESCENDING."""

    def decide(self, sizes, costs, B):
        out = {a: 0 for a in sizes}
        pending = {a: n for a, n in sizes.items() if n > 0}
        if not pending or B <= 0:
            return out
        m = min(pending.values())
        tied = sorted(a for a, n in pending.items() if n == m)
        if len(tied) > 1:
            self.tie_events.append({"iter": len(self.trace) + 1, "tied": tied,
                                    "size": m, "method": "name-descending",
                                    "winner": tied[-1]})
        a = tied[-1]
        out[a] = min(B, pending[a])
        return out


class SelectiveFirstTieAware(TracingAllocator):
    """Smallest non-empty probe wins the batch; ties are resolved by observed
    counts only. ``mode='even'`` always splits a tie evenly (control);
    ``mode='rate'`` splits the FIRST tie evenly and thereafter prefers the
    attribute whose observed release rate is higher, falling back to the
    attribute name when the rates are equal."""

    def __init__(self, label: str, mode: str):
        super().__init__(label)
        assert mode in ("even", "rate")
        self.mode = mode
        self._prev_sizes = None
        self._prev_alloc = None
        self.rates: dict[str, float] = {}
        self.rate_history: list[dict] = []

    # ---- observation: update release rates from the last iteration ---- #

    def observe(self, sizes):
        if self.mode != "rate" or self._prev_sizes is None:
            return
        # cells actually enriched on each attribute last iteration (run_farsight
        # enriches min(b_i, |nf_i|) cells)
        eff = {a: min(self._prev_alloc.get(a, 0), self._prev_sizes.get(a, 0))
               for a in sizes}
        enriched = [a for a, n in eff.items() if n > 0]
        if not enriched:
            return
        drops = {a: self._prev_sizes.get(a, 0) - sizes.get(a, 0) for a in sizes}
        credit = {a: 0.0 for a in enriched}
        for j in sizes:
            extra = max(0.0, drops[j] - eff.get(j, 0))
            others = [a for a in enriched if a != j]
            if extra > 0 and others:
                for a in others:
                    credit[a] += extra / len(others)
        rec = {"iter": len(self.trace) + 1, "drops": drops, "enriched": dict(eff)}
        for a in enriched:
            self.rates[a] = credit[a] / eff[a]
            rec.setdefault("rates", {})[a] = round(self.rates[a], 6)
        self.rate_history.append(rec)

    # ---- decision ---- #

    def decide(self, sizes, costs, B):
        out = {a: 0 for a in sizes}
        pending = {a: n for a, n in sizes.items() if n > 0}
        if not pending or B <= 0:
            return out
        m = min(pending.values())
        tied = sorted(a for a, n in pending.items() if n == m)
        if len(tied) == 1:
            out[tied[0]] = min(B, pending[tied[0]])
            return out

        it = len(self.trace) + 1
        if self.mode == "rate" and all(a in self.rates for a in tied):
            best = max(self.rates[a] for a in tied)
            finalists = [a for a in tied if self.rates[a] == best]
            winner = finalists[0]  # tied is sorted by name: name fallback
            method = "rate" if len(finalists) == 1 else "rate-tie -> name"
            self.tie_events.append({
                "iter": it, "tied": tied, "size": m, "method": method,
                "rates": {a: round(self.rates[a], 6) for a in tied},
                "winner": winner})
            out[winner] = min(B, pending[winner])
            return out

        # even split among the tied attributes (control, and the rate rule's
        # bootstrap on the first tie)
        k = len(tied)
        base, rem = B // k, B % k
        for i, a in enumerate(tied):
            b = base + (1 if i < rem else 0)
            out[a] = min(b, pending[a])
        self.tie_events.append({"iter": it, "tied": tied, "size": m,
                                "method": "even-split", "alloc":
                                {a: out[a] for a in tied}})
        return out


class RateRank(SelectiveFirstTieAware):
    """EXPLORATORY, beyond the spec: rank by observed release rate at EVERY
    iteration, not only on a tie. Iteration 1 splits the batch evenly over all
    pending attributes (nothing has been observed yet); from then on the whole
    batch goes to the attribute with the highest observed release rate, ties of
    rate broken by the smaller probe and then by attribute name. Included because
    the specified rule showed that ties are rare after the first iteration, so a
    tie-break alone cannot be the lever."""

    def __init__(self, label: str):
        super().__init__(label, "rate")

    def decide(self, sizes, costs, B):
        out = {a: 0 for a in sizes}
        pending = {a: n for a, n in sizes.items() if n > 0}
        if not pending or B <= 0:
            return out
        known = [a for a in sorted(pending) if a in self.rates]
        if not known:
            k = len(pending)
            base, rem = B // k, B % k
            for i, a in enumerate(sorted(pending)):
                out[a] = min(base + (1 if i < rem else 0), pending[a])
            return out
        winner = min(known, key=lambda a: (-self.rates[a], pending[a], a))
        out[winner] = min(B, pending[winner])
        return out


EXTRA_RATE_RANK = False
ONLY_RATE_RANK = False


def make_allocators():
    extra = [("rate_rank", lambda: RateRank("rate_rank"))] if EXTRA_RATE_RANK else []
    if ONLY_RATE_RANK:
        return [("rate_rank", lambda: RateRank("rate_rank"))]
    return [
        ("proportional", lambda: ProportionalAllocator("proportional")),
        ("selective_name", lambda: SelectiveFirstName("selective_name")),
        ("selective_revname", lambda: SelectiveFirstRevName("selective_revname")),
        ("even_split", lambda: SelectiveFirstTieAware("even_split", "even")),
        ("rate", lambda: SelectiveFirstTieAware("rate", "rate")),
    ] + extra


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #

def _trim(trace, keep=6):
    if len(trace) <= 2 * keep:
        return trace
    return trace[:keep] + [{"...": f"{len(trace) - 2 * keep} iterations elided"}] + trace[-keep:]


def run_case(row_id, label, make_engine, query, schema, counter, batch_size, seed,
             rival=None, full_trace=False):
    print(f"\n=== {row_id}: {label}  (B={batch_size}, seed={seed}) ===", flush=True)
    t0 = time.perf_counter()
    e = make_engine()
    counter.reset()
    off = run_offline(e, query, schema, counter)
    e.close()
    off_wall = time.perf_counter() - t0
    print(f"  offline: {off.enrich_count} cells, {len(off.answer)} answer rows "
          f"({off_wall:.1f}s)", flush=True)

    runs = {}
    initial_sizes = None
    for name, factory in make_allocators():
        alloc = factory()
        e = make_engine()
        counter.reset()
        t0 = time.perf_counter()
        far = run_farsight(e, query, schema, counter, batch_size=batch_size,
                           seed=seed, allocator=alloc)
        wall = time.perf_counter() - t0
        e.close()
        exact = far.answer == off.answer
        assert exact, f"{row_id}/{name}: answer != offline"
        sizes0 = alloc.trace[0]["sizes"] if alloc.trace else {}
        if initial_sizes is None:
            initial_sizes = sizes0
        else:
            assert sizes0 == initial_sizes, "initial probe sizes must not depend on the allocator"
        runs[name] = {
            "cells": far.enrich_count,
            "per_attr": dict(far.counts),
            "iterations": far.iterations,
            "exact_vs_offline": exact,
            "answer_rows": len(far.answer),
            "wall_s": round(wall, 2),
            "n_tie_iterations": len(alloc.tie_events),
            "tie_events": alloc.tie_events[:20],
            "trace": _trim(alloc.trace) if not full_trace else alloc.trace,
        }
        if isinstance(alloc, SelectiveFirstTieAware) and alloc.mode == "rate":
            runs[name]["observed_rates_final"] = {
                a: round(v, 6) for a, v in alloc.rates.items()}
            runs[name]["rate_history"] = alloc.rate_history[:5]
        print(f"  {name:18s} cells={far.enrich_count:7d} iters={far.iterations:5d} "
              f"per_attr={dict(far.counts)} ties={len(alloc.tie_events)} "
              f"exact={exact} ({wall:.1f}s)", flush=True)

    out = {
        "row_id": row_id,
        "label": label,
        "batch_size": batch_size,
        "seed": seed,
        "offline_cells": off.enrich_count,
        "answer_rows": len(off.answer),
        "initial_probe_sizes": initial_sizes,
        "runs": runs,
    }
    if rival:
        out["rival"] = rival
    return out


def save(record):
    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    doc = {"rows": {}}
    if os.path.exists(RESULTS):
        with open(RESULTS) as f:
            doc = json.load(f)
    doc.setdefault("rows", {})[record["row_id"]] = record
    with open(RESULTS, "w") as f:
        json.dump(doc, f, indent=1)
    print(f"  -> saved {record['row_id']} to {RESULTS}", flush=True)


# --------------------------------------------------------------------------- #
# Cases
# --------------------------------------------------------------------------- #

def case_medical():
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

    rival = {
        "palimpzest_measured_audio_first": 3369,
        "palimpzest_source": "results/palimpzest_baseline.json"
                             " queries.sembench_medical_q5.measured.stub_requests",
        "reversed_order_chain_xray_first": 4974,
        "reversed_order_source": "results/sembench_lotus_computed.json"
                                 " medical_q5_per_conjunct.xray_first_calls (computed"
                                 " per-conjunct chain, x-ray first)",
    }
    return [run_case("medical_q5", "SemBench medical Q5: never-smoker AND abnormal "
                     "audio AND abnormal x-ray", make_engine, q5(), schema, counter,
                     batch_size=256, seed=0, rival=rival, full_trace=True)]


def case_ecomm(qids):
    from farsight.database import create_schema, load_rows
    from experiments import sembench_ecomm as ec

    rows, gold, domains = ec.load_gold()
    print(f"ecomm: {len(rows)} products", flush=True)
    out = []
    for spec in ec.specs(domains):
        if spec["qid"] not in qids:
            continue
        counter = EnrichmentCounter()
        schema = ec.build_schema(counter, gold, domains, spec["rel_fields"])

        def make_engine(schema=schema):
            e = Engine()
            create_schema(e, schema)
            for rel in schema.relations:
                load_rows(e, rel, rows)
            return e

        rival = None
        if spec["qid"] == "Q13":
            rival = {"palimpzest_measured": 6509,
                     "palimpzest_source": "results/palimpzest_baseline.json"
                                          " queries.sembench_ecomm_q13.measured.stub_requests"}
        rec = run_case(f"ecomm_{spec['qid']}",
                       f"SemBench e-commerce {spec['qid']}: {spec['lever']}",
                       make_engine, spec["query"], schema, counter,
                       batch_size=ec.BATCH_SIZE, seed=ec.SEED, rival=rival)
        rec["n_virtual_attrs"] = len(spec["query"].referenced_virtual(schema))
        out.append(rec)
        save(rec)
    return out


def case_amazon():
    import numpy as np
    from farsight.database import create_schema, load_rows
    from farsight.ml_enrichment import MLEnrichment, fit_text_classifier, fit_text_regressor
    from farsight.schema import Predicate, Query, Relation, Schema, VirtualAttribute
    from experiments.real_dataset import load_real_data

    n_reviews, n_train = 4000, 1000  # ml_enrichment_exp.py defaults
    reviews, products = load_real_data(n_reviews=n_reviews)
    train, evalr = reviews[:n_train], reviews[n_train:]
    clf = fit_text_classifier([r["body_text"] for r in train],
                              [1 if r["rating_real"] <= 2.0 else 0 for r in train])
    reg = fit_text_regressor([r["body_text"] for r in train],
                             [r["rating_real"] for r in train])
    print(f"amazon: train={len(train)} eval={len(evalr)} products={len(products)}",
          flush=True)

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
    rival = {"pipeline_model": 6000,
             "pipeline_source": "results/ml_results.json groups[Conjunction: complaint "
                                "AND low rating].calls.OperatorPipeline"}
    return [run_case("amazon_conj", "Amazon ML: is_complaint AND pred_rating <= 2",
                     make_engine, q, schema, counter, batch_size=64, seed=0,
                     rival=rival)]


def case_abcd():
    from farsight.schema import Predicate, Query, VirtualAttribute
    from experiments import uqe_labelhiding as uqe

    rows, gold_flow, gold_subflow = uqe.load_abcd()
    flow_dom, subflow_dom = uqe.domain_of(gold_flow), uqe.domain_of(gold_subflow)
    counter = EnrichmentCounter()
    flow = VirtualAttribute("flow", "CONVOS",
                            uqe.cat_oracle(counter, "flow", gold_flow, "convo_id"),
                            cost=1.0, domain_values=flow_dom)
    subflow = VirtualAttribute("subflow", "CONVOS",
                               uqe.cat_oracle(counter, "subflow", gold_subflow, "convo_id"),
                               cost=1.0, domain_values=subflow_dom)
    schema = uqe.abcd_schema([flow, subflow])
    q = Query("abcd_a2_copred", ("CONVOS",), predicates=(
        Predicate("CONVOS", "member_level", "=", "guest", is_virtual=False),
        Predicate("CONVOS", "flow", "=", "product_defect", is_virtual=True),
        Predicate("CONVOS", "subflow", "=", "return_size", is_virtual=True)),
        select="CONVOS.convo_id")
    print(f"abcd: {len(rows)} conversations", flush=True)
    rival = {"pipeline_model": 5184,
             "pipeline_source": "results/uqe_labelhiding.json abcd_a2_copred "
                                "operator/pipeline count (Table 3 rival column)"}
    return [run_case("abcd_a2_copred", "ABCD two-conjunct filter: guest AND "
                     "flow=product_defect AND subflow=return_size",
                     lambda: uqe.make_abcd_engine(schema, rows), q, schema, counter,
                     batch_size=uqe.BATCH_SIZE, seed=uqe.SEED, rival=rival)]


def case_synthetic():
    from experiments.run import _load_db
    from experiments.workload import generate_data, join_query, make_schema

    counter = EnrichmentCounter()
    schema = make_schema(counter)
    products, reviews = generate_data(n_products=2000, seed=7)

    def make_engine():
        e = Engine()
        _load_db(e, schema, products, reviews)
        return e

    rival = {"pipeline_model": 5426,
             "pipeline_source": "results/results.json rows[defect_complaint_join,"
                                "OperatorPipeline].enrich_calls"}
    return [run_case("synthetic_join", "Synthetic defect+complaint join "
                     "(n_orders=2000)", make_engine, join_query(), schema, counter,
                     batch_size=64, seed=7, rival=rival)]


CASES = {"medical": case_medical, "amazon": case_amazon, "abcd": case_abcd,
         "synthetic": case_synthetic}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="medical")
    ap.add_argument("--ecomm-qids", default="Q1,Q2,Q11,Q13")
    ap.add_argument("--tag", default="")
    ap.add_argument("--extra-rate-rank", action="store_true")
    ap.add_argument("--only-rate-rank", action="store_true",
                    help="run ONLY the exploratory rate-rank allocator (the report "
                         "merges it into the row already measured for the five "
                         "specified allocators)")
    args = ap.parse_args()
    global EXTRA_RATE_RANK, ONLY_RATE_RANK
    EXTRA_RATE_RANK = args.extra_rate_rank
    ONLY_RATE_RANK = args.only_rate_rank
    set_results(args.tag)
    for name in args.cases.split(","):
        name = name.strip()
        t0 = time.perf_counter()
        if name == "ecomm":
            case_ecomm(set(args.ecomm_qids.split(",")))
        else:
            for rec in CASES[name]():
                save(rec)
        print(f"[case {name}] {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
