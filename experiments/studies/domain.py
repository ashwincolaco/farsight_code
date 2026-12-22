"""What happens when the declared domain is WRONG.

DISTINCT saturation is the rule that trusts the
declared domain most: a NULL cell is pruned once every value in dom(A) is already
witnessed among definitely-surviving rows. So we break the declaration itself and
measure the consequence on the two DISTINCT rows of Table 3:

  (1) the synthetic DISTINCT query (experiments/workload.py distinct_query,
      DEFECT_LEVEL over PRODUCTS with PRICE > 6000), and
  (2) AG News distinct topics (the categorical setting of
      experiments/ml_enrichment_exp.py run_categorical: one trained
      TF-IDF + logistic-regression classifier as the oracle, data from
      results/ml_data_agnews.json via experiments/ml_dataset.load_agnews).

Three protocols, each over seeds 0..9 with B = 64 and run_farsight's default
allocator (rate rank):

  A  UNIFORM OMISSION. Declare dom(A) with one TRUE value removed, on the
     unmodified (near-uniform) data. The write-back domain check in
     farsight/strategies.py::_check_domain raises ValueError on the first
     out-of-domain value. We record whether it raised, how many cells were
     enriched first, then WIDEN the declaration (re-commit the attribute with the
     full domain via dataclasses.replace, keeping the SAME engine and every
     materialized cell) and rerun, recording the extra cells. The total is
     compared against a cold run under the correct domain.

  B  RARE OMISSION. Make the omitted value rare (0.5% of rows) so saturation can
     fire before any out-of-domain cell is drawn. Synthetic: the skewed
     DEFECT_LEVEL oracle of experiments/distinct_variance.py (Low 90 / Medium 9.5
     / High 0.5), declaring dom = (Low, Medium). AG News: subsample the omitted
     topic's rows to 0.5% of the relation, declaring the other three topics. We
     record per seed whether the run raised or returned an answer missing the
     omitted value with NO error (a silent wrong answer).

  C  MITIGATION. After saturation, audit k in {16, 64, 256} uniformly sampled
     still-missing SURVIVING cells by enriching them and checking the domain.
     The draw is farsight.strategies.audit_sample, the routine behind
     run_farsight(audit_k=k); the wrapper below (run_farsight_audited) repeats
     it on the saturated state to estimate the detection rate. Each silent seed
     is also rerun once with run_farsight(audit_k=k) itself, which raises the
     write-back domain error when its audit draws an out-of-domain value.
     Detection rate over the seeds of (B), and the extra cells paid.

Ground truth: run_offline on a FRESH engine of the same data under the CORRECT
domain (Offline under a wrong domain would itself raise). Every Farsight answer
is compared against it and the comparison is recorded; the comparison is ASSERTED
for every run that is supposed to be exact (protocol A's widened rerun and cold
correct-domain run, and protocol B's full-domain control on the same rare-value
data). Protocol B's wrong-domain runs are exactly the runs whose answers are
expected to differ, and their mismatch is the measurement.

Writes results/studies/domain.json.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
from collections import Counter
from dataclasses import replace

CODE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, CODE_DIR)

from farsight import Engine, EnrichmentCounter, run_farsight, run_offline
from farsight.database import create_schema, load_rows
from farsight.ml_enrichment import MLEnrichment, fit_text_classifier
from farsight.schema import Query, Relation, Schema, VirtualAttribute
from farsight.sqlsynth import _real_pred_sql
from farsight.strategies import audit_sample

from experiments.workload import DEFECT_VALUES, _defect_value, distinct_query, generate_data, make_schema
from experiments.distinct_variance import _defect_value_skewed, make_skewed_schema
from experiments.run import _load_db
from experiments.ml_dataset import load_agnews

RESULTS_DIR = os.path.join(CODE_DIR, "results", "studies")

SEEDS = list(range(10))
B = 64
AUDIT_KS = [16, 64, 256]
AUDIT_REPS = 20          # extra independent audit draws per seed (tighter estimate)
RARE_FRAC = 0.005        # target share of rows holding the omitted value in (B)

# synthetic constants, identical to experiments/distinct_variance.py
N_PRODUCTS = 2000
DATA_SEED = 7
PRICE_CUT = 6000

AGNEWS_SUBSAMPLE_SEED = 7   # which rare-topic rows survive the (B) subsample


# --------------------------------------------------------------------------- #
# Schema surgery: re-commit one virtual attribute with a different declared
# domain, leaving the oracle (and therefore every cell's true value) untouched.
# --------------------------------------------------------------------------- #

def redeclare(schema: Schema, rel_name: str, attr_name: str, domain) -> Schema:
    rel = schema.relation(rel_name)
    new_attr = replace(schema.virtual_attribute(rel_name, attr_name),
                       domain_values=tuple(domain))
    new_rel = replace(rel, virtual=tuple(new_attr if v.name == attr_name else v
                                         for v in rel.virtual))
    return Schema(tuple(new_rel if r.name == rel_name else r for r in schema.relations))


def n_materialized(engine: Engine, schema: Schema, rel_name: str, attr_name: str) -> int:
    return engine.query(
        f"SELECT COUNT(*) FROM {rel_name} WHERE {attr_name}__m = 1")[0][0]


def surviving_missing_pks(engine: Engine, query: Query, schema: Schema,
                          rel_name: str, attr_name: str) -> list:
    """Still-missing cells of attr on rows that survive the query's real
    predicates (for these single-relation DISTINCT queries that IS the surviving
    population the answer ranges over)."""
    rel = schema.relation(rel_name)
    conds = [f"COALESCE({rel_name}.{attr_name}__m, 0) = 0"]
    conds += [_real_pred_sql(p, rel_name) for p in query.real_predicates()
              if p.relation == rel_name]
    return engine.query_one_column(
        f"SELECT {rel_name}.{rel.primary_key} FROM {rel_name} {rel_name} "
        f"WHERE " + " AND ".join(conds))


# --------------------------------------------------------------------------- #
# Settings: the two DISTINCT workloads, each as (data, oracle, query, schema).
# --------------------------------------------------------------------------- #

class Setting:
    def __init__(self, name, rel_name, attr_name, query, schema, counter,
                 make_engine, full_domain, facts):
        self.name = name
        self.rel_name = rel_name
        self.attr_name = attr_name
        self.query = query
        self.schema = schema              # declared with the CORRECT full domain
        self.counter = counter
        self.make_engine = make_engine
        self.full_domain = tuple(full_domain)
        self.facts = facts
        self._offline = None

    def offline_answer(self):
        """Ground truth: enrich every cell on a fresh engine, correct domain."""
        if self._offline is None:
            e = self.make_engine()
            res = run_offline(e, self.query, self.schema, self.counter)
            e.close()
            self._offline = (res.answer, res.enrich_count)
        return self._offline


def synthetic_setting(skewed: bool) -> Setting:
    counter = EnrichmentCounter()
    schema = make_skewed_schema(counter) if skewed else make_schema(counter)
    oracle = _defect_value_skewed if skewed else _defect_value
    products, reviews = generate_data(n_products=N_PRODUCTS, seed=DATA_SEED)
    query = distinct_query()

    def make_engine():
        e = Engine()
        _load_db(e, schema, products, reviews)
        return e

    survivors = [p for p in products if p["PRICE"] > PRICE_CUT]
    facts = {
        "n_rows": len(products),
        "n_surviving_rows": len(survivors),
        "value_dist_all": dict(Counter(oracle(p) for p in products)),
        "value_dist_survivors": dict(Counter(oracle(p) for p in survivors)),
        "oracle": "_defect_value_skewed" if skewed else "_defect_value",
    }
    return Setting("synthetic" + ("_rare" if skewed else ""), "PRODUCTS",
                   "DEFECT_LEVEL", query, schema, counter, make_engine,
                   DEFECT_VALUES, facts)


def _agnews_base():
    """Load AG News and fit the oracle once; shared by every AG News setting so
    the (attr, pk) oracle cache is reused across runs (call COUNTS are unaffected:
    MLEnrichment records one call on every invocation, cached or not)."""
    data = load_agnews()
    clf = fit_text_classifier(data["train_texts"], data["train_labels"])
    assert set(map(str, clf.classes_)) <= set(data["classes"])
    preds = {r[data["pk"]]: str(p) for r, p in
             zip(data["eval_rows"], clf.predict([r[data["text_column"]]
                                                for r in data["eval_rows"]]))}
    return data, clf, preds


def agnews_setting(base, rare_value=None) -> Setting:
    """AG News distinct-topics, built exactly as ml_enrichment_exp.run_categorical
    / distinct_variance.run_agnews build it. ``rare_value`` subsamples that
    predicted topic's rows down to RARE_FRAC of the relation (protocol B)."""
    data, clf, preds = base
    pk, textcol, classes = data["pk"], data["text_column"], data["classes"]
    rows = list(data["eval_rows"])
    if rare_value is not None:
        others = [r for r in rows if preds[r[pk]] != rare_value]
        rare = [r for r in rows if preds[r[pk]] == rare_value]
        n_keep = int(round(RARE_FRAC / (1.0 - RARE_FRAC) * len(others)))
        kept = random.Random(AGNEWS_SUBSAMPLE_SEED).sample(rare, min(n_keep, len(rare)))
        rows = sorted(others + kept, key=lambda r: r[pk])

    counter = EnrichmentCounter()
    backend = MLEnrichment(counter=counter)
    rel_name = "DOCS"
    topic = VirtualAttribute(
        "topic", rel_name, backend.categorical_attr("topic", clf, textcol, pk),
        cost=1.0, domain_values=tuple(classes))
    rel = Relation(rel_name, pk, (pk, textcol, "n_words"), (topic,))
    schema = Schema((rel,))
    query = Query("AG-News_distinct_topic", (rel_name,),
                  distinct_key=(rel_name, "topic"), select="DISTINCT DOCS.topic")

    def make_engine():
        e = Engine()
        create_schema(e, schema, text_real={(rel_name, textcol)})
        load_rows(e, rel, rows)
        return e

    dist = dict(Counter(preds[r[pk]] for r in rows))
    facts = {"n_rows": len(rows), "n_surviving_rows": len(rows),
             "value_dist_all": dist, "value_dist_survivors": dist,
             "oracle": "TF-IDF + LogisticRegression (fit_text_classifier)"}
    if rare_value is not None:
        facts["rare_value"] = rare_value
        facts["rare_rows"] = dist.get(rare_value, 0)
        facts["rare_pct"] = round(100.0 * dist.get(rare_value, 0) / len(rows), 3)
    name = "agnews" + (f"_rare_{rare_value}" if rare_value else "")
    return Setting(name, rel_name, "topic", query, schema, counter, make_engine,
                   classes, facts)


# --------------------------------------------------------------------------- #
# Protocol A: uniform omission, then widen and recover on the same engine.
# --------------------------------------------------------------------------- #

def protocol_a(setting: Setting, omitted: str, seeds) -> dict:
    narrow = redeclare(setting.schema, setting.rel_name, setting.attr_name,
                       [v for v in setting.full_domain if v != omitted])
    off_answer, off_calls = setting.offline_answer()
    per_seed = []
    for seed in seeds:
        e = setting.make_engine()
        raised, err, answer_narrow = False, None, None
        try:
            r1 = run_farsight(e, setting.query, narrow, setting.counter,
                              batch_size=B, seed=seed)
            calls_before = r1.enrich_count
            answer_narrow = [list(x) for x in r1.answer]
        except ValueError as ex:
            raised, err = True, str(ex)
            calls_before = setting.counter.total
        mat_before = n_materialized(e, setting.schema, setting.rel_name, setting.attr_name)

        # widen: re-commit the attribute with the full domain, SAME engine,
        # every materialized cell kept.
        r2 = run_farsight(e, setting.query, setting.schema, setting.counter,
                          batch_size=B, seed=seed)
        extra = r2.enrich_count
        match_after = r2.answer == off_answer
        mat_after = n_materialized(e, setting.schema, setting.rel_name, setting.attr_name)
        e.close()

        # cold run under the correct domain, same seed
        e2 = setting.make_engine()
        r3 = run_farsight(e2, setting.query, setting.schema, setting.counter,
                          batch_size=B, seed=seed)
        cold_calls, cold_match = r3.enrich_count, r3.answer == off_answer
        e2.close()

        assert match_after, f"{setting.name}/{omitted}/seed{seed}: widened rerun != Offline"
        assert cold_match, f"{setting.name}/{omitted}/seed{seed}: cold run != Offline"
        per_seed.append({
            "seed": seed, "raised": raised, "error": err,
            "calls_before_raise": calls_before,
            "cells_materialized_before_raise": mat_before,
            "extra_calls_after_widening": extra,
            "total_calls": calls_before + extra,
            "cells_materialized_after": mat_after,
            "answer_narrow_domain": answer_narrow,
            "widened_matches_offline": match_after,
            "cold_correct_domain_calls": cold_calls,
            "cold_matches_offline": cold_match,
            "iterations_after_widening": r2.iterations,
        })
        print(f"    [A/{setting.name}/omit={omitted}] seed={seed} raised={raised} "
              f"before={calls_before} extra={extra} total={calls_before + extra} "
              f"cold={cold_calls}", flush=True)
    return {
        "setting": setting.name, "omitted_value": omitted,
        "declared_domain": [v for v in setting.full_domain if v != omitted],
        "full_domain": list(setting.full_domain),
        "offline_calls": off_calls,
        "offline_answer": [list(x) for x in off_answer],
        "facts": setting.facts,
        "per_seed": per_seed,
        "summary": {
            "seeds_raised": sum(p["raised"] for p in per_seed),
            "n_seeds": len(per_seed),
            "median_calls_before_raise": statistics.median(
                [p["calls_before_raise"] for p in per_seed]),
            "max_calls_before_raise": max(p["calls_before_raise"] for p in per_seed),
            "median_total_calls": statistics.median([p["total_calls"] for p in per_seed]),
            "median_cold_calls": statistics.median(
                [p["cold_correct_domain_calls"] for p in per_seed]),
            "all_exact_after_widening": all(p["widened_matches_offline"] for p in per_seed),
            "all_exact_cold": all(p["cold_matches_offline"] for p in per_seed),
        },
    }


# --------------------------------------------------------------------------- #
# Protocol C wrapper: run_farsight, then audit k still-missing surviving cells.
# The core loop is untouched; this is a pure wrapper.
# --------------------------------------------------------------------------- #

def audit(engine, query, schema, setting, declared_domain, k, rng):
    """Enrich k uniformly sampled still-missing surviving cells and check each
    against the DECLARED domain. Returns (cells_paid, first_hit_index, values).
    The audit does NOT write back: it only asks the oracle, so the query answer
    already returned is untouched and ``cells_paid`` is exactly the audit's cost.
    """
    attr = schema.virtual_attribute(setting.rel_name, setting.attr_name)
    pks = surviving_missing_pks(engine, query, schema, setting.rel_name, setting.attr_name)
    before = setting.counter.total
    sample = audit_sample(engine, query, schema, attr, k, rng)
    first_hit = None
    n_out = 0
    for i, (_pk, value) in enumerate(sample, start=1):
        if value not in declared_domain:
            n_out += 1
            if first_hit is None:
                first_hit = i
    return {"k": k, "cells_paid": setting.counter.total - before,
            "n_sampled": len(sample), "n_missing_surviving": len(pks),
            "n_out_of_domain": n_out, "first_hit_index": first_hit,
            "detected": first_hit is not None}


def run_farsight_audited(engine, query, schema, setting, declared_domain, seed,
                         ks, reps):
    """WRAPPER around run_farsight: run the loop to saturation, then audit.
    ``schema`` carries the (wrong) declared domain; the audit checks values
    against ``declared_domain``."""
    res = run_farsight(engine, query, schema, setting.counter, batch_size=B, seed=seed)
    query_calls = res.enrich_count
    audits = {}
    for k in ks:
        runs = []
        for rep in range(reps):
            rng = random.Random(10_000 + 1_000 * seed + rep)
            runs.append(audit(engine, query, schema, setting, declared_domain, k, rng))
        audits[str(k)] = runs
    return res, query_calls, audits


# --------------------------------------------------------------------------- #
# Protocol B (+ C on the same runs): rare omission.
# --------------------------------------------------------------------------- #

def protocol_bc(setting: Setting, omitted: str, seeds) -> dict:
    declared = tuple(v for v in setting.full_domain if v != omitted)
    narrow = redeclare(setting.schema, setting.rel_name, setting.attr_name, declared)
    off_answer, off_calls = setting.offline_answer()
    off_values = {str(r[0]) for r in off_answer}

    # control: same data, CORRECT full domain -> must be exact
    control = []
    for seed in seeds:
        e = setting.make_engine()
        r = run_farsight(e, setting.query, setting.schema, setting.counter,
                         batch_size=B, seed=seed)
        ok = r.answer == off_answer
        e.close()
        assert ok, f"{setting.name}/control/seed{seed}: full-domain run != Offline"
        control.append({"seed": seed, "calls": r.enrich_count,
                        "iters": r.iterations, "matches_offline": ok})

    per_seed = []
    for seed in seeds:
        e = setting.make_engine()
        rec = {"seed": seed}
        try:
            res, query_calls, audits = run_farsight_audited(
                e, setting.query, narrow, setting, declared, seed, AUDIT_KS, AUDIT_REPS)
            answer_values = {str(r[0]) for r in res.answer}
            rec.update({
                "raised": False, "error": None,
                "calls": query_calls, "iterations": res.iterations,
                "answer": sorted(answer_values),
                "matches_offline": res.answer == off_answer,
                "omitted_value_in_answer": omitted in answer_values,
                "silent_wrong_answer": (res.answer != off_answer
                                        and omitted not in answer_values),
                "audits": audits,
            })
        except ValueError as ex:
            rec.update({"raised": True, "error": str(ex),
                        "calls": setting.counter.total, "iterations": None,
                        "answer": None, "matches_offline": False,
                        "omitted_value_in_answer": False,
                        "silent_wrong_answer": False, "audits": None})
        e.close()
        if not rec["raised"]:
            # the prototype option itself, one fresh run per k: the loop is the
            # run above; the audit draws from the loop's random stream
            rec["run_farsight_audit_k_raised"] = {}
            for k in AUDIT_KS:
                e = setting.make_engine()
                try:
                    run_farsight(e, setting.query, narrow, setting.counter,
                                 batch_size=B, seed=seed, audit_k=k)
                    raised_k = False
                except ValueError:
                    raised_k = True
                e.close()
                rec["run_farsight_audit_k_raised"][str(k)] = raised_k
        per_seed.append(rec)
        print(f"    [B/{setting.name}/omit={omitted}] seed={seed} raised={rec['raised']} "
              f"calls={rec['calls']} silent_wrong={rec['silent_wrong_answer']} "
              f"option={rec.get('run_farsight_audit_k_raised')}", flush=True)

    silent = [p for p in per_seed if not p["raised"]]
    # protocol C: detection over the seeds of (B). Primary = the first audit draw
    # (rep 0) of each silent seed, i.e. exactly one audit per seed; the extra
    # repetitions give a tighter estimate of the same probability.
    c_table = {}
    for k in AUDIT_KS:
        first = [p["audits"][str(k)][0] for p in silent]
        allr = [r for p in silent for r in p["audits"][str(k)]]
        c_table[str(k)] = {
            "n_silent_seeds": len(silent),
            "seeds_detected_first_draw": sum(r["detected"] for r in first),
            "detection_rate_first_draw": (sum(r["detected"] for r in first) / len(first)
                                          if first else None),
            "detection_rate_over_all_seeds_first_draw":
                (sum(r["detected"] for r in first) + sum(p["raised"] for p in per_seed))
                / len(per_seed),
            "n_audit_draws": len(allr),
            "detection_rate_all_draws": (sum(r["detected"] for r in allr) / len(allr)
                                         if allr else None),
            "extra_cells_per_audit": sorted({r["cells_paid"] for r in allr}),
            "median_extra_cells": statistics.median([r["cells_paid"] for r in allr])
                                  if allr else None,
            "median_missing_surviving": statistics.median(
                [r["n_missing_surviving"] for r in allr]) if allr else None,
            "median_cells_to_first_detection": statistics.median(
                [r["first_hit_index"] for r in allr if r["detected"]])
                if any(r["detected"] for r in allr) else None,
            "run_farsight_audit_k_seeds_raised": sum(
                p["run_farsight_audit_k_raised"][str(k)] for p in silent),
        }

    return {
        "setting": setting.name, "omitted_value": omitted,
        "declared_domain": list(declared), "full_domain": list(setting.full_domain),
        "facts": setting.facts,
        "offline_calls": off_calls, "offline_values": sorted(off_values),
        "control_full_domain": control,
        "control_median_calls": statistics.median([c["calls"] for c in control]),
        "control_all_exact": all(c["matches_offline"] for c in control),
        "per_seed": per_seed,
        "audit_reps": AUDIT_REPS,
        "summary_b": {
            "n_seeds": len(per_seed),
            "seeds_raised": sum(p["raised"] for p in per_seed),
            "seeds_silent_wrong": sum(p["silent_wrong_answer"] for p in per_seed),
            "seeds_correct_anyway": sum(
                1 for p in per_seed if not p["raised"] and p["matches_offline"]),
            "median_calls": statistics.median([p["calls"] for p in per_seed]),
        },
        "summary_c": c_table,
    }


# --------------------------------------------------------------------------- #

def main():
    global AUDIT_REPS
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--skip-agnews", action="store_true")
    ap.add_argument("--skip-synthetic", action="store_true")
    ap.add_argument("--audit-reps", type=int, default=AUDIT_REPS)
    ap.add_argument("--agnews-a-classes", type=int, default=4)
    ap.add_argument("--agnews-b-classes", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(RESULTS_DIR, "domain.json"))
    ap.add_argument("--merge", nargs="*", default=None,
                    help="merge these result JSONs into --out")
    args = ap.parse_args()
    if args.merge:
        d = merge(args.merge, args.out)
        d["caveats"] = CAVEATS
        with open(args.out, "w") as f:
            json.dump(d, f, indent=2)
        print(f"merged {args.merge} -> {args.out}")
        return
    seeds = SEEDS[: args.seeds]
    AUDIT_REPS = args.audit_reps
    t_start = time.time()

    out = {
        "config": {
            "batch_size": B, "seeds": seeds,
            "allocator": ("run_farsight default: a fresh farsight.allocate."
                          "RateRankAllocator per run (rate rank)"),
            "audit_ks": AUDIT_KS, "audit_reps_per_seed": args.audit_reps,
            "rare_frac_target": RARE_FRAC,
            "synthetic": {"n_products": N_PRODUCTS, "data_seed": DATA_SEED,
                          "price_cut": PRICE_CUT,
                          "full_domain": list(DEFECT_VALUES)},
            "agnews_subsample_seed": AGNEWS_SUBSAMPLE_SEED,
        },
        "protocol_a": [], "protocol_bc": [],
    }

    def checkpoint():
        """Write the results so far, so a run that has to be cut short still
        leaves every COMPLETED group on disk."""
        out["wall_clock_s"] = round(time.time() - t_start, 1)
        out["exactness"] = {
            "protocol_a_all_exact_after_widening": all(
                g["summary"]["all_exact_after_widening"] for g in out["protocol_a"]),
            "protocol_a_all_exact_cold": all(
                g["summary"]["all_exact_cold"] for g in out["protocol_a"]),
            "protocol_bc_control_all_exact": all(
                g["control_all_exact"] for g in out["protocol_bc"]),
            "note": ("Farsight answers under the WRONG (narrowed) domain are the "
                     "measurement of protocol B and are recorded per seed as "
                     "matches_offline=false; they are not asserted."),
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)

    # ---------------- synthetic ---------------- #
    if not args.skip_synthetic:
        print("== protocol A: synthetic DISTINCT, uniform omission ==", flush=True)
        syn = synthetic_setting(skewed=False)
        print(f"  survivors={syn.facts['n_surviving_rows']} "
              f"dist={syn.facts['value_dist_survivors']}", flush=True)
        for omitted in DEFECT_VALUES:
            out["protocol_a"].append(protocol_a(syn, omitted, seeds))
            checkpoint()

        print("== protocol B/C: synthetic DISTINCT, rare omission (High 0.5%) ==", flush=True)
        syn_rare = synthetic_setting(skewed=True)
        print(f"  survivors={syn_rare.facts['n_surviving_rows']} "
              f"dist={syn_rare.facts['value_dist_survivors']}", flush=True)
        out["protocol_bc"].append(protocol_bc(syn_rare, "High", seeds))
        checkpoint()

    # ---------------- AG News ---------------- #
    if not args.skip_agnews:
        print("== AG News: loading data and fitting oracle ==", flush=True)
        base = _agnews_base()
        ag = agnews_setting(base)
        print(f"  rows={ag.facts['n_rows']} dist={ag.facts['value_dist_all']}", flush=True)
        print("== protocol A: AG News distinct topics, uniform omission ==", flush=True)
        for omitted in list(base[0]["classes"])[: args.agnews_a_classes]:
            out["protocol_a"].append(protocol_a(ag, omitted, seeds))
            checkpoint()

        print("== protocol B/C: AG News distinct topics, rare omission ==", flush=True)
        for omitted in list(base[0]["classes"])[: args.agnews_b_classes]:
            ag_rare = agnews_setting(base, rare_value=omitted)
            print(f"  [{omitted}] rows={ag_rare.facts['n_rows']} "
                  f"rare={ag_rare.facts['rare_rows']} ({ag_rare.facts['rare_pct']}%)",
                  flush=True)
            out["protocol_bc"].append(protocol_bc(ag_rare, omitted, seeds))
            checkpoint()

    checkpoint()
    print(f"\nwall_clock={out['wall_clock_s']}s  wrote {args.out}", flush=True)




# --------------------------------------------------------------------------- #
# Merge the two halves.
# --------------------------------------------------------------------------- #

def merge(paths, out_path):
    merged = None
    wall = 0.0
    for p in paths:
        with open(p) as f:
            d = json.load(f)
        wall += d.get("wall_clock_s", 0.0)
        if merged is None:
            merged = d
        else:
            merged["protocol_a"] += d["protocol_a"]
            merged["protocol_bc"] += d["protocol_bc"]
    merged["wall_clock_s"] = round(wall, 1)
    merged["wall_clock_note"] = (
        f"sum over the {len(paths)} processes this was split across "
        f"({', '.join(os.path.basename(p) for p in paths)}), which ran concurrently, so "
        f"the elapsed time was lower")
    merged["exactness"] = {
        "protocol_a_all_exact_after_widening": all(
            g["summary"]["all_exact_after_widening"] for g in merged["protocol_a"]),
        "protocol_a_all_exact_cold": all(
            g["summary"]["all_exact_cold"] for g in merged["protocol_a"]),
        "protocol_bc_control_all_exact": all(
            g["control_all_exact"] for g in merged["protocol_bc"]),
        "note": merged["exactness"]["note"],
    }
    merged["source_files"] = [os.path.basename(p) for p in paths]
    reps = {}
    for p in paths:
        with open(p) as f:
            reps[os.path.basename(p)] = json.load(f)["config"]["audit_reps_per_seed"]
    merged["config"]["audit_reps_per_seed"] = reps
    with open(out_path, "w") as f:
        json.dump(merged, f, indent=2)
    return merged


CAVEATS = [
    "Protocol A changes only the DECLARATION: the oracle, the data, and therefore every "
    "cell's true value are identical to the paper's runs. Protocol B additionally changes "
    "the data so the omitted value is rare (the skewed synthetic oracle, or the AG News "
    "subsample); the enrichment function itself is still unchanged. Offline (the ground "
    "truth) is always run under the correct domain, since Offline under a narrowed domain "
    "raises the same ValueError on its first out-of-domain cell.",
    "The synthetic skew puts the rare value on 0.5% of ALL rows (10 of 2,000); among the "
    "PRICE > 6000 survivors the query actually ranges over it is 7 of 1,049, i.e. 0.67%. "
    "The AG News subsample targets 0.5% of the relation directly, and there the query has "
    "no real predicate, so survivors and rows coincide.",
    "Protocol B's synthetic setting reuses the skewed oracle of "
    "experiments/distinct_variance.py verbatim (Low 90 / Medium 9.5 / High 0.5 by a hash of "
    "PID), so only High can be made the rare omitted value there; the three uniform-omission "
    "choices are all covered in protocol A.",
    "The AG News rare-value subsample keeps every row of the other topics and a fixed random "
    "sample (seed 7) of the omitted topic's rows, so its relation is smaller than the 4,000 "
    "rows of the Table 3 row; the protocol-A AG News rows use the full 4,000-row relation.",
    "AG News topics are the classifier's PREDICTED labels (as in the paper's run), so 'the "
    "true domain' means the set of values the oracle can emit on these rows, which is what "
    "the DISTINCT answer ranges over.",
    "One MLEnrichment oracle cache is shared across the AG News runs of one setting, so a "
    "cell is predicted at most once. Counts are unaffected (the counter records every "
    "invocation, cached or not) but per-run wall-clock is not meaningful and is not "
    "reported; cells enriched is the cache-independent quantity the paper reports.",
    "The protocol-C audit does not write its values back, so the reported extra cells are "
    "exactly the audit's cost and the already-returned answer is untouched. A deployment "
    "would write them back and get them for free.",
    "Detection rates at one audit per seed are measured on 10 seeds (or fewer, when some "
    "seeds raised), so they carry a large binomial error; the extra repeated draws are "
    "reported alongside for that reason.",
    "No run used an LLM; the vLLM server was not touched.",
]


if __name__ == "__main__":
    main()
