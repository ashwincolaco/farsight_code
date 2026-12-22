"""What an observation-driven allocator buys.

Three parts, all of them scheduling questions (allocation cannot change the
answer, and every Farsight run below asserts its answer equals ``run_offline``
on a fresh engine of the same data):

  (1) RateRank on iPDB SemanticMovies FV1 (B=64, seed 7), next to the
      proportional / round-robin / selective-first numbers already on file in
      results/studies/allocators.json and iPDB's measured count.

  (2) RateRankPerCost: RateRank ranked by observed release rate PER UNIT COST,
      i.e. the observed form of Equation 1's value per cost. Run on SemBench
      medical Q5 (B=256, seed 0) and e-commerce Q13 (B=64, seed 7) under three
      cost settings (UNIT / PRICE / LATENCY), with the per-cell weights taken
      from results/studies/costweights.json.

  (3) The request-level token and dollar model of
      results/studies/quality_and_tokens.json, applied verbatim to the
      per-attribute counts of RateRank and RateRankPerCost on Q13.

No model server and no GPU is used; DuckDB is pinned to 4 threads.

Run:  .venv/bin/python experiments/studies/alloc_followup.py --parts 1,2,3
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import duckdb  # noqa: E402

# Other experiments share this machine: keep every connection at 4 threads.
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
from farsight.schema import Schema  # noqa: E402
from experiments.studies.adaptive_alloc import (  # noqa: E402
    ProportionalAllocator, RateRank, TracingAllocator,
)

RES = os.path.join(ROOT, "results", "studies")
OUT = os.path.join(RES, "alloc_followup.json")
ALLOCATORS_JSON = os.path.join(RES, "allocators.json")
ADAPTIVE_JSON = os.path.join(RES, "adaptive_alloc.json")
COSTWEIGHTS_JSON = os.path.join(RES, "costweights.json")
QT_JSON = os.path.join(RES, "quality_and_tokens.json")


# --------------------------------------------------------------------------- #
# The cost-aware allocator
# --------------------------------------------------------------------------- #

class RateRankPerCost(RateRank):
    """RateRank ranked by observed release rate PER UNIT COST.

    Identical to ``experiments.studies.adaptive_alloc.RateRank`` (same observed
    release rates, computed only from probe sizes and its own past allocations;
    same winner-takes-the-batch decision; same tie-breaks) except that the rank
    key is rate(A) / cost(A), where cost(A) is ``VirtualAttribute.cost`` -- the
    same field ``allocate_budget`` divides by in Equation 1. So this is the
    OBSERVED form of Equation 1's value per cost: Equation 1 uses the static
    proxy |nf[A]| for value, this uses the measured release rate.

    On the first iteration nothing has been observed, so the batch is split in
    proportion to 1/cost (largest-remainder rounding, capped at each attribute's
    pending count, name-ascending tie-break). Under UNIT costs that split is the
    even split RateRank bootstraps with, so RateRankPerCost(UNIT) must reproduce
    RateRank exactly; the run records whether it does.
    """

    def decide(self, sizes, costs, B):
        out = {a: 0 for a in sizes}
        pending = {a: n for a, n in sizes.items() if n > 0}
        if not pending or B <= 0:
            return out
        known = [a for a in sorted(pending) if a in self.rates]
        if not known:
            return _inverse_cost_split(pending, costs, B, out)
        winner = min(known, key=lambda a: (-(self.rates[a] / costs[a]), pending[a], a))
        out[winner] = min(B, pending[winner])
        return out


def _inverse_cost_split(pending, costs, B, out):
    """Split B over the pending attributes in proportion to 1/cost."""
    w = {a: 1.0 / costs[a] for a in pending}
    tot = sum(w.values())
    raw = {a: B * w[a] / tot for a in pending}
    for a in pending:
        out[a] = min(int(raw[a]), pending[a])
    remaining = B - sum(out.values())
    order = sorted(pending, key=lambda a: (-(raw[a] - int(raw[a])), a))
    i = guard = 0
    while remaining > 0 and guard < 10 * (len(pending) + 1):
        a = order[i % len(order)]
        if out[a] < pending[a]:
            out[a] += 1
            remaining -= 1
        i += 1
        guard += 1
    return out


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #

def load_json(path):
    with open(path) as f:
        return json.load(f)


def save(section, payload):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    doc = load_json(OUT) if os.path.exists(OUT) else {}
    doc["name"] = "alloc_followup"
    doc["date_utc"] = time.strftime("%Y-%m-%d", time.gmtime())
    doc[section] = payload
    with open(OUT, "w") as f:
        json.dump(doc, f, indent=1)
    print(f"  -> wrote {section} to {OUT}", flush=True)


def with_costs(schema: Schema, costs_by_attr: dict) -> Schema:
    """Return the same schema with VirtualAttribute.cost replaced (frozen
    dataclasses, so rebuild by ``dataclasses.replace``)."""
    rels = []
    for r in schema.relations:
        v = tuple(replace(a, cost=float(costs_by_attr.get(a.name, a.cost)))
                  for a in r.virtual)
        rels.append(replace(r, virtual=v))
    return Schema(tuple(rels))


def costed(per_attr: dict, weights: dict) -> dict:
    """PRICE dollars and LATENCY seconds recomputed from per-attribute cells."""
    usd = sum(n * weights[k]["usd"] for k, n in per_attr.items())
    sec = sum(n * weights[k]["seconds"] for k, n in per_attr.items())
    return {"usd_PRICE": usd, "seconds_LATENCY": sec}


def _trim(trace, keep=5):
    if len(trace) <= 2 * keep:
        return trace
    return trace[:keep] + [{"...": f"{len(trace) - 2 * keep} iterations elided"}] \
        + trace[-keep:]


def run_one(label, make_engine, query, schema, counter, batch_size, seed,
            allocator, off_answer, weights=None):
    e = make_engine(schema)
    counter.reset()
    t0 = time.perf_counter()
    far = run_farsight(e, query, schema, counter, batch_size=batch_size, seed=seed,
                       allocator=allocator)
    wall = time.perf_counter() - t0
    e.close()
    exact = far.answer == off_answer
    assert exact, f"{label}: Farsight answer != run_offline answer"
    rec = {
        "cells": far.enrich_count,
        "per_attr": dict(far.counts),
        "iterations": far.iterations,
        "exact_vs_offline": bool(exact),
        "answer_rows": len(far.answer),
        "wall_s": round(wall, 2),
        "probe_s": round(far.probe_time, 2),
        "fetch_s": round(far.fetch_time, 2),
        "model_s": round(far.model_time, 2),
        "writeback_s": round(far.writeback_time, 2),
        "final_s": round(far.final_time, 2),
    }
    if weights is not None:
        rec.update(costed(dict(far.counts), weights))
    if isinstance(allocator, TracingAllocator):
        rec["initial_probe_sizes"] = allocator.trace[0]["sizes"] if allocator.trace else {}
        rec["iteration1_allocation"] = allocator.trace[0]["alloc"] if allocator.trace else {}
        rec["trace"] = _trim(allocator.trace)
        rates = getattr(allocator, "rates", None)
        if rates:
            rec["observed_rates_final"] = {a: round(v, 6) for a, v in rates.items()}
    print(f"  {label:34s} cells={far.enrich_count:7d} iters={far.iterations:5d} "
          f"exact={exact} ({wall:.1f}s)\n      per_attr={dict(far.counts)}", flush=True)
    return rec


# --------------------------------------------------------------------------- #
# Part 1: RateRank on iPDB FV1
# --------------------------------------------------------------------------- #

def part1():
    from experiments.ipdb_semanticmovies import (
        QUERIES, build_schema, build_staging, load_gold, make_engine)

    t_start = time.perf_counter()
    build_staging()
    gold_genre, gold_lang, gold_neg = load_gold()
    counter = EnrichmentCounter()
    schema, text_real = build_schema(counter, gold_genre, gold_lang, gold_neg)
    q = QUERIES["FV1"]

    print("=== part 1: iPDB FV1, RateRank (B=64, seed 7) ===", flush=True)
    e = make_engine(schema, text_real)
    counter.reset()
    t0 = time.perf_counter()
    off = run_offline(e, q, schema, counter)
    off_wall = time.perf_counter() - t0
    e.close()
    print(f"  offline: {off.enrich_count} cells, {len(off.answer)} answer rows "
          f"({off_wall:.1f}s)", flush=True)

    alloc = RateRank("rate_rank")
    rec = run_one("RateRank", lambda s: make_engine(s, text_real), q, schema,
                  counter, 64, 7, alloc, off.answer)

    a = load_json(ALLOCATORS_JSON)
    fv1 = next(r for r in a["rows"] if r["row"] == "ipdb_fv1")
    on_file = {}
    for name in ("proportional", "round_robin", "selective_first"):
        r = fv1["runs"][name]
        on_file[name] = {
            "cells": r["total_cells"], "per_attr": r["per_attribute_cells"],
            "iterations": r["iterations"], "exact_equals_offline": r["exact_equals_offline"],
            "source": f"results/studies/allocators.json rows[row=ipdb_fv1].runs.{name}",
        }
    on_file["ipdb_measured"] = {
        "cells": fv1["rival"]["cells"], "requests": fv1["rival"]["requests"],
        "system": fv1["rival"]["system"],
        "source": "results/studies/allocators.json rows[row=ipdb_fv1].rival.cells",
        "upstream_source": fv1["rival"]["source"],
    }
    payload = {
        "query": "iPDB SemanticMovies FV1: virtual lang='Hindi' on MOVIE joined "
                 "with virtual is_negative on REVIEW (5,000 movies, 91,763 reviews)",
        "harness": "experiments/ipdb_semanticmovies.py (build_staging, load_gold, "
                   "build_schema, make_engine, QUERIES['FV1'])",
        "params": {"batch_size": 64, "seed": 7,
                   "allocator": "experiments.studies.adaptive_alloc.RateRank"},
        "offline_reference": {
            "cells": off.enrich_count, "per_attr": dict(off.counts),
            "answer_rows": len(off.answer), "wall_s": round(off_wall, 2),
            "note": "fresh engine over the same data; every Farsight run asserts "
                    "its answer equals this one"},
        "rate_rank": rec,
        "on_file_comparison": on_file,
        "wall_seconds": round(time.perf_counter() - t_start, 1),
    }
    save("part1_raterank_ipdb_fv1", payload)
    return payload


# --------------------------------------------------------------------------- #
# Part 2: cost-aware rate rank
# --------------------------------------------------------------------------- #

def weight_tables():
    """Per-cell PRICE (USD) and LATENCY (s) weights, read from costweights.json."""
    cw = load_json(COSTWEIGHTS_JSON)
    out = {}
    for qk in ("medical_q5", "ecomm_q13"):
        groups = cw["queries"][qk]["systems"]["Farsight"]["groups"]
        mod = cw["queries"][qk]["attribute_modalities"]
        out[qk] = {g["label"]: {"usd": g["usd_per_call"],
                                "seconds": g["seconds_per_call"],
                                "modality": mod[g["label"]],
                                "instruction_tokens": g["instr"]}
                   for g in groups}
    return cw, out


def cost_settings(weights, key_to_attr):
    """{setting: {attribute name: cost}} for UNIT / PRICE / LATENCY."""
    return {
        "UNIT": {key_to_attr[k]: 1.0 for k in weights},
        "PRICE": {key_to_attr[k]: w["usd"] for k, w in weights.items()},
        "LATENCY": {key_to_attr[k]: w["seconds"] for k, w in weights.items()},
    }


def part2_medical(weights):
    from farsight.database import create_schema, load_rows
    from experiments.sembench_medical import build, load_patients, q5

    t_start = time.perf_counter()
    rows, gold_audio, gold_xray = load_patients()
    counter = EnrichmentCounter()
    base_schema, text_real = build(counter, gold_audio, gold_xray)
    q = q5()

    def make_engine(schema):
        e = Engine()
        create_schema(e, schema, text_real=text_real)
        load_rows(e, schema.relation("PATIENTS"), rows)
        return e

    print("\n=== part 2a: SemBench medical Q5 (B=256, seed 0) ===", flush=True)
    e = make_engine(base_schema)
    counter.reset()
    t0 = time.perf_counter()
    off = run_offline(e, q, base_schema, counter)
    off_wall = time.perf_counter() - t0
    e.close()
    print(f"  offline: {off.enrich_count} cells, {len(off.answer)} answer rows "
          f"({off_wall:.1f}s)", flush=True)

    key_to_attr = {k: k for k in weights}          # counter key == attribute name
    settings = cost_settings(weights, key_to_attr)
    runs = {}
    for sname, costs in settings.items():
        schema = with_costs(base_schema, costs)
        runs[f"rate_rank_per_cost/{sname}"] = dict(
            run_one(f"RateRankPerCost [{sname}]", make_engine, q, schema, counter,
                    256, 0, RateRankPerCost(f"rate_rank_per_cost_{sname}"),
                    off.answer, weights),
            cost_setting=sname, cost_values=costs)
    return {
        "query": "SemBench medical gold Q5: smoking_history='Never' AND "
                 "audio_abnormal=1 AND xray_abnormal=1 over 11,112 patients",
        "harness": "experiments/sembench_medical.py (load_patients, build, q5)",
        "params": {"batch_size": 256, "seed": 0, "n_patients": len(rows)},
        "per_cell_weights": weights,
        "offline_reference": {"cells": off.enrich_count, "per_attr": dict(off.counts),
                              "answer_rows": len(off.answer),
                              "wall_s": round(off_wall, 2)},
        "runs_new": runs,
        "wall_seconds": round(time.perf_counter() - t_start, 1),
    }, off


def part2_ecomm(weights):
    from farsight.database import create_schema, load_rows
    from experiments import sembench_ecomm as ec

    t_start = time.perf_counter()
    rows, gold, domains = ec.load_gold()
    spec = next(s for s in ec.specs(domains) if s["qid"] == "Q13")
    counter = EnrichmentCounter()
    base_schema = ec.build_schema(counter, gold, domains, spec["rel_fields"])
    q = spec["query"]

    def make_engine(schema):
        e = Engine()
        create_schema(e, schema)
        for rel in schema.relations:
            load_rows(e, rel, rows)
        return e

    print(f"\n=== part 2b: SemBench e-commerce Q13 (B={ec.BATCH_SIZE}, "
          f"seed {ec.SEED}), {len(rows)} products ===", flush=True)
    e = make_engine(base_schema)
    counter.reset()
    t0 = time.perf_counter()
    off = run_offline(e, q, base_schema, counter)
    off_wall = time.perf_counter() - t0
    e.close()
    print(f"  offline: {off.enrich_count} cells, {len(off.answer)} answer rows "
          f"({off_wall:.1f}s)", flush=True)

    key_to_attr = {k: k.split(".", 1)[1] for k in weights}   # PRODUCTS.x -> x
    settings = cost_settings(weights, key_to_attr)
    runs = {}
    for sname, costs in settings.items():
        schema = with_costs(base_schema, costs)
        runs[f"rate_rank_per_cost/{sname}"] = dict(
            run_one(f"RateRankPerCost [{sname}]", make_engine, q, schema, counter,
                    ec.BATCH_SIZE, ec.SEED,
                    RateRankPerCost(f"rate_rank_per_cost_{sname}"), off.answer,
                    weights),
            cost_setting=sname, cost_values=costs)
    # proportional under PRICE / LATENCY is not on file for Q13 (costweights.json
    # ran the cost-weighted allocation on medical Q5 only), so run it here.
    for sname in ("PRICE", "LATENCY"):
        schema = with_costs(base_schema, settings[sname])
        runs[f"proportional/{sname}"] = dict(
            run_one(f"proportional [{sname}]", make_engine, q, schema, counter,
                    ec.BATCH_SIZE, ec.SEED,
                    ProportionalAllocator(f"proportional_{sname}"), off.answer,
                    weights),
            cost_setting=sname, cost_values=settings[sname])
    return {
        "query": "SemBench e-commerce gold Q13: eight-conjunct semantic selection "
                 f"over {len(rows)} products",
        "harness": "experiments/sembench_ecomm.py (load_gold, specs, build_schema)",
        "params": {"batch_size": ec.BATCH_SIZE, "seed": ec.SEED,
                   "n_products": len(rows)},
        "per_cell_weights": weights,
        "offline_reference": {"cells": off.enrich_count, "per_attr": dict(off.counts),
                              "answer_rows": len(off.answer),
                              "wall_s": round(off_wall, 2)},
        "runs_new": runs,
        "wall_seconds": round(time.perf_counter() - t_start, 1),
    }, off


def on_file_rows(weights_med, weights_ec):
    """Rows reused from adaptive_alloc.json / costweights.json, costed the same
    way (per-attribute cells x the same per-cell weights)."""
    ad = load_json(ADAPTIVE_JSON)["rows"]
    cw = load_json(COSTWEIGHTS_JSON)

    med = {}
    for r in cw["cost_weighted_allocation_medical_q5"]["rows"]:
        alloc = {"proportional (Eq. 2)": "proportional",
                 "selective-first": "selective_first"}[r["allocator"]]
        med[f"{alloc}/{r['weight_set_used_as_cost']}"] = {
            "cells": r["cells"], "per_attr": r["per_attr"],
            "iterations": r["iterations"],
            "exact_vs_offline": r["farsight_equals_offline"],
            "answer_rows": r["answer_rows"],
            "cost_setting": r["weight_set_used_as_cost"],
            "cost_values": r["cost_values"],
            "usd_PRICE": r["usd_PRICE"], "seconds_LATENCY": r["seconds_LATENCY"],
            "source": "results/studies/costweights.json "
                      "cost_weighted_allocation_medical_q5.rows[]",
            "recost_check": costed(r["per_attr"], weights_med),
        }
    rr = ad["medical_q5"]["runs"]["rate_rank"]
    med["rate_rank/UNIT"] = dict(
        cells=rr["cells"], per_attr=rr["per_attr"], iterations=rr["iterations"],
        exact_vs_offline=rr["exact_vs_offline"], answer_rows=rr["answer_rows"],
        cost_setting="UNIT (cost-blind by construction)",
        source="results/studies/adaptive_alloc.json rows.medical_q5.runs.rate_rank",
        **costed(rr["per_attr"], weights_med))

    ec = {}
    for name, key in (("proportional", "proportional/UNIT"),
                      ("selective_name", "selective_first/UNIT"),
                      ("rate_rank", "rate_rank/UNIT")):
        r = ad["ecomm_Q13"]["runs"][name]
        ec[key] = dict(
            cells=r["cells"], per_attr=r["per_attr"], iterations=r["iterations"],
            exact_vs_offline=r["exact_vs_offline"], answer_rows=r["answer_rows"],
            cost_setting="UNIT",
            source=f"results/studies/adaptive_alloc.json rows.ecomm_Q13.runs.{name}",
            **costed(r["per_attr"], weights_ec))
    return med, ec


def part2():
    cw, w = weight_tables()
    med_rec, _ = part2_medical(w["medical_q5"])
    ec_rec, _ = part2_ecomm(w["ecomm_q13"])
    med_on_file, ec_on_file = on_file_rows(w["medical_q5"], w["ecomm_q13"])
    med_rec["runs_on_file"] = med_on_file
    ec_rec["runs_on_file"] = ec_on_file

    # Palimpzest's measured numbers for both rows (measured per operator).
    pzb = load_json(os.path.join(ROOT, "results", "palimpzest_baseline.json"))
    pzmed = pzb["queries"]["sembench_medical_q5"]["measured"]
    med_pz = {}
    for opname, stats in pzmed["by_operator"].items():
        attr = "audio_abnormal" if "lung sound" in opname else "xray_abnormal"
        med_pz[attr] = stats["requests"]
    assert sum(med_pz.values()) == pzmed["stub_requests"] == 3369
    med_rec["palimpzest_measured"] = {
        "cells": pzmed["stub_requests"], "per_attr": med_pz,
        "source": "results/palimpzest_baseline.json queries.sembench_medical_q5"
                  ".measured (stub_requests, by_operator); the same 3,369 cited in "
                  "results/studies/adaptive_alloc.json rows.medical_q5.rival"
                  ".palimpzest_measured_audio_first",
        **costed(med_pz, w["medical_q5"]),
    }
    qt = load_json(QT_JSON)["parts"]["2_ecomm_q13_tokens_and_dollars"]
    pz = qt["request_counts"]["Palimpzest_cascade"]
    pz_per_attr = {f"PRODUCTS.{k}": v for k, v in pz["per_conjunct"].items()}
    ec_rec["palimpzest_measured"] = {
        "cells": pz["total"], "per_attr": pz_per_attr,
        "source": "results/studies/quality_and_tokens.json parts."
                  "2_ecomm_q13_tokens_and_dollars.request_counts.Palimpzest_cascade "
                  "(upstream: " + pz["source"] + ")",
        **costed(pz_per_attr, w["ecomm_q13"]),
    }

    # consistency: RateRankPerCost under UNIT should reproduce RateRank exactly
    checks = {}
    for label, rec, of in (("medical_q5", med_rec, med_on_file),
                           ("ecomm_q13", ec_rec, ec_on_file)):
        new = rec["runs_new"]["rate_rank_per_cost/UNIT"]
        ref = of["rate_rank/UNIT"]
        checks[label] = {
            "rate_rank_per_cost_UNIT_cells": new["cells"],
            "rate_rank_UNIT_cells_on_file": ref["cells"],
            "cells_match": new["cells"] == ref["cells"],
            "per_attr_match": new["per_attr"] == ref["per_attr"],
            "note": "RateRankPerCost with all costs = 1 is RateRank (same rank key, "
                    "same first-iteration split), so these must agree",
        }
    payload = {
        "allocator": {
            "name": "RateRankPerCost",
            "definition": "identical to experiments/studies/adaptive_alloc.py's "
                          "RateRank except the rank key is (observed release rate) / "
                          "cost(A), cost(A) = VirtualAttribute.cost, the field "
                          "allocate_budget divides by in Equation 1; the first "
                          "iteration, with nothing observed, splits the batch in "
                          "proportion to 1/cost",
            "implementation": "experiments/studies/alloc_followup.py RateRankPerCost",
        },
        "cost_settings": "VirtualAttribute.cost set to 1 (UNIT), to the per-cell USD "
                         "(PRICE) or to the per-cell seconds (LATENCY); weights from "
                         "results/studies/costweights.json queries.<q>.systems."
                         "Farsight.groups[].usd_per_call / seconds_per_call",
        "weights_source": {
            "PRICE": "results/studies/costweights.json weights.PRICE",
            "LATENCY": "results/studies/costweights.json weights.LATENCY"},
        "medical_q5": med_rec,
        "ecomm_q13": ec_rec,
        "unit_cost_consistency_check": checks,
    }
    save("part2_cost_aware_rate_rank", payload)
    return payload


# --------------------------------------------------------------------------- #
# Part 3: request-level tokens and dollars for Q13
# --------------------------------------------------------------------------- #

QUESTION_TOKENS = 20      # quality_and_tokens assumption
ANSWER_TOKENS = 2         # quality_and_tokens assumption


def cost_model(requests_by_conjunct, text_tok, img_tok, modality, fused=None):
    """Verbatim the model of experiments/studies/quality_and_tokens_cost.py."""
    if fused is not None:
        n, nq = fused
        inp = n * (img_tok + text_tok + nq * QUESTION_TOKENS)
        return {"requests": n, "input_tokens": int(round(inp)),
                "output_tokens": n * ANSWER_TOKENS,
                "image_requests": n, "text_requests": n}
    inp = 0
    n = im = tx = 0
    for conj, cnt in requests_by_conjunct.items():
        m = modality[conj]
        per = QUESTION_TOKENS
        if m["reads_text"]:
            per += text_tok
            tx += cnt
        if m["reads_image"]:
            per += img_tok
            im += cnt
        inp += cnt * per
        n += cnt
    return {"requests": n, "input_tokens": int(round(inp)),
            "output_tokens": n * ANSWER_TOKENS,
            "image_requests": im, "text_requests": tx}


def dollars(entry, price):
    d = (entry["input_tokens"] / 1e6 * price["input_per_1m"]
         + entry["output_tokens"] / 1e6 * price["output_per_1m"])
    return round(d, 4)


def part3():
    t_start = time.perf_counter()
    qt = load_json(QT_JSON)["parts"]["2_ecomm_q13_tokens_and_dollars"]
    cw = load_json(COSTWEIGHTS_JSON)
    ad = load_json(ADAPTIVE_JSON)["rows"]["ecomm_Q13"]
    mine = load_json(OUT)["part2_cost_aware_rate_rank"]["ecomm_q13"]["runs_new"]

    n_products = qt["text_measurement"]["n_products"]
    mean_text = qt["text_measurement"]["mean_text_tokens"]
    prices = {m: qt["scenarios"]["primary"][m]["price"] for m in ("gpt-4o-mini", "gpt-4o")}

    def as_modality(d):
        return {k: {"reads_text": v == "text", "reads_image": v == "image"}
                for k, v in d.items()}

    mod_qt = as_modality(qt["assumptions"]["modality_primary"])
    mod_cw = as_modality({k.split(".", 1)[1]: v for k, v in
                          cw["queries"]["ecomm_q13"]["attribute_modalities"].items()})

    def strip(d):
        return {k.split(".", 1)[1] if k.startswith("PRODUCTS.") else k: v
                for k, v in d.items()}

    counts = {
        "Farsight_proportional": (qt["request_counts"]["Farsight"]["per_conjunct"],
                                  "results/studies/quality_and_tokens.json parts."
                                  "2_ecomm_q13_tokens_and_dollars.request_counts.Farsight"),
        "Farsight_RateRank_unit": (strip(ad["runs"]["rate_rank"]["per_attr"]),
                                   "results/studies/adaptive_alloc.json rows."
                                   "ecomm_Q13.runs.rate_rank.per_attr"),
        "Palimpzest_cascade": (qt["request_counts"]["Palimpzest_cascade"]["per_conjunct"],
                               "results/studies/quality_and_tokens.json parts."
                               "2_ecomm_q13_tokens_and_dollars.request_counts."
                               "Palimpzest_cascade"),
    }
    for s in ("UNIT", "PRICE", "LATENCY"):
        counts[f"Farsight_RateRankPerCost_{s}"] = (
            strip(mine[f"rate_rank_per_cost/{s}"]["per_attr"]),
            f"this file part2_cost_aware_rate_rank.ecomm_q13.runs_new."
            f"rate_rank_per_cost/{s}.per_attr")

    order = ["LOTUS_fused", "Palimpzest_cascade", "Farsight_proportional",
             "Farsight_RateRank_unit", "Farsight_RateRankPerCost_UNIT",
             "Farsight_RateRankPerCost_PRICE", "Farsight_RateRankPerCost_LATENCY"]

    tables = {}
    for mod_name, modality in (("quality_and_tokens_primary", mod_qt),
                               ("costweights_classification", mod_cw)):
        per_model = {}
        for mname, price in prices.items():
            img = price["image_tokens_low_detail"]
            systems = {"LOTUS_fused": cost_model(None, mean_text, img, modality,
                                                 fused=(n_products, 8))}
            for k, (c, _src) in counts.items():
                systems[k] = cost_model(c, mean_text, img, modality)
            for v in systems.values():
                v["dollars"] = dollars(v, price)
                v["total_tokens"] = v["input_tokens"] + v["output_tokens"]
            cheapest = min(systems, key=lambda k: systems[k]["dollars"])
            per_model[mname] = {
                "price": price,
                "systems": {k: systems[k] for k in order},
                "cheapest": cheapest,
                "cheapest_dollars": systems[cheapest]["dollars"],
                "ratio_vs_farsight_proportional": {
                    k: round(systems[k]["dollars"] / systems["Farsight_proportional"]["dollars"], 3)
                    for k in order},
            }
        tables[mod_name] = per_model

    # Reproduction check: under the quality_and_tokens modality split, the three
    # systems that file already priced must come out identical here.
    repro = {}
    for mname in prices:
        ref = qt["scenarios"]["primary"][mname]["systems"]
        got = tables["quality_and_tokens_primary"][mname]["systems"]
        pairs = {"LOTUS_fused": "LOTUS_fused", "Farsight": "Farsight_proportional",
                 "Palimpzest_cascade": "Palimpzest_cascade"}
        repro[mname] = {
            k: {"on_file_dollars": ref[k]["dollars"], "recomputed_dollars": got[v]["dollars"],
                "on_file_input_tokens": ref[k]["input_tokens"],
                "recomputed_input_tokens": got[v]["input_tokens"],
                "match": (ref[k]["dollars"] == got[v]["dollars"]
                          and ref[k]["input_tokens"] == got[v]["input_tokens"])}
            for k, v in pairs.items()}
    repro["all_match"] = all(r["match"] for m in prices for r in repro[m].values())
    assert repro["all_match"], "did not reproduce quality_and_tokens.json's numbers"

    payload = {
        "method": "experiments/studies/quality_and_tokens_cost.py cost_model, "
                  "applied verbatim: one request per cell, 20 question tokens per "
                  "conjunct, 2 answer tokens per request, the dataset mean text "
                  "length charged to every request that reads text, one low-detail "
                  "image charged per request that reads the image, LOTUS fused as "
                  "one request per product carrying image + text + 8 questions",
        "inputs": {
            "n_products": n_products,
            "mean_text_tokens": mean_text,
            "mean_text_tokens_source": "results/studies/quality_and_tokens.json parts."
                                       "2_ecomm_q13_tokens_and_dollars.text_measurement"
                                       ".mean_text_tokens",
            "question_tokens_per_conjunct": QUESTION_TOKENS,
            "answer_tokens_per_request": ANSWER_TOKENS,
            "prices": prices,
            "price_source": "results/studies/quality_and_tokens.json parts."
                            "2_ecomm_q13_tokens_and_dollars.scenarios.primary.<model>.price",
        },
        "modality_splits": {
            "quality_and_tokens_primary": qt["assumptions"]["modality_primary"],
            "costweights_classification": {
                k.split(".", 1)[1]: v for k, v in
                cw["queries"]["ecomm_q13"]["attribute_modalities"].items()},
            "differ": qt["assumptions"]["modality_primary"] != {
                k.split(".", 1)[1]: v for k, v in
                cw["queries"]["ecomm_q13"]["attribute_modalities"].items()},
            "note": "quality_and_tokens calls usage/season text and colour/sleeve/"
                    "neck/pattern image; costweights classifies usage and season as "
                    "image and the other six as text. Both tables are reported.",
        },
        "request_count_sources": {k: src for k, (_c, src) in counts.items()},
        "per_conjunct_requests": {k: c for k, (c, _s) in counts.items()},
        "tables": tables,
        "reproduction_check_vs_quality_and_tokens": repro,
        "wall_seconds": round(time.perf_counter() - t_start, 1),
    }
    save("part3_request_level_dollars_ecomm_q13", payload)
    return payload


CAVEATS = [
    "Allocation is a scheduling policy: it cannot change the answer. Every "
    "Farsight run here asserts its answer equals run_offline's on a fresh engine "
    "of the same data (the `exact` columns), so the comparison is purely about "
    "how many cells each schedule buys.",
    "All counts come from the harnesses' deterministic gold-label oracles. No "
    "model server and no GPU was used, so these are structural call counts, not "
    "an accuracy or quality claim about any model.",
    "RateRank and RateRankPerCost are exploratory allocators, not the paper's "
    "Equation 1. Both observe only probe sizes and their own past allocations; "
    "neither reads labels, ground truth, or a cost model beyond "
    "VirtualAttribute.cost.",
    "The PRICE dollars and LATENCY seconds in part 2 are recomputed as "
    "(per-attribute cells) x (per-cell weight); they are arithmetic over the "
    "measured cell counts, not the wall-clock or invoice of a real model run.",
    "The per-cell weights are inherited unchanged from "
    "results/studies/costweights.json and carry that file's stated assumptions: "
    "an assumed 10 s audio clip (the SemBench snapshot ships audio paths only), "
    "image latency measured on llava-v1.6-mistral-7b over ScienceQA images (not "
    "SemBench images), text latency 43.9 ms measured on Qwen2.5-3B, and public "
    "list prices that were not re-fetched in that run.",
    "Part 3 inherits quality_and_tokens.json's four stated modelling assumptions "
    "(20 question tokens per conjunct, 2 answer tokens per request, the dataset "
    "mean text length charged to every request that reads text, one low-detail "
    "image per request that reads the image) and its stated price lists. It "
    "prices requests; it does not measure them.",
    "The two files on record disagree about which of Q13's eight conjuncts are "
    "image questions, so part 3 reports both splits and says which table uses "
    "which. Part 2's PRICE/LATENCY weights use the costweights.json split "
    "throughout.",
    "iPDB's 3,220 and Palimpzest's 3,369 / 6,509 are those systems' own measured "
    "numbers as recorded by the earlier experiments; they were not re-run here.",
    "Wall-clock is from this machine with DuckDB pinned to 4 threads while other "
    "jobs may have been running, so it is indicative, not a benchmark.",
]

FILES = [
    "experiments/studies/alloc_followup.py (runs parts 1-3, writes the JSON)",
    "results/studies/alloc_followup.json",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="1,2,3")
    args = ap.parse_args()
    t0 = time.perf_counter()
    wall = {}
    for p in args.parts.split(","):
        p = p.strip()
        t = time.perf_counter()
        {"1": part1, "2": part2, "3": part3}[p]()
        wall[f"part{p}"] = round(time.perf_counter() - t, 1)
    doc = load_json(OUT)
    prev = {k: v for k, v in doc.get("wall_seconds", {}).items() if k.startswith("part")}
    doc["wall_seconds"] = {**prev, **wall}
    doc["wall_seconds"]["total_measured_parts"] = round(
        sum(v for k, v in doc["wall_seconds"].items() if k.startswith("part")), 1)
    doc["caveats"] = CAVEATS
    doc["files"] = FILES
    with open(OUT, "w") as f:
        json.dump(doc, f, indent=1)
    print(f"\ndone: {wall}", flush=True)


if __name__ == "__main__":
    main()
