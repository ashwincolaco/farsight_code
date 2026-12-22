"""Cost under per-attribute weights (Table 5).

SemBench medical Q5 (B=256, seed 0) and e-commerce Q13 (B=64, seed 7), the
harnesses of experiments/studies/alloc_followup.py. Per run, cells per
attribute are priced with the per-cell weights of
results/studies/costweights.json (PRICE in USD, LATENCY in sequential
seconds; read by alloc_followup.weight_tables, applied by alloc_followup.costed,
the same arithmetic costweights.py used). Runs:

  rate_rank            run_farsight's default (unit costs: VirtualAttribute.cost = 1)
  proportional         allocate_budget, unit costs 
  rate_rank_per_cost   farsight.allocate.RateRankPerCostAllocator with
                       VirtualAttribute.cost set to the UNIT / PRICE / LATENCY weight
  proportional         allocate_budget with the PRICE / LATENCY weight as cost

Every answer is asserted equal to run_offline's on a fresh engine. The rival
rows (Naive, pipeline, Palimpzest, LOTUS) are copied from costweights.json as
measured there, and the Farsight row of costweights.json is re-priced from its
own per-attribute counts as a check that the arithmetic reproduces it.

Q13 is also priced per request with the model of alloc_followup.py part 3
(quality_and_tokens.json's assumptions), for the new per-conjunct counts.

Run:  .venv/bin/python experiments/paper/costweights.py
Out:  results/paper/costweights.json
"""

from __future__ import annotations

import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from farsight import Engine, EnrichmentCounter, run_farsight, run_offline  # noqa: E402
from farsight.allocate import RateRankPerCostAllocator, allocate_budget  # noqa: E402
from farsight.database import create_schema, load_rows  # noqa: E402
from experiments.studies.alloc_followup import (  # noqa: E402
    QT_JSON, cost_model, cost_settings, costed, dollars, weight_tables, with_costs)

OUT = os.path.join(ROOT, "results", "paper", "costweights.json")
CW = os.path.join(ROOT, "results", "studies", "costweights.json")


def medical():
    from experiments.sembench_medical import build, load_patients, q5
    rows, gold_audio, gold_xray = load_patients()
    counter = EnrichmentCounter()
    schema, text_real = build(counter, gold_audio, gold_xray)

    def make_engine(s):
        e = Engine()
        create_schema(e, s, text_real=text_real)
        load_rows(e, s.relation("PATIENTS"), rows)
        return e
    return make_engine, q5(), schema, counter, 256, 0, lambda k: k


def ecomm_q13():
    from experiments import sembench_ecomm as ec
    rows, gold, domains = ec.load_gold()
    spec = next(s for s in ec.specs(domains) if s["qid"] == "Q13")
    counter = EnrichmentCounter()
    schema = ec.build_schema(counter, gold, domains, spec["rel_fields"])

    def make_engine(s):
        e = Engine()
        create_schema(e, s)
        for rel in s.relations:
            load_rows(e, rel, rows)
        return e
    return (make_engine, spec["query"], schema, counter, ec.BATCH_SIZE, ec.SEED,
            lambda k: k.split(".", 1)[1])


def priced(per_attr, weights):
    c = costed(per_attr, weights)
    mod = {}
    for k, n in per_attr.items():
        m = weights[k]["modality"]
        mod[m] = mod.get(m, 0) + n
    return {"cells_by_modality": mod, "usd_PRICE": c["usd_PRICE"],
            "seconds_LATENCY": c["seconds_LATENCY"],
            "minutes_LATENCY": c["seconds_LATENCY"] / 60.0}


def run_query(qkey, build, weights, cw):
    make_engine, q, base, counter, B, seed, key_to_attr = build()
    t0 = time.perf_counter()
    e = make_engine(base)
    counter.reset()
    off = run_offline(e, q, base, counter)
    e.close()
    settings = cost_settings(weights, {k: key_to_attr(k) for k in weights})

    def one(label, schema, allocator, cost_setting):
        e = make_engine(schema)
        counter.reset()
        r = run_farsight(e, q, schema, counter, batch_size=B, seed=seed, allocator=allocator)
        e.close()
        exact = r.answer == off.answer
        assert exact, f"{qkey}/{label}: Farsight answer != Offline"
        rec = {"allocator": label, "cost_setting": cost_setting, "cells": r.enrich_count,
               "per_attr": dict(r.counts), "iterations": r.iterations,
               "exact_vs_offline": exact, **priced(dict(r.counts), weights)}
        print(f"  {qkey} {label:22s} [{cost_setting:7s}] cells={r.enrich_count:6d} "
              f"iters={r.iterations:4d} ${rec['usd_PRICE']:.3f} "
              f"{rec['minutes_LATENCY']:.1f} min", flush=True)
        return rec

    runs = [one("rate_rank (default)", base, None, "UNIT"),
            one("proportional", base, allocate_budget, "UNIT")]
    for sname in ("UNIT", "PRICE", "LATENCY"):
        runs.append(one("rate_rank_per_cost", with_costs(base, settings[sname]),
                        RateRankPerCostAllocator(), sname))
    for sname in ("PRICE", "LATENCY"):
        runs.append(one("proportional", with_costs(base, settings[sname]),
                        allocate_budget, sname))
    assert runs[2]["per_attr"] == runs[0]["per_attr"], "per-cost under UNIT != rate rank"

    sysrows = {}
    for name, s in cw["queries"][qkey]["systems"].items():
        sysrows[name] = {"cells": s["total_calls"], "per_attr": s["per_attr"],
                         "usd_PRICE": s["total_usd"], "seconds_LATENCY": s["total_seconds"],
                         "source": s["source"]}
    far_old = cw["queries"][qkey]["systems"]["Farsight"]
    repro = priced(far_old["per_attr"], weights)
    return {
        "query": qkey, "batch_size": B, "seed": seed,
        "offline": {"cells": off.enrich_count, "answer_rows": len(off.answer)},
        "per_cell_weights": weights,
        "runs": runs,
        "rows_on_file_costweights_json": sysrows,
        "reprice_check_of_costweights_farsight_row": {
            "on_file_usd": far_old["total_usd"], "recomputed_usd": repro["usd_PRICE"],
            "on_file_seconds": far_old["total_seconds"],
            "recomputed_seconds": repro["seconds_LATENCY"],
            "match": (abs(far_old["total_usd"] - repro["usd_PRICE"]) < 1e-9
                      and abs(far_old["total_seconds"] - repro["seconds_LATENCY"]) < 1e-6)},
        "wall_s": round(time.perf_counter() - t0, 1),
    }


def request_level_q13(runs):
    """alloc_followup.py part 3's request-level model, for the new Q13 counts."""
    with open(QT_JSON) as f:
        qt = json.load(f)["parts"]["2_ecomm_q13_tokens_and_dollars"]
    with open(CW) as f:
        cw = json.load(f)
    n_products = qt["text_measurement"]["n_products"]
    mean_text = qt["text_measurement"]["mean_text_tokens"]
    prices = {m: qt["scenarios"]["primary"][m]["price"] for m in ("gpt-4o-mini", "gpt-4o")}

    def as_modality(d):
        return {k: {"reads_text": v == "text", "reads_image": v == "image"} for k, v in d.items()}

    splits = {"quality_and_tokens_primary": as_modality(qt["assumptions"]["modality_primary"]),
              "costweights_classification": as_modality(
                  {k.split(".", 1)[1]: v for k, v in
                   cw["queries"]["ecomm_q13"]["attribute_modalities"].items()})}
    counts = {"Palimpzest_cascade": qt["request_counts"]["Palimpzest_cascade"]["per_conjunct"]}
    for r in runs:
        counts[f"Farsight {r['allocator']} [{r['cost_setting']}]"] = {
            k.split(".", 1)[1]: v for k, v in r["per_attr"].items()}
    tables = {}
    for sname, modality in splits.items():
        per_model = {}
        for mname, price in prices.items():
            img = price["image_tokens_low_detail"]
            systems = {"LOTUS_fused": cost_model(None, mean_text, img, modality,
                                                 fused=(n_products, 8))}
            for k, c in counts.items():
                systems[k] = cost_model(c, mean_text, img, modality)
            for v in systems.values():
                v["dollars"] = dollars(v, price)
            per_model[mname] = {k: v["dollars"] for k, v in systems.items()}
        tables[sname] = per_model
    return {"method": "experiments/studies/alloc_followup.py part 3 (cost_model, dollars), "
                      "unchanged; inputs from results/studies/quality_and_tokens.json",
            "dollars": tables}


def main():
    t0 = time.perf_counter()
    with open(CW) as f:
        cw = json.load(f)
    _cw, w = weight_tables()
    out = {"prototype": "sorted probe sampling, batched write-back, rate rank default",
           "weights_source": "results/studies/costweights.json (via "
                             "experiments/studies/alloc_followup.py weight_tables)"}
    out["medical_q5"] = run_query("medical_q5", medical, w["medical_q5"], cw)
    out["ecomm_q13"] = run_query("ecomm_q13", ecomm_q13, w["ecomm_q13"], cw)
    out["ecomm_q13_request_level"] = request_level_q13(out["ecomm_q13"]["runs"])
    out["wall_s"] = round(time.perf_counter() - t0, 1)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {OUT} ({out['wall_s']}s)")


if __name__ == "__main__":
    main()
