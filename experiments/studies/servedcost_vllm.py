"""servedcost_vllm: the ``servedcost`` measurement rerun against a REAL vLLM
server.

servedcost.py measures the same configurations against an in-process endpoint.
Its requests, tokens and dollars do not depend on the endpoint, but its latencies
do, so the paper's latencies come from this script. It starts no server.

Everything measured here is imported from experiments/studies/servedcost.py
(CountingLLM, LockedCounter, run_naive_seq, run_naive_batched, fresh_db,
lat_stats, snap/delta, run_lotus) and experiments/studies/servedcost_costs.py
(the price cards), so the two runs differ only in the endpoint.

Configurations:
    Offline           reference oracle, shared cache across the three queries
    Naive    seq      workers=1, strictly one request at a time
    Naive    batched  16-thread client
    Farsight seq      B=64, seed 7, workers=1
    Farsight batched  B=64, seed 7, workers=16
    Farsight batched, ORACLE CACHE SHARED WITH OFFLINE (the paper's protocol:
                      real_data.py shares ONE LLMEnrichment across strategies so
                      every strategy reads one committed value per cell)
    LOTUS             the real lotus-ai package, its own default client

Run (server already up, nothing started here):
    .venv/bin/python experiments/studies/servedcost_vllm.py \
        --base-url http://localhost:8001/v1
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from farsight import run_farsight, run_offline  # noqa: E402
from farsight.llm_enrichment import wait_for_server  # noqa: E402
from experiments.real_data import all_queries, build_schema  # noqa: E402
from experiments.real_dataset import load_real_data  # noqa: E402
from experiments.studies.servedcost import (BATCH, MODEL, SEED, WORKERS,  # noqa: E402
                                             CountingLLM, LockedCounter, delta,
                                             fresh_db, lat_stats, run_lotus,
                                             run_naive_batched, run_naive_seq, snap)
from experiments.studies.servedcost_costs import CARDS, money  # noqa: E402

CODE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(CODE_DIR, "results", "studies")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8001/v1")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--n-reviews", type=int, default=1500)
    ap.add_argument("--category", default="Magazine_Subscriptions")
    ap.add_argument("--skip-lotus", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N reviews")
    args = ap.parse_args()

    t_start = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    json_path = os.path.join(
        OUT_DIR, "servedcost_vllm_smoke.json" if args.limit else "servedcost_vllm.json")

    reviews, products = load_real_data(category=args.category, n_reviews=args.n_reviews)
    if args.limit:
        reviews = reviews[:args.limit]
    print(f"dataset: {len(reviews)} reviews / {len(products)} products", flush=True)

    base_url = args.base_url
    if not wait_for_server(base_url, args.model, timeout=1500):
        raise RuntimeError(f"model server not reachable at {base_url}")
    print(f"endpoint up at {base_url} (started elsewhere; not managed here)", flush=True)

    doc = {
        "experiment": "servedcost_vllm",
        "dataset": f"Amazon-Reviews-2023/{args.category}",
        "n_reviews": len(reviews), "n_products": len(products),
        "model": args.model, "temperature": 0.0, "max_tokens_enrichment": 4,
        "batch_size": BATCH, "seed": SEED, "workers_batched": WORKERS,
        "endpoint": {
            "kind": "real vLLM OpenAI-compatible server (started outside this script)",
            "base_url": base_url,
            "vllm_version": "0.8.5",
            "served_model": "Qwen/Qwen2.5-3B-Instruct",
            "server_flags_from_its_own_log": (
                "max_model_len=4096, enforce_eager=True, enable_prefix_caching=False, "
                "seed=0, gpu_memory_utilization=0.85, port=8001"),
            "note": ("this script starts and kills nothing; it waits for /v1/models "
                     "and a completion to answer"),
        },
        "runs": [],
    }

    def flush():
        doc["wall_clock_s_so_far"] = round(time.time() - t_start, 1)
        with open(json_path, "w") as f:
            json.dump(doc, f, indent=2)

    def add(strategy, client, query_name, res, d, wall, exact, extra=None):
        pt, ct = d["prompt_tokens"], d["completion_tokens"]
        row = {
            "strategy": strategy, "client": client, "query": query_name,
            "cells_materialized": res.enrich_count,
            "requests": d["requests"], "prompt_tokens": pt, "completion_tokens": ct,
            "total_tokens": pt + ct,
            "usd_by_card": {c["name"]: money(pt, ct, c) for c in CARDS},
            "iterations": res.iterations, "answer_rows": len(res.answer),
            "exact_vs_offline": exact, "wall_s": round(wall, 3),
            "probe_s": round(res.probe_time, 3), "fetch_s": round(res.fetch_time, 3),
            "model_s": round(res.model_time, 3),
            "writeback_s": round(res.writeback_time, 3),
            "final_s": round(res.final_time, 3), "enrich_s": round(res.enrich_time, 3),
            "other_s": round(wall - res.probe_time - res.fetch_time - res.model_time
                             - res.writeback_time - res.final_time, 3),
            "latency": lat_stats(d["latencies"]),
        }
        if d["requests"]:
            row["effective_per_call_ms"] = round(1000 * res.model_time / d["requests"], 2)
            row["tokens_per_request"] = round((pt + ct) / d["requests"], 2)
        if extra:
            row.update(extra)
        doc["runs"].append(row)
        flush()
        print(f"  -> {strategy}/{client}/{query_name}: cells={row['cells_materialized']} "
              f"req={row['requests']} tok={row['total_tokens']} wall={row['wall_s']}s "
              f"lat={row['latency'].get('mean_ms')} exact={exact}", flush=True)
        return row

    queries = all_queries()

    # ---- warm up so the first timed call is not a cold kernel ---- #
    warm_counter = LockedCounter()
    warm = CountingLLM(counter=warm_counter, base_url=base_url, model=args.model)
    wschema = build_schema(warm)
    for r in reviews[:8]:
        wschema.relation("REVIEWS").virtual[0].enrich(dict(r))
    doc["warmup"] = {"requests": warm.requests, "latency": lat_stats(warm.latencies)}
    print(f"warmup: {warm.requests} calls, {doc['warmup']['latency']}", flush=True)

    # ---------------- Offline reference (shared oracle cache) ---------------- #
    off_counter = LockedCounter()
    off_backend = CountingLLM(counter=off_counter, base_url=base_url, model=args.model)
    off_schema = build_schema(off_backend)
    offline_answers = {}
    for q in queries:
        s = snap(off_backend)
        engine = fresh_db(off_schema, reviews, products)
        t0 = time.perf_counter()
        res = run_offline(engine, q, off_schema, off_counter)
        wall = time.perf_counter() - t0
        engine.close()
        offline_answers[q.name] = res.answer
        add("Offline", "sequential", q.name, res, delta(off_backend, s), wall, True,
            extra={"cold_cache": s[0] == 0,
                   "note": ("the three Offline runs share one oracle cache, so only the "
                            "first pays model calls; Offline's per-query served cost is "
                            "the cold row")})
    oracle = dict(off_backend.cache)
    doc["offline_oracle_requests"] = off_backend.requests
    print(f"offline oracle: {off_backend.requests} model calls", flush=True)

    def label_agreement(backend):
        both = [k for k in backend.cache if k in oracle]
        same = sum(1 for k in both if backend.cache[k] == oracle[k])
        return {"cells_compared": len(both), "cells_agreeing": same,
                "agreement": round(same / len(both), 4) if both else None}

    farsight_exact = {}

    # ---------------- fresh-cache configurations ---------------- #
    for client in ("sequential", "batched16"):
        for q in queries:
            for strategy in ("Naive", "Farsight"):
                counter = LockedCounter()
                backend = CountingLLM(counter=counter, base_url=base_url,
                                      model=args.model)
                schema = build_schema(backend)
                engine = fresh_db(schema, reviews, products)
                t0 = time.perf_counter()
                if strategy == "Naive" and client == "sequential":
                    res = run_naive_seq(engine, q, schema, counter)
                elif strategy == "Naive":
                    res = run_naive_batched(engine, q, schema, counter, workers=WORKERS)
                else:
                    res = run_farsight(engine, q, schema, counter, batch_size=BATCH,
                                       seed=SEED,
                                       workers=1 if client == "sequential" else WORKERS)
                wall = time.perf_counter() - t0
                engine.close()
                exact = res.answer == offline_answers[q.name]
                add(strategy, client, q.name, res, delta(backend, (0, 0, 0, 0)), wall,
                    exact, extra={"cache": "fresh (this configuration pays its own calls)",
                                  "label_agreement_vs_oracle": label_agreement(backend)})
                if strategy == "Farsight":
                    farsight_exact[f"fresh-cache/{client}/{q.name}"] = exact

    # ---------------- Farsight batched, cache SHARED with Offline ------------ #
    shared_rows = []
    for q in queries:
        s = snap(off_backend)
        off_counter.reset()
        engine = fresh_db(off_schema, reviews, products)
        t0 = time.perf_counter()
        res = run_farsight(engine, q, off_schema, off_counter, batch_size=BATCH,
                           seed=SEED, workers=WORKERS)
        wall = time.perf_counter() - t0
        engine.close()
        exact = res.answer == offline_answers[q.name]
        row = add("Farsight", "batched16-shared-oracle", q.name, res,
                  delta(off_backend, s), wall, exact,
                  extra={"cache": "SHARED with the Offline run (the paper's protocol)",
                         "note": ("requests are 0 because Offline already committed a "
                                  "value for every cell; the served COST of this "
                                  "configuration is cells_materialized, and the point "
                                  "of the row is the exactness result, not a latency"),
                         "label_agreement_vs_oracle": label_agreement(off_backend)})
        shared_rows.append(row)
        farsight_exact[f"shared-oracle/batched16/{q.name}"] = exact

    doc["exactness_assertion"] = {
        "claim": ("every Farsight run's answer equals run_offline's on a fresh engine "
                  "of the same data"),
        "per_run": farsight_exact,
        "all_exact": all(farsight_exact.values()),
        "fresh_cache_all_exact": all(v for k, v in farsight_exact.items()
                                     if k.startswith("fresh-cache/")),
        "shared_oracle_all_exact": all(v for k, v in farsight_exact.items()
                                       if k.startswith("shared-oracle/")),
    }
    flush()

    # ---------------- LOTUS ---------------- #
    if not args.skip_lotus:
        try:
            doc["lotus"] = run_lotus(reviews, products, base_url, flush, doc)
        except Exception as e:
            doc["lotus"] = {"error": repr(e)}
            print("LOTUS failed:", repr(e), flush=True)
        flush()

    # ---------------- derived: price cards, comparisons, totals -------------- #
    doc["price_cards"] = CARDS
    doc["price_note"] = (
        "Dollars are a conversion of measured tokens, not a measurement: "
        "usd = prompt_tokens/1e6 * input_per_1m + completion_tokens/1e6 * "
        "output_per_1m. The run itself used a locally served model and cost $0.")
    for v in doc.get("lotus", {}).get("queries", {}).values():
        v["usd_by_card"] = {c["name"]: money(v["prompt_tokens"], v["completion_tokens"], c)
                            for c in CARDS}

    by = {(r["strategy"], r["client"], r["query"]): r for r in doc["runs"]}
    qnames = [q.name for q in queries]
    cmp_out = {}
    for q in qnames:
        e = {}
        for client in ("sequential", "batched16"):
            nai, far = by.get(("Naive", client, q)), by.get(("Farsight", client, q))
            if not (nai and far):
                continue
            e[client] = {
                "naive_requests": nai["requests"], "farsight_requests": far["requests"],
                "request_ratio_naive_over_farsight": (
                    round(nai["requests"] / far["requests"], 2) if far["requests"] else None),
                "naive_total_tokens": nai["total_tokens"],
                "farsight_total_tokens": far["total_tokens"],
                "token_saving_pct": (
                    round(100 * (1 - far["total_tokens"] / nai["total_tokens"]), 1)
                    if nai["total_tokens"] else None),
                "naive_wall_s": nai["wall_s"], "farsight_wall_s": far["wall_s"],
                "wall_speedup_naive_over_farsight": (
                    round(nai["wall_s"] / far["wall_s"], 2) if far["wall_s"] else None),
            }
        for strategy in ("Naive", "Farsight"):
            a, b = by.get((strategy, "sequential", q)), by.get((strategy, "batched16", q))
            if a and b and b["wall_s"]:
                e[f"{strategy}_batching_speedup"] = round(a["wall_s"] / b["wall_s"], 2)
        lot = doc.get("lotus", {}).get("queries", {}).get(q)
        if lot:
            e["lotus_requests"] = lot["lm_calls"]
            e["lotus_total_tokens"] = lot["total_tokens"]
            e["lotus_wall_s"] = lot["wall_s"]
            fb = by.get(("Farsight", "batched16", q))
            if fb and fb["total_tokens"]:
                e["lotus_over_farsight_tokens"] = round(
                    lot["total_tokens"] / fb["total_tokens"], 2)
        cmp_out[q] = e
    doc["comparisons"] = cmp_out

    totals = {}
    for st, cl in (("Naive", "sequential"), ("Naive", "batched16"),
                   ("Farsight", "sequential"), ("Farsight", "batched16")):
        rows = [by[(st, cl, q)] for q in qnames if (st, cl, q) in by]
        if len(rows) != len(qnames):
            continue
        pt = sum(r["prompt_tokens"] for r in rows)
        ct = sum(r["completion_tokens"] for r in rows)
        totals[f"{st}/{cl}"] = {
            "queries": len(rows), "requests": sum(r["requests"] for r in rows),
            "prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct,
            "wall_s": round(sum(r["wall_s"] for r in rows), 3),
            "usd_by_card": {c["name"]: money(pt, ct, c) for c in CARDS}}
    lq = doc.get("lotus", {}).get("queries", {})
    if len(lq) == len(qnames):
        pt = sum(v["prompt_tokens"] for v in lq.values())
        ct = sum(v["completion_tokens"] for v in lq.values())
        totals["LOTUS/default"] = {
            "queries": len(lq), "requests": sum(v["lm_calls"] for v in lq.values()),
            "prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct,
            "wall_s": round(sum(v["wall_s"] for v in lq.values()), 3),
            "usd_by_card": {c["name"]: money(pt, ct, c) for c in CARDS}}
    doc["workload_totals"] = totals

    # ---------------- latency: old endpoint vs this one ---------------- #
    old_path = os.path.join(OUT_DIR, "servedcost.json")
    if os.path.exists(old_path):
        with open(old_path) as f:
            old = json.load(f)
        oby = {(r["strategy"], r["client"], r["query"]): r for r in old["runs"]}
        side = []
        for k, r in by.items():
            o = oby.get(k)
            side.append({
                "strategy": k[0], "client": k[1], "query": k[2],
                "new_endpoint": "vLLM 0.8.5 @ :8001",
                "new_mean_ms": r["latency"].get("mean_ms"),
                "new_p50_ms": r["latency"].get("p50_ms"),
                "new_p95_ms": r["latency"].get("p95_ms"),
                "new_effective_per_call_ms": r.get("effective_per_call_ms"),
                "new_writeback_s": r["writeback_s"],
                "old_endpoint": ("in-process transformers @ :8010" if o else None),
                "old_mean_ms": o["latency"].get("mean_ms") if o else None,
                "old_p50_ms": o["latency"].get("p50_ms") if o else None,
                "old_p95_ms": o["latency"].get("p95_ms") if o else None,
                "old_effective_per_call_ms": o.get("effective_per_call_ms") if o else None,
                "old_writeback_s": o["writeback_s"] if o else None,
            })
        doc["latency_old_vs_new"] = side
        doc["paper_reference_latency_ms"] = {
            "value": 43.9,
            "what": "the paper's stated mean per-call latency for the served model",
            "note": "quoted for orientation; not measured by this script",
        }

    doc["wall_clock_s"] = round(time.time() - t_start, 1)
    flush()
    print(f"wrote {json_path} in {doc['wall_clock_s']}s", flush=True)
    print(json.dumps(doc["exactness_assertion"], indent=2), flush=True)


if __name__ == "__main__":
    main()
