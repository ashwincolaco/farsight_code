"""servedcost: requests, tokens, dollars and the end-to-end time split for the
served-model rows.

Dataset: the Amazon Reviews slice of ``experiments/real_data.py`` (1,500 reviews,
628 products, cached in results/real_data_Magazine_Subscriptions_1500.json) and
its three queries (selection, join, HAVING). Schema, queries and thresholds are
imported from that harness, not re-implemented.

Configurations, each with a FRESH LLM cache so each pays its own model calls:

    Offline           reference oracle (shared cache across the three queries;
                      only the first query pays the 1,500 model calls)
    Naive   seq       every referenced cell, one request at a time
    Naive   batched   same cells, 16-thread client
    Farsight seq      B=64, seed 7, workers=1
    Farsight batched  B=64, seed 7, workers=16
    LOTUS             the real lotus-ai package, its own default client

Recorded per configuration: distinct model calls (requests), prompt and
completion tokens (from the response's ``usage``), the wall-clock split into
probe / fetch / model / write-back / final, iterations, exactness against
Offline, and per-call latency (mean, p50, p95 for sequential; effective
= model_time / requests for batched).

This script serves the model itself, from an OpenAI-compatible endpoint inside
the process (servedcost_server.py), so it needs no model server. Requests and
tokens are what a hosted endpoint would bill; latencies are this endpoint's. The
latencies the paper reports come from servedcost_vllm.py, which runs the same
configurations against vLLM.

Run:
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python experiments/studies/servedcost.py
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from farsight import Engine, EnrichmentCounter, run_farsight, run_offline  # noqa: E402
from farsight.database import create_schema, fetch_row, load_rows, null_pks, write_back  # noqa: E402
from farsight.llm_enrichment import LLMEnrichment  # noqa: E402
from farsight.strategies import Result, _check_domain, _enrich_cell_timed, _run_final  # noqa: E402
from experiments.real_data import TEXT_REAL, all_queries, build_schema  # noqa: E402
from experiments.real_dataset import load_real_data  # noqa: E402
from experiments.studies.servedcost_server import LocalEndpoint  # noqa: E402

CODE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(CODE_DIR, "results", "studies")
MODEL = "Qwen/Qwen2.5-3B-Instruct"
PORT = 8010
BATCH = 64
SEED = 7
WORKERS = 16

# Public list price used to convert tokens to dollars. Stated, not measured.
PRICE = {
    "provider": "Together AI",
    "model": "meta-llama/Llama-3.2-3B-Instruct-Turbo (serverless)",
    "usd_per_1m_input": 0.06,
    "usd_per_1m_output": 0.06,
    "as_of": "2026-05",
    "note": ("List price for a comparable hosted 3B-class instruct model. "
             "Treat the rate as a stated, replaceable constant: every token "
             "count is reported, so any other rate can be applied as "
             "usd = prompt_tokens/1e6*R_in + completion_tokens/1e6*R_out."),
}


# --------------------------------------------------------------------------- #
# Token-counting wrapper around the existing LLM enrichment backend
# --------------------------------------------------------------------------- #

class CountingLLM(LLMEnrichment):
    """LLMEnrichment that also accumulates requests and usage tokens.

    Overrides only ``_complete``: same request (model, temperature, max_tokens,
    system+user messages), same return value, same ``latencies`` append. It adds
    the response's ``usage`` fields and a lock so the 16-thread client can share
    one backend."""

    def __post_init__(self):
        super().__post_init__()
        self._lock = threading.Lock()
        self.requests = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def _complete(self, system: str, user: str) -> str:
        t0 = time.perf_counter()
        resp = self._client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
        )
        dt = time.perf_counter() - t0
        u = getattr(resp, "usage", None)
        with self._lock:
            self.latencies.append(dt)
            self.requests += 1
            if u is not None:
                self.prompt_tokens += int(getattr(u, "prompt_tokens", 0) or 0)
                self.completion_tokens += int(getattr(u, "completion_tokens", 0) or 0)
        return (resp.choices[0].message.content or "").strip()


class LockedCounter(EnrichmentCounter):
    """EnrichmentCounter with a lock, so the 16-thread client cannot lose a count."""

    def __init__(self):
        super().__init__()
        self._lock = threading.Lock()

    def record(self, attr: str) -> None:
        with self._lock:
            super().record(attr)


# --------------------------------------------------------------------------- #
# Naive variants (instrumented copies of farsight.strategies.run_naive)
# --------------------------------------------------------------------------- #

def run_naive_seq(engine, query, schema, counter):
    """run_naive with the fetch / model / write-back split kept.

    Identical cell set and order to ``farsight.strategies.run_naive``: same loop
    over ``query.referenced_virtual`` and ``null_pks``, and ``_enrich_cell_timed``
    is the function ``run_naive``'s ``_enrich_cell`` wraps (it only drops the
    timings)."""
    counter.reset()
    tf = tm = tw = 0.0
    for attr in query.referenced_virtual(schema):
        rel = schema.relation(attr.relation)
        for pk in null_pks(engine, rel, attr.name):
            _, (a, b, c) = _enrich_cell_timed(engine, rel, attr, pk, counter)
            tf += a
            tm += b
            tw += c
    answer, t_final = _run_final(engine, query, schema)
    return Result("Naive", answer, counter.total, dict(counter.counts),
                  iterations=1, enrich_time=tf + tm + tw, final_time=t_final,
                  fetch_time=tf, model_time=tm, writeback_time=tw)


def run_naive_batched(engine, query, schema, counter, workers=WORKERS):
    """Naive with a batched client: the same cells, enrichment functions run
    concurrently (mirrors ``run_farsight``'s ``workers > 1`` path: fetch
    sequential on the single connection, f_A concurrent, write-back sequential)."""
    counter.reset()
    tf = tm = tw = 0.0
    for attr in query.referenced_virtual(schema):
        rel = schema.relation(attr.relation)
        pks = null_pks(engine, rel, attr.name)
        t0 = time.perf_counter()
        rows = [(pk, fetch_row(engine, rel, pk)) for pk in pks]
        tf += time.perf_counter() - t0
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as ex:
            values = list(ex.map(lambda pr: attr.enrich(pr[1]), rows))
        tm += time.perf_counter() - t0
        t0 = time.perf_counter()
        for (pk, _row), value in zip(rows, values):
            _check_domain(attr, value)
            write_back(engine, rel, attr.name, pk, value)
        tw += time.perf_counter() - t0
    answer, t_final = _run_final(engine, query, schema)
    return Result("Naive", answer, counter.total, dict(counter.counts),
                  iterations=1, enrich_time=tf + tm + tw, final_time=t_final,
                  fetch_time=tf, model_time=tm, writeback_time=tw)


# --------------------------------------------------------------------------- #
# Harness plumbing
# --------------------------------------------------------------------------- #

def fresh_db(schema, reviews, products):
    engine = Engine(None)
    create_schema(engine, schema, text_real=TEXT_REAL)
    load_rows(engine, schema.relation("REVIEWS"), reviews)
    load_rows(engine, schema.relation("PRODUCTS"), products)
    return engine


def lat_stats(lats):
    if not lats:
        return {"n": 0}
    s = sorted(lats)
    return {
        "n": len(s),
        "mean_ms": round(1000 * statistics.fmean(s), 2),
        "p50_ms": round(1000 * s[len(s) // 2], 2),
        "p95_ms": round(1000 * s[min(len(s) - 1, int(0.95 * len(s)))], 2),
    }


def usd(prompt_tokens, completion_tokens):
    return round(prompt_tokens / 1e6 * PRICE["usd_per_1m_input"]
                 + completion_tokens / 1e6 * PRICE["usd_per_1m_output"], 6)


def snap(backend):
    """Snapshot a backend's counters so a run can report its OWN deltas."""
    return (backend.requests, backend.prompt_tokens, backend.completion_tokens,
            len(backend.latencies))


def delta(backend, s):
    return {
        "requests": backend.requests - s[0],
        "prompt_tokens": backend.prompt_tokens - s[1],
        "completion_tokens": backend.completion_tokens - s[2],
        "latencies": backend.latencies[s[3]:],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-reviews", type=int, default=1500)
    ap.add_argument("--category", default="Magazine_Subscriptions")
    ap.add_argument("--skip-lotus", action="store_true")
    ap.add_argument("--limit", type=int, default=0,
                    help="smoke test: keep only the first N reviews")
    args = ap.parse_args()

    t_start = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    json_path = os.path.join(OUT_DIR,
                             "servedcost_smoke.json" if args.limit else "servedcost.json")

    reviews, products = load_real_data(category=args.category,
                                       n_reviews=args.n_reviews)
    if args.limit:
        reviews = reviews[:args.limit]
    print(f"dataset: {len(reviews)} reviews / {len(products)} products", flush=True)

    ep = LocalEndpoint(MODEL, PORT)
    base_url = ep.base_url
    print(f"endpoint up at {base_url}", flush=True)

    doc = {
        "experiment": "servedcost",
        "dataset": f"Amazon-Reviews-2023/{args.category}",
        "n_reviews": len(reviews),
        "n_products": len(products),
        "model": MODEL,
        "temperature": 0.0,
        "max_tokens_enrichment": 4,
        "batch_size": BATCH,
        "seed": SEED,
        "workers_batched": WORKERS,
        "endpoint": {
            "kind": "in-process OpenAI-compatible HTTP server over transformers",
            "base_url": base_url,
            "device": "cuda",
            "decoding": "greedy (do_sample=False)",
            "micro_batch_window_s": 0.008,
            "micro_batch_max": 32,
        },
        "price": PRICE,
        "scope_reductions": [
            "Naive with the sequential client was measured on the selection query "
            "only (it enriches all 1,500 cells with query-independent prompts, so "
            "the other two queries would repeat the same 1,500 sequential model "
            "calls); Naive with the batched client was measured on all three.",
            "The three Offline reference runs share one oracle cache, so only the "
            "first pays the 1,500 model calls.",
        ],
        "runs": [],
    }

    def flush():
        doc["wall_clock_s_so_far"] = round(time.time() - t_start, 1)
        with open(json_path, "w") as f:
            json.dump(doc, f, indent=2)

    def add(strategy, client, query_name, res, d, wall, exact, extra=None):
        pt, ct = d["prompt_tokens"], d["completion_tokens"]
        row = {
            "strategy": strategy,
            "client": client,
            "query": query_name,
            "cells_materialized": res.enrich_count,
            "requests": d["requests"],
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": pt + ct,
            "usd": usd(pt, ct),
            "iterations": res.iterations,
            "answer_rows": len(res.answer),
            "exact_vs_offline": exact,
            "wall_s": round(wall, 3),
            "probe_s": round(res.probe_time, 3),
            "fetch_s": round(res.fetch_time, 3),
            "model_s": round(res.model_time, 3),
            "writeback_s": round(res.writeback_time, 3),
            "final_s": round(res.final_time, 3),
            "enrich_s": round(res.enrich_time, 3),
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
              f"req={row['requests']} tok={row['total_tokens']} "
              f"wall={row['wall_s']}s exact={exact}", flush=True)
        return row

    queries = all_queries()

    # ---- warm up the endpoint so the first timed call is not a cold kernel ----
    warm_counter = LockedCounter()
    warm = CountingLLM(counter=warm_counter, base_url=base_url, model=MODEL)
    wschema = build_schema(warm)
    wrel = wschema.relation("REVIEWS")
    for r in reviews[:8]:
        wrel.virtual[0].enrich(dict(r))
    print(f"warmup done ({warm.requests} calls, "
          f"{lat_stats(warm.latencies)['mean_ms']} ms mean)", flush=True)

    # ---------------- Offline reference (shared oracle cache) ---------------- #
    off_counter = LockedCounter()
    off_backend = CountingLLM(counter=off_counter, base_url=base_url, model=MODEL)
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
        cold = s[0] == 0
        add("Offline", "sequential", q.name, res, delta(off_backend, s), wall, True,
            extra={"cold_cache": cold,
                   "note": ("the three Offline runs share one oracle cache, so only "
                            "the first pays model calls; the other two are cache "
                            "hits (0 new requests). Offline's per-query served cost "
                            "is the cold row: it enriches the same 1,500 cells with "
                            "query-independent prompts.")})
    oracle = dict(off_backend.cache)
    print(f"offline oracle: {off_backend.requests} model calls", flush=True)

    def label_agreement(backend):
        both = [k for k in backend.cache if k in oracle]
        same = sum(1 for k in both if backend.cache[k] == oracle[k])
        return {"cells_compared": len(both), "cells_agreeing": same}

    farsight_exact = {}

    # ---------------- sequential client, then batched (16 threads) -------- #
    for client in ("sequential", "batched16"):
        for qi, q in enumerate(queries):
            for strategy in ("Naive", "Farsight"):
                if (strategy == "Naive" and client == "sequential" and qi > 0
                        and not args.limit):
                    continue  # scope reduction, see doc["scope_reductions"]
                counter = LockedCounter()
                backend = CountingLLM(counter=counter, base_url=base_url, model=MODEL)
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
                add(strategy, client, q.name, res, delta(backend, (0, 0, 0, 0)),
                    wall, exact,
                    extra={"label_agreement_vs_oracle": label_agreement(backend)})
                if strategy == "Farsight":
                    farsight_exact[f"{client}/{q.name}"] = exact

    doc["exactness_assertion"] = {
        "claim": "every Farsight run's answer equals run_offline's on a fresh "
                 "engine of the same data",
        "per_run": farsight_exact,
        "all_exact": all(farsight_exact.values()),
    }
    flush()

    doc["server_batch_sizes_observed"] = {
        "n_batches": len(ep.batch_sizes),
        "mean": round(statistics.fmean(ep.batch_sizes), 2) if ep.batch_sizes else 0,
        "max": max(ep.batch_sizes) if ep.batch_sizes else 0,
    }
    flush()

    # ---------------- LOTUS ---------------- #
    if not args.skip_lotus:
        try:
            doc["lotus"] = run_lotus(reviews, products, base_url, flush, doc)
        except Exception as e:  # record the failure, do not invent numbers
            doc["lotus"] = {"error": repr(e)}
            print("LOTUS failed:", repr(e), flush=True)
        flush()

    # ---------------- BioDEX quality (read, not rerun) ---------------- #
    doc["biodex"] = read_biodex()
    doc["wall_clock_s"] = round(time.time() - t_start, 1)
    flush()
    print(f"wrote {json_path} in {doc['wall_clock_s']}s", flush=True)
    assert doc["exactness_assertion"]["all_exact"], (
        "a Farsight run disagreed with Offline: "
        f"{doc['exactness_assertion']['per_run']}")


# --------------------------------------------------------------------------- #
# LOTUS on the same three queries, its own default client
# --------------------------------------------------------------------------- #

def run_lotus(reviews, products, base_url, flush=lambda: None, doc=None):
    import pandas as pd

    from experiments.lotus_baseline import LANGEX, CallCounter, configure_lotus
    from experiments.real_data import (HAVING_MIN_COMPLAINTS, POPULAR_THRESHOLD,
                                       RATING_THRESHOLD)

    class TokenCounter(CallCounter):
        """CallCounter (experiments/lotus_baseline.py) plus usage tokens: the same
        ``_process_uncached_messages`` wrapper, now also summing each response's
        ``usage``."""

        def __init__(self):
            super().__init__()
            self.prompt_tokens = 0
            self.completion_tokens = 0

        def wrap(self, lm):
            orig = lm._process_uncached_messages

            def counting(uncached_data, *a, **k):
                try:
                    self.calls += len(uncached_data)
                except Exception:
                    self.calls += 1
                resps = orig(uncached_data, *a, **k)
                for r in resps:
                    u = getattr(r, "usage", None)
                    if u is None:
                        continue
                    self.prompt_tokens += int(getattr(u, "prompt_tokens", 0) or 0)
                    self.completion_tokens += int(getattr(u, "completion_tokens", 0) or 0)
                return resps

            lm._process_uncached_messages = counting
            return lm

    _lotus, lm = configure_lotus(base_url, MODEL)
    counter = TokenCounter()
    counter.wrap(lm)

    rev_df = pd.DataFrame(reviews)
    prod_df = pd.DataFrame(products)
    out = {"langex": LANGEX, "max_batch_size": lm.max_batch_size,
           "max_tokens": lm.max_tokens, "queries": {}}
    if doc is not None:
        doc["lotus"] = out          # flush partial LOTUS results as they land

    def one(name, fn):
        counter.calls = 0
        counter.prompt_tokens = 0
        counter.completion_tokens = 0
        t0 = time.perf_counter()
        n_rows, scanned = fn()
        wall = time.perf_counter() - t0
        out["queries"][name] = {
            "lm_calls": counter.calls,
            "scanned_after_real_filter": scanned,
            "answer_rows": n_rows,
            "prompt_tokens": counter.prompt_tokens,
            "completion_tokens": counter.completion_tokens,
            "total_tokens": counter.prompt_tokens + counter.completion_tokens,
            "usd": usd(counter.prompt_tokens, counter.completion_tokens),
            "wall_s": round(wall, 3),
            "effective_per_call_ms": (round(1000 * wall / counter.calls, 2)
                                      if counter.calls else None),
        }
        print(f"  -> LOTUS/{name}: calls={counter.calls} "
              f"tok={out['queries'][name]['total_tokens']} wall={round(wall,3)}s",
              flush=True)
        flush()

    def selection():
        sel_in = rev_df[rev_df["rating_real"] <= RATING_THRESHOLD]
        sel_out = sel_in.sem_filter(LANGEX)
        return int(len(sel_out)), int(len(sel_in))

    def join():
        prod_pop = prod_df[prod_df["num_ratings_real"] >= POPULAR_THRESHOLD]
        joined = rev_df.merge(prod_pop[["product_id"]], on="product_id", how="inner")
        join_out = joined.sem_filter(LANGEX)
        return int(len(join_out)), int(len(joined))

    def having():
        # LOTUS has no HAVING-aware pruning: the semantic predicate must be
        # evaluated on every review before the group counts exist.
        filt = rev_df.sem_filter(LANGEX)
        grp = filt.groupby("product_id").size()
        keep = grp[grp >= HAVING_MIN_COMPLAINTS]
        return int(len(keep)), int(len(rev_df))

    one("selection_low_rated_complaints", selection)
    one("join_complaints_on_popular", join)
    one("having_products_2plus_complaints", having)
    return out


def read_biodex():
    """BioDEX precision / recall / F1 per method, read from the existing results."""
    out = {"source_files": ["results/biodex_results.json",
                            "results/biodex_lotus_results.json"]}
    with open(os.path.join(CODE_DIR, "results", "biodex_results.json")) as f:
        out["biodex_results"] = json.load(f)
    with open(os.path.join(CODE_DIR, "results", "biodex_lotus_results.json")) as f:
        out["biodex_lotus_results"] = json.load(f)
    return out


if __name__ == "__main__":
    main()
