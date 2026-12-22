"""Post-process results/studies/servedcost.json: price cards and derived ratios.

Adds nothing measured. It converts the measured token counts to dollars under
several STATED public list prices (so the dollars are reproducible from
the token counts and any other rate can be applied), and computes the
Farsight-vs-Naive ratios. Everything is written back into the JSON.
"""

from __future__ import annotations

import json
import os
import sys

CODE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PATH = os.path.join(CODE_DIR, "results", "studies", "servedcost.json")

CARDS = [
    {
        "name": "together_llama3.2_3b_turbo",
        "provider": "Together AI",
        "model": "meta-llama/Llama-3.2-3B-Instruct-Turbo (serverless)",
        "input_per_1m": 0.06,
        "output_per_1m": 0.06,
        "as_of": "2026-05",
        "why": "closest public hosted price to the 3B-class model actually run",
    },
    {
        "name": "gpt-4o-mini",
        "provider": "OpenAI",
        "model": "gpt-4o-mini",
        "input_per_1m": 0.15,
        "output_per_1m": 0.60,
        "as_of": "2026-05",
        "why": "same card quality_and_tokens uses, "
               "so the dollars are comparable",
    },
    {
        "name": "gpt-4o",
        "provider": "OpenAI",
        "model": "gpt-4o",
        "input_per_1m": 2.50,
        "output_per_1m": 10.00,
        "as_of": "2026-05",
        "why": "frontier-price upper bound, also used by quality_and_tokens",
    },
]


def money(pt, ct, card):
    return round(pt / 1e6 * card["input_per_1m"] + ct / 1e6 * card["output_per_1m"], 6)


def main():
    with open(PATH) as f:
        doc = json.load(f)

    doc["price_cards"] = CARDS
    doc["price_note"] = (
        "Dollars are a conversion of measured tokens, not a measurement: "
        "usd = prompt_tokens/1e6 * input_per_1m + completion_tokens/1e6 * "
        "output_per_1m. The run itself used a locally served model and cost $0.")

    for r in doc.get("runs", []):
        r["usd_by_card"] = {c["name"]: money(r["prompt_tokens"],
                                             r["completion_tokens"], c)
                            for c in CARDS}
    for q in doc.get("lotus", {}).get("queries", {}).values():
        q["usd_by_card"] = {c["name"]: money(q["prompt_tokens"],
                                             q["completion_tokens"], c)
                            for c in CARDS}

    # ---- per-query comparison of the measured configurations ---- #
    by = {}
    for r in doc["runs"]:
        by[(r["strategy"], r["client"], r["query"])] = r

    queries = []
    for r in doc["runs"]:
        if r["query"] not in queries:
            queries.append(r["query"])

    cmp_out = {}
    for q in queries:
        e = {}
        for client in ("sequential", "batched16"):
            nai = by.get(("Naive", client, q))
            far = by.get(("Farsight", client, q))
            if not (nai and far):
                continue
            e[client] = {
                "naive_requests": nai["requests"],
                "farsight_requests": far["requests"],
                "request_ratio_naive_over_farsight": (
                    round(nai["requests"] / far["requests"], 2) if far["requests"] else None),
                "naive_total_tokens": nai["total_tokens"],
                "farsight_total_tokens": far["total_tokens"],
                "token_saving_pct": (round(100 * (1 - far["total_tokens"] / nai["total_tokens"]), 1)
                                     if nai["total_tokens"] else None),
                "naive_wall_s": nai["wall_s"],
                "farsight_wall_s": far["wall_s"],
                "wall_speedup_naive_over_farsight": (
                    round(nai["wall_s"] / far["wall_s"], 2) if far["wall_s"] else None),
            }
        # client-mode effect on the same strategy
        for strategy in ("Naive", "Farsight"):
            s_seq = by.get((strategy, "sequential", q))
            s_bat = by.get((strategy, "batched16", q))
            if s_seq and s_bat:
                e[f"{strategy}_batching_speedup"] = (
                    round(s_seq["wall_s"] / s_bat["wall_s"], 2) if s_bat["wall_s"] else None)
        lot = doc.get("lotus", {}).get("queries", {}).get(q)
        if lot:
            e["lotus_requests"] = lot["lm_calls"]
            e["lotus_total_tokens"] = lot["total_tokens"]
            e["lotus_wall_s"] = lot["wall_s"]
            far_b = by.get(("Farsight", "batched16", q))
            if far_b and far_b["total_tokens"]:
                e["lotus_over_farsight_tokens"] = round(
                    lot["total_tokens"] / far_b["total_tokens"], 2)
        cmp_out[q] = e
    doc["comparisons"] = cmp_out

    # ---- workload totals (the three queries run once each) ---- #
    totals = {}
    for key in [("Naive", "batched16"), ("Farsight", "sequential"),
                ("Farsight", "batched16")]:
        rows = [by[(key[0], key[1], q)] for q in queries if (key[0], key[1], q) in by]
        if len(rows) != len(queries):
            continue
        pt = sum(r["prompt_tokens"] for r in rows)
        ct = sum(r["completion_tokens"] for r in rows)
        totals[f"{key[0]}/{key[1]}"] = {
            "queries": len(rows),
            "requests": sum(r["requests"] for r in rows),
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": pt + ct,
            "wall_s": round(sum(r["wall_s"] for r in rows), 3),
            "usd_by_card": {c["name"]: money(pt, ct, c) for c in CARDS},
        }
    lq = doc.get("lotus", {}).get("queries", {})
    if len(lq) == len(queries):
        pt = sum(v["prompt_tokens"] for v in lq.values())
        ct = sum(v["completion_tokens"] for v in lq.values())
        totals["LOTUS/default"] = {
            "queries": len(lq),
            "requests": sum(v["lm_calls"] for v in lq.values()),
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": pt + ct,
            "wall_s": round(sum(v["wall_s"] for v in lq.values()), 3),
            "usd_by_card": {c["name"]: money(pt, ct, c) for c in CARDS},
        }
    doc["workload_totals"] = totals

    # ---- BioDEX quality, flattened ---- #
    bd = doc.get("biodex", {})
    if bd:
        flat = []
        for row in bd.get("biodex_results", {}).get("rows", []):
            flat.append({
                "method": row.get("method"),
                "calls": row.get("calls"),
                "precision": row.get("precision"),
                "recall": row.get("recall"),
                "f1": row.get("f1"),
                "exact": row.get("exact"),
                "wall_s": row.get("wall_s"),
                "note": row.get("note"),
            })
        lot = bd.get("biodex_lotus_results", {})
        flat.append({
            "method": "LOTUS sem_join (top-K=%s candidate filter)" % lot.get("K"),
            "calls": lot.get("lotus_llm_calls"),
            "precision": None, "recall": None, "f1": None,
            "exact": None,
            "wall_s": lot.get("lotus_filter_s"),
            "note": "results/biodex_lotus_results.json records calls and filter "
                    "time only; it carries no precision/recall/F1 fields",
        })
        doc["biodex_quality_table"] = {
            "n_papers": bd.get("biodex_results", {}).get("n_papers"),
            "n_labels": bd.get("biodex_results", {}).get("n_labels"),
            "model": bd.get("biodex_results", {}).get("model"),
            "rows": flat,
            "note": "read from results/biodex_results.json and "
                    "results/biodex_lotus_results.json; BioDEX was NOT rerun",
        }

    with open(PATH, "w") as f:
        json.dump(doc, f, indent=2)
    print(f"updated {PATH}")
    print(json.dumps(doc.get("workload_totals", {}), indent=2))


if __name__ == "__main__":
    sys.exit(main())
