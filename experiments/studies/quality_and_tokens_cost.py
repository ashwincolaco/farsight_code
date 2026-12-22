"""quality_and_tokens, part 2: request-level tokens/dollars
for SemBench e-commerce Q13.

The paper charges Q13 in cells. This script builds a request-level estimate from
measured quantities (product text length, per-system request counts already
recorded by the harnesses) plus four stated modelling assumptions (question
length, answer length, per-conjunct modality, price list).

No model is called. DuckDB is pinned to 4 threads.
"""

from __future__ import annotations

import html
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

import duckdb

CODE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SF_DIR = os.path.join(os.path.dirname(CODE_DIR), "sembench", "files", "ecomm", "data", "sf_4000")
PARQUET = os.path.join(SF_DIR, "styles_details.parquet")
IMAGE_MAP = os.path.join(SF_DIR, "image_mapping.parquet")
ECOMM_RESULTS = os.path.join(CODE_DIR, "results", "sembench_ecomm_results.json")
PZ_RESULTS = os.path.join(CODE_DIR, "results", "palimpzest_baseline.json")
OUT = os.path.join(CODE_DIR, "results", "studies", "_qt_cost.json")

QUESTION_TOKENS = 20      # stated assumption: one 20-token question per conjunct
ANSWER_TOKENS = 2         # stated assumption: a 2-token answer per request

# Per-conjunct modality. Basis (recorded in the JSON):
#  - SemBench's own single-modality queries over this table: q1 (article type and
#    brand) is modalities=["text"], q2 (sports shoes that are yellow and silver)
#    is modalities=["image"], q5/q6 are the same category question from text and
#    from image respectively.
#  - Q13's toml is modalities=["image","text"]; the fused LOTUS/Palimpzest
#    dialects pass image + productDisplayName + productDescriptors to one filter.
#  - Catalogue fields (gender, usage, article type, season) are stated in the
#    product title/description; garment appearance (colour, sleeve length, neck
#    shape, pattern) is what the image shows.  Text-coverage measurements for all
#    eight are recorded under "text_coverage" as evidence, and the two extreme
#    alternatives are reported as sensitivities.
CONJUNCTS = {
    "gender":          {"reads_text": True,  "reads_image": False},
    "usage":           {"reads_text": True,  "reads_image": False},
    "article_type":    {"reads_text": True,  "reads_image": False},
    "season":          {"reads_text": True,  "reads_image": False},
    "base_colour":     {"reads_text": False, "reads_image": True},
    "sleeve_short":    {"reads_text": False, "reads_image": True},
    "neck_round":      {"reads_text": False, "reads_image": True},
    "pattern_striped": {"reads_text": False, "reads_image": True},
}

PZ_FILTER_TO_CONJUNCT = {
    "filter: The product is for men.": "gender",
    "filter: The product is for sports usage.": "usage",
    "filter: The product is a t-shirt.": "article_type",
    "filter: The product's base colour is blue or black.": "base_colour",
    "filter: The product has short sleeves.": "sleeve_short",
    "filter: The product has a round neck.": "neck_round",
    "filter: The product has a striped pattern.": "pattern_striped",
    "filter: The product is not for the winter season.": "season",
}

# Stated price lists (assumption, not a measurement): public OpenAI API list
# prices as of 2026-05. Re-price with one multiplication.
PRICES = {
    "gpt-4o-mini": {"input_per_1m": 0.15, "output_per_1m": 0.60,
                    "image_tokens_low_detail": 2833,
                    "note": "gpt-4o-mini bills a low-detail image at its 2,833-token "
                            "base (the 85-token gpt-4o base scaled by 33.33)"},
    "gpt-4o": {"input_per_1m": 2.50, "output_per_1m": 10.00,
               "image_tokens_low_detail": 85,
               "note": "gpt-4o bills a low-detail image at 85 tokens"},
}


def strip_html(s: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s))).strip()


def descriptor_text(d) -> str:
    if not d:
        return ""
    out = []
    for v in d.values():
        if isinstance(v, dict) and v.get("value"):
            out.append(str(v["value"]))
    return " ".join(out)


def measure_text():
    con = duckdb.connect()
    con.execute("SET threads TO 4")
    cur = con.execute(f"""
        SELECT id, productDisplayName, productDescriptors, gender, usage, season,
               baseColour, articleType.typeName AS article_type,
               COALESCE('Short Sleeves' IN articleAttributes['Sleeve Length'], false) AS sleeve_short,
               COALESCE('Round Neck' IN articleAttributes['Neck'], false) AS neck_round,
               COALESCE('Striped' IN articleAttributes['Pattern'], false) AS pattern_striped
        FROM read_parquet('{PARQUET}')""")
    names = [d[0] for d in cur.description]
    rows = [dict(zip(names, r)) for r in cur.fetchall()]
    n_images = con.execute(
        f"SELECT count(distinct id) FROM read_parquet('{IMAGE_MAP}')").fetchone()[0]
    con.close()

    prompt_text, raw_text = [], []
    for r in rows:
        title = r["productDisplayName"] or ""
        desc = strip_html(descriptor_text(r["productDescriptors"]))
        prompt_text.append(f"{title} {desc}".strip())
        raw_text.append(f"{title} {r['productDescriptors']}")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    enc = tok(prompt_text, add_special_tokens=False)["input_ids"]
    lens = [len(x) for x in enc]
    enc_raw = tok(raw_text, add_special_tokens=False)["input_ids"]
    lens_raw = [len(x) for x in enc_raw]
    chars4 = [len(t) / 4.0 for t in prompt_text]

    lower = [t.lower() for t in prompt_text]
    titles = [(r["productDisplayName"] or "").lower() for r in rows]

    def frac(pred):
        return round(sum(1 for i in range(len(rows)) if pred(i)) / len(rows), 4)

    coverage = {
        "gender": {"value_in_title": frac(lambda i: (rows[i]["gender"] or "").lower() in titles[i]),
                   "value_in_title_and_description": frac(lambda i: (rows[i]["gender"] or "").lower() in lower[i])},
        "usage": {"value_in_title": frac(lambda i: (rows[i]["usage"] or "").lower() in titles[i]),
                  "value_in_title_and_description": frac(lambda i: (rows[i]["usage"] or "").lower() in lower[i])},
        "article_type": {"value_in_title": frac(lambda i: (rows[i]["article_type"] or "").lower().rstrip("s") in titles[i]),
                         "value_in_title_and_description": frac(lambda i: (rows[i]["article_type"] or "").lower().rstrip("s") in lower[i])},
        "season": {"value_in_title": frac(lambda i: (rows[i]["season"] or "").lower() in titles[i]),
                   "value_in_title_and_description": frac(lambda i: (rows[i]["season"] or "").lower() in lower[i])},
        "base_colour": {"value_in_title": frac(lambda i: (rows[i]["baseColour"] or "").lower() in titles[i]),
                        "value_in_title_and_description": frac(lambda i: (rows[i]["baseColour"] or "").lower() in lower[i])},
        "sleeve_short": {"positives": sum(1 for r in rows if r["sleeve_short"]),
                         "positives_stated_in_text": round(sum(1 for i in range(len(rows)) if rows[i]["sleeve_short"] and "short sleeve" in lower[i]) / max(1, sum(1 for r in rows if r["sleeve_short"])), 4)},
        "neck_round": {"positives": sum(1 for r in rows if r["neck_round"]),
                       "positives_stated_in_text": round(sum(1 for i in range(len(rows)) if rows[i]["neck_round"] and "round neck" in lower[i]) / max(1, sum(1 for r in rows if r["neck_round"])), 4)},
        "pattern_striped": {"positives": sum(1 for r in rows if r["pattern_striped"]),
                            "positives_stated_in_text": round(sum(1 for i in range(len(rows)) if rows[i]["pattern_striped"] and "strip" in lower[i]) / max(1, sum(1 for r in rows if r["pattern_striped"])), 4)},
    }

    return {
        "n_products": len(rows),
        "n_products_with_image": int(n_images),
        "tokenizer": "bert-base-uncased (transformers AutoTokenizer, local cache), "
                     "add_special_tokens=False",
        "text_fields": "productDisplayName + productDescriptors values, HTML stripped "
                       "(the fields the SemBench LOTUS/Palimpzest Q13 dialects pass)",
        "mean_text_tokens": round(sum(lens) / len(lens), 2),
        "median_text_tokens": sorted(lens)[len(lens) // 2],
        "p90_text_tokens": sorted(lens)[int(0.9 * len(lens))],
        "mean_text_tokens_raw_struct": round(sum(lens_raw) / len(lens_raw), 2),
        "mean_text_tokens_4chars_rule": round(sum(chars4) / len(chars4), 2),
        "text_coverage": coverage,
    }, lens


def load_counts():
    with open(ECOMM_RESULTS) as f:
        ecomm = json.load(f)
    q13 = next(q for q in ecomm["queries"] if q["qid"] == "Q13")
    farsight = {k.split(".", 1)[1]: v for k, v in q13["farsight_per_attr"].items()}
    with open(PZ_RESULTS) as f:
        pz = json.load(f)
    pzq = pz["queries"]["sembench_ecomm_q13"]
    pz_counts = {}
    for opname, stats in pzq["measured"]["by_operator"].items():
        pz_counts[PZ_FILTER_TO_CONJUNCT[opname]] = stats["requests"]
    return q13, farsight, pzq, pz_counts


def cost_model(requests_by_conjunct, text_tok, img_tok, modality, fused=None):
    """Return input tokens, output tokens, requests. ``fused`` (LOTUS) is
    (n_requests, n_questions): one request carries image + text + all questions."""
    if fused is not None:
        n, nq = fused
        inp = n * (img_tok + text_tok + nq * QUESTION_TOKENS)
        return {"requests": n, "input_tokens": int(round(inp)), "output_tokens": n * ANSWER_TOKENS,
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


def main():
    t0 = time.perf_counter()
    text, _ = measure_text()
    q13, farsight_counts, pzq, pz_counts = load_counts()
    n_products = text["n_products"]
    mean_text = text["mean_text_tokens"]
    print(f"[ecomm] products={n_products} images={text['n_products_with_image']} "
          f"mean_text_tokens={mean_text}")
    print(f"[counts] farsight={sum(farsight_counts.values())} "
          f"palimpzest={sum(pz_counts.values())} lotus_cells={q13['calls']['offline']}")

    assert sum(farsight_counts.values()) == q13["calls"]["farsight"] == 6009
    assert sum(pz_counts.values()) == pzq["measured"]["stub_requests"] == 6509
    assert q13["calls"]["offline"] == 31952 == 8 * n_products

    all_both = {k: {"reads_text": True, "reads_image": True} for k in CONJUNCTS}
    all_text = {k: {"reads_text": True, "reads_image": False} for k in CONJUNCTS}

    scenarios = {}
    for sname, modality, nq_lotus in [
        ("primary", CONJUNCTS, 8),
        ("every_request_carries_image_and_text", all_both, 8),
        ("no_images_text_only", all_text, 8),
    ]:
        img_present = any(m["reads_image"] for m in modality.values())
        per_model = {}
        for mname, price in PRICES.items():
            img_tok = price["image_tokens_low_detail"]
            lotus = cost_model(None, mean_text,
                               img_tok if img_present else 0, modality,
                               fused=(n_products, nq_lotus))
            fs = cost_model(farsight_counts, mean_text, img_tok, modality)
            pz = cost_model(pz_counts, mean_text, img_tok, modality)
            systems = {"LOTUS_fused": lotus, "Farsight": fs, "Palimpzest_cascade": pz}
            for s in systems.values():
                s["dollars"] = dollars(s, price)
                s["total_tokens"] = s["input_tokens"] + s["output_tokens"]
            cheapest = min(systems, key=lambda k: systems[k]["dollars"])
            per_model[mname] = {
                "price": price, "systems": systems, "cheapest": cheapest,
                "ratio_vs_farsight": {
                    k: round(v["dollars"] / systems["Farsight"]["dollars"], 3)
                    for k, v in systems.items()},
            }
        scenarios[sname] = per_model

    # LOTUS variant: the fused prompt really asks ONE question, not eight.
    lotus_one_q = {}
    for mname, price in PRICES.items():
        e = cost_model(None, mean_text, price["image_tokens_low_detail"],
                       CONJUNCTS, fused=(n_products, 1))
        e["dollars"] = dollars(e, price)
        e["total_tokens"] = e["input_tokens"] + e["output_tokens"]
        lotus_one_q[mname] = e

    out = {
        "query": "SemBench e-commerce Q13 (eight-conjunct filter), sf_4000, "
                 f"{n_products:,} products",
        "text_measurement": text,
        "request_counts": {
            "LOTUS_fused": {"total": n_products,
                            "source": "one fused sem_filter per product "
                                      "(SemBench lotus/q13.py); the paper charges it "
                                      "8 x 3,994 = 31,952 cells",
                            "cells_charged_in_paper": q13["calls"]["offline"]},
            "Farsight": {"total": sum(farsight_counts.values()),
                         "per_conjunct": farsight_counts,
                         "source": "results/sembench_ecomm_results.json, Q13 "
                                   "farsight_per_attr"},
            "Palimpzest_cascade": {"total": sum(pz_counts.values()),
                                   "per_conjunct": pz_counts,
                                   "source": "results/palimpzest_baseline.json, "
                                             "sembench_ecomm_q13 measured.by_operator"},
        },
        "assumptions": {
            "question_tokens_per_conjunct": QUESTION_TOKENS,
            "answer_tokens_per_request": ANSWER_TOKENS,
            "image_detail": "low detail, one image per request that reads the image",
            "per_request_text": "the dataset mean text length is charged to every "
                                "request that reads text (per-request product "
                                "identities are not recorded, only counts)",
            "modality_primary": {k: ("image" if v["reads_image"] else "text")
                                 for k, v in CONJUNCTS.items()},
            "prices": "stated public list prices, NOT re-fetched in this run "
                      "(the WebFetch tool errored); see PRICES in the script",
        },
        "scenarios": scenarios,
        "lotus_single_question_variant": lotus_one_q,
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    for sname, per_model in scenarios.items():
        for mname, blk in per_model.items():
            s = blk["systems"]
            print(f"[{sname}/{mname}] LOTUS ${s['LOTUS_fused']['dollars']:.3f}  "
                  f"Farsight ${s['Farsight']['dollars']:.3f}  "
                  f"PZ ${s['Palimpzest_cascade']['dollars']:.3f}  "
                  f"cheapest={blk['cheapest']}")
    print(f"wrote {OUT}  ({out['wall_seconds']}s)")


if __name__ == "__main__":
    main()
