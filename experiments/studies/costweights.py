"""Cost under per-attribute weights.

Under per-attribute cost weights, what do the mixed-modality SemBench queries
cost per system, in estimated dollars and in wall-clock?

Queries
  medical Q5   : audio attribute (lung sound) AND x-ray image attribute
  ecomm Q13    : eight conjuncts, classified here as image- or text-derived
  wildlife Q5  : gold SQL reads BOTH ImageData and AudioData (image OR audio)

Cell counts
  Farsight / OperatorPipeline / Naive / Offline : rerun of the paper harnesses
    (experiments/sembench_medical.py, sembench_ecomm.py, sembench_animals.py);
    per-attribute counts come from Result.counts.
  Palimpzest : results/palimpzest_baseline.json (measured by_operator counts).
  LOTUS      : results/sembench_lotus_results.json where the row exists.

Weight sets
  PRICE   : OpenAI published API prices, gpt-4o-mini + gpt-4o-mini-transcribe,
            fetched from https://developers.openai.com/api/docs/pricing on
            2026-09-11 (see PRICE_LIST below).
  LATENCY : text 43.9 ms (paper's measured mean, results/real_results.json);
            image 264.1 ms (measured here, experiments/studies/
            costweights_imglat.py, llava-1.6-mistral-7b);
            audio by a stated assumption.

Run:  .venv/bin/python experiments/studies/costweights.py
"""

from __future__ import annotations

import html
import json
import os
import re
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import duckdb

from farsight import Engine, EnrichmentCounter, run_farsight, run_naive, run_offline
from farsight.strategies import run_operator_pipeline
from farsight.database import create_schema, load_rows
from farsight.schema import Relation, Schema, VirtualAttribute
from farsight.allocate import allocate_budget

import experiments.sembench_medical as med
import experiments.sembench_ecomm as ec
import experiments.sembench_animals as an
from experiments.ipdb_alloc_followup import allocate_selective_first

RESULTS = os.path.join(ROOT, "results")
OUT_DIR = os.path.join(RESULTS, "studies")
IMGLAT = os.path.join(OUT_DIR, "costweights_imglat.json")

ECOMM_PARQUET = ec.PARQUET

# --------------------------------------------------------------------------- #
# 1. Weight sets
# --------------------------------------------------------------------------- #

PRICE_LIST = {
    "source_url": "https://developers.openai.com/api/docs/pricing",
    "fetched_utc_date": "2026-09-11",
    "text_model": "gpt-4o-mini",
    "text_input_usd_per_1m_tokens": 0.15,
    "text_output_usd_per_1m_tokens": 0.60,
    "image_rule_source": "https://developers.openai.com/api/docs/guides/"
                         "images-vision#tile-based-image-tokenization",
    "image_detail": "low",
    "image_base_tokens_gpt4o_mini": 2833,
    "image_note": "with detail=low an image costs only the model's base tokens, "
                  "regardless of dimensions; gpt-4o-mini base tokens = 2833, "
                  "billed at the text input rate",
    "audio_model": "gpt-4o-mini-transcribe",
    "audio_usd_per_minute": 0.003,
}

OUTPUT_TOKENS_PER_CALL = 1      # a single yes/no (or one label) token
ASSUMED_AUDIO_SECONDS = 10.0    # see AUDIO_ASSUMPTION
AUDIO_ASSUMPTION = (
    "The SemBench snapshot ships only "
    "audio PATHS (medical/data/audio_lung_data.csv, animals/data/sf_200/"
    "audio_data.csv), no .wav files, so clip duration cannot be measured. We "
    "assume 10.0 s per clip for both the medical lung sounds and the wildlife "
    "clips. PRICE scales linearly in this number and a sensitivity at 5 / 10 / "
    "30 s is reported in the JSON.")
AUDIO_REALTIME_FACTOR = 10.0    # see AUDIO_LATENCY_ASSUMPTION
AUDIO_LATENCY_ASSUMPTION = (
    "No audio model was run. We assume an audio cell costs transcription at "
    "10x realtime (clip_seconds / 10) followed by one text call at the paper's "
    "measured 43.9 ms, i.e. 10.0/10 + 0.0439 = 1.0439 s per cell at the "
    "assumed 10 s clip. Stated assumption, not a measurement.")

TEXT_LATENCY_S = 0.0439         # results/real_results.json, mean over 1500 calls
TEXT_LATENCY_SOURCE = (
    "results/real_results.json: mean_call_latency_s = 0.0439 over 1500 timed "
    "sequential Qwen/Qwen2.5-3B-Instruct calls at temperature 0 against the "
    "local vLLM server; the same 43.9 ms the paper's Table 3 block cites.")

# Per-attribute natural-language questions. For medical and ecomm these are the
# exact filter strings the measured Palimpzest programs used (they appear
# verbatim in results/palimpzest_baseline.json -> measured.by_operator), so the
# instruction-token count is the one the measured baseline actually paid for.
QUESTIONS = {
    # medical Q5
    "audio_abnormal": "The patient's lung sound recording is abnormal (shows "
                      "crackles, wheezes, or another abnormality).",
    "xray_abnormal": "The patient's chest X-ray is abnormal (shows a finding "
                     "other than normal).",
    # ecomm Q13
    "PRODUCTS.gender": "The product is for men.",
    "PRODUCTS.usage": "The product is for sports usage.",
    "PRODUCTS.article_type": "The product is a t-shirt.",
    "PRODUCTS.base_colour": "The product's base colour is blue or black.",
    "PRODUCTS.sleeve_short": "The product has short sleeves.",
    "PRODUCTS.neck_round": "The product has a round neck.",
    "PRODUCTS.pattern_striped": "The product has a striped pattern.",
    "PRODUCTS.season": "The product is not for the winter season.",
    # wildlife Q5 (no Palimpzest/LOTUS row exists; questions mirror the harness)
    "has_elephant": "Does this camera-trap image contain an elephant?",
    "is_elephant": "Is the animal heard in this audio clip an elephant?",
}

LOTUS_Q13_PROMPT = (
    "You will receive a description of what a customer is looking for together "
    "with an image and a textual description of the product. Determine if they "
    "both match. I am looking for a running shirt for men with a round neck and "
    "short sleeves, preferably in blue or black, but not bright colors like "
    "white. Also definitely not green. It should be suitable for outdoor "
    "running in warm weather. If the t-shirt is not green, it should at least "
    "feature a striped design.")


def _enc():
    import tiktoken
    return tiktoken.get_encoding("o200k_base")   # gpt-4o-mini / gpt-4o encoding


ENC = _enc()


def ntok(s: str) -> int:
    return len(ENC.encode(s))


def cell_price_usd(instr_tokens: int, payload_tokens: int, audio_seconds: float) -> float:
    p = PRICE_LIST
    inp = (instr_tokens + payload_tokens) * p["text_input_usd_per_1m_tokens"] / 1e6
    out = OUTPUT_TOKENS_PER_CALL * p["text_output_usd_per_1m_tokens"] / 1e6
    aud = audio_seconds / 60.0 * p["audio_usd_per_minute"]
    return inp + out + aud


def cell_latency_s(modalities: set, audio_seconds: float, image_latency_s: float) -> float:
    if "audio" in modalities:
        return audio_seconds / AUDIO_REALTIME_FACTOR + TEXT_LATENCY_S
    if "image" in modalities:
        return image_latency_s
    return TEXT_LATENCY_S


# --------------------------------------------------------------------------- #
# 2. ecomm Q13: classify the eight conjuncts as image- or text-derived
# --------------------------------------------------------------------------- #

CAT_SYNONYMS = {
    "gender": {"Men": ["men", "mens", "men's", "male"],
               "Women": ["women", "womens", "women's", "female"],
               "Boys": ["boys", "boy"], "Girls": ["girls", "girl"],
               "Unisex": ["unisex"]},
}
BOOL_PHRASES = {
    "sleeve_short": ["short sleeve", "short sleeves", "half sleeve"],
    "neck_round": ["round neck", "round neckline", "ribbed neckline", "crew neck"],
    "pattern_striped": ["stripe", "striped", "stripes"],
}
TEXT_EVIDENCE_THRESHOLD = 0.5


def _wb(term):
    return re.compile(r"(?<![a-z])" + re.escape(term.lower()) + r"(?![a-z])")


def classify_q13_conjuncts():
    """Measured classification: for each conjunct's attribute, how often is the
    product's own gold value stated verbatim in the product's TEXT fields
    (productDisplayName + productDescriptors.description.value, the exact text
    the SemBench lotus/bigquery Q13 dialects feed the model)? An attribute whose
    gold value is stated for a majority of products is text-derived; otherwise
    the only other modality SemBench supplies for this scenario is the product
    image, so it is image-derived."""
    con = duckdb.connect()
    q = f"""SELECT id, gender, usage, articleType.typeName AS article_type,
              baseColour AS base_colour, season,
              COALESCE('Short Sleeves' IN articleAttributes['Sleeve Length'], false) AS sleeve_short,
              COALESCE('Round Neck' IN articleAttributes['Neck'], false) AS neck_round,
              COALESCE('Striped' IN articleAttributes['Pattern'], false) AS pattern_striped,
              COALESCE(productDisplayName, '') AS pdn,
              COALESCE(productDescriptors.description.value, '') AS descr
            FROM read_parquet('{ECOMM_PARQUET}')"""
    rows = con.execute(q).df().to_dict("records")
    con.close()
    for r in rows:
        t = str(r["pdn"]) + " " + re.sub(r"<[^>]+>", " ", html.unescape(str(r["descr"])))
        r["_t"] = t.lower()

    text_tokens = [ntok(r["_t"]) for r in rows]
    out = {"n_products": len(rows),
           "text_fields": "productDisplayName + productDescriptors.description.value "
                          "(HTML tags stripped), lowercased",
           "mean_text_tokens_o200k": statistics.mean(text_tokens),
           "median_text_tokens_o200k": statistics.median(text_tokens),
           "mean_text_chars": statistics.mean(len(r["_t"]) for r in rows),
           "threshold": TEXT_EVIDENCE_THRESHOLD,
           "attributes": {}}

    for f in ("gender", "usage", "article_type", "base_colour", "season"):
        hit = tot = 0
        for r in rows:
            v = r[f]
            if v is None:
                continue
            tot += 1
            syn = CAT_SYNONYMS.get(f, {}).get(v)
            if syn is None:
                s = str(v).lower()
                syn = [s] + ([s.rstrip("s")] if s.endswith("s") else [])
                if s == "tshirts":
                    syn += ["t-shirt", "t shirt", "tshirt", "tee"]
            hit += any(_wb(t).search(r["_t"]) for t in syn)
        rate = hit / tot
        out["attributes"][f] = {
            "kind": "categorical", "n_scored": tot, "text_evidence_rate": rate,
            "rule": "product's own gold value (with the stated synonym list) "
                    "appears with word boundaries in the text fields",
            "modality": "text" if rate >= TEXT_EVIDENCE_THRESHOLD else "image"}

    for f, phr in BOOL_PHRASES.items():
        pos = [r for r in rows if r[f]]
        neg = [r for r in rows if not r[f]]
        hit = sum(any(p in r["_t"] for p in phr) for r in pos)
        fp = sum(any(p in r["_t"] for p in phr) for r in neg)
        rate = hit / len(pos)
        out["attributes"][f] = {
            "kind": "boolean", "n_positive": len(pos), "n_negative": len(neg),
            "text_evidence_rate": rate, "false_hit_rate_on_negatives": fp / len(neg),
            "phrases": phr,
            "rule": "among products whose gold flag is 1, the phrase appears in "
                    "the text fields",
            "modality": "text" if rate >= TEXT_EVIDENCE_THRESHOLD else "image"}
    return out


# --------------------------------------------------------------------------- #
# 3. Rerun the harnesses -> per-attribute cell counts
# --------------------------------------------------------------------------- #

def run_medical():
    t0 = time.time()
    rows, gold_audio, gold_xray = med.load_patients()
    counter = EnrichmentCounter()
    schema, text_real = med.build(counter, gold_audio, gold_xray)

    def make_engine():
        e = Engine()
        create_schema(e, schema, text_real=text_real)
        load_rows(e, schema.relation("PATIENTS"), rows)
        return e

    q = med.q5()

    def run(fn, **kw):
        e = make_engine(); counter.reset()
        r = fn(e, q, schema, counter, **kw) if kw else fn(e, q, schema, counter)
        e.close(); return r

    off = run(run_offline)
    nai = run(run_naive)
    op = run(run_operator_pipeline)
    far = run(run_farsight, batch_size=256, seed=0)
    exact = far.answer == off.answer
    assert exact, "medical Q5: Farsight != Offline"
    return {
        "harness": "experiments/sembench_medical.py (load_patients, build, q5)",
        "params": {"batch_size": 256, "seed": 0, "n_patients": len(rows),
                   "never_smokers": sum(1 for r in rows if r["smoking_history"] == "Never")},
        "farsight_equals_offline": bool(exact),
        "answer_rows": len(far.answer),
        "counts": {"Offline": dict(off.counts), "Naive": dict(nai.counts),
                   "OperatorPipeline": dict(op.counts), "Farsight": dict(far.counts)},
        "totals": {"Offline": off.enrich_count, "Naive": nai.enrich_count,
                   "OperatorPipeline": op.enrich_count, "Farsight": far.enrich_count},
        "farsight_iterations": far.iterations,
        "harness_wall_seconds": time.time() - t0,
    }


def run_ecomm_q13():
    t0 = time.time()
    rows, gold, domains = ec.load_gold()
    spec = next(s for s in ec.specs(domains) if s["qid"] == "Q13")
    counter = EnrichmentCounter()
    schema = ec.build_schema(counter, gold, domains, spec["rel_fields"])

    def make_engine():
        e = Engine()
        create_schema(e, schema)
        for rel in schema.relations:
            load_rows(e, rel, rows)
        return e

    def run(fn, **kw):
        e = make_engine(); counter.reset()
        r = fn(e, spec["query"], schema, counter, **kw) if kw else fn(e, spec["query"], schema, counter)
        e.close(); return r

    off = run(run_offline)
    nai = run(run_naive)
    op = run(run_operator_pipeline)
    far = run(run_farsight, batch_size=ec.BATCH_SIZE, seed=ec.SEED)
    exact = far.answer == off.answer
    assert exact, "ecomm Q13: Farsight != Offline"
    con = duckdb.connect(); gold_rows = con.execute(spec["gold"]).fetchall(); con.close()
    gold_ok = ec.canon(gold_rows) == ec.canon(off.answer)
    assert gold_ok, "ecomm Q13: offline != gold SQL"
    return {
        "harness": "experiments/sembench_ecomm.py (load_gold, specs, build_schema)",
        "params": {"batch_size": ec.BATCH_SIZE, "seed": ec.SEED,
                   "n_products": len(rows)},
        "farsight_equals_offline": bool(exact),
        "offline_equals_gold_sql": bool(gold_ok),
        "answer_rows": len(far.answer),
        "counts": {"Offline": dict(off.counts), "Naive": dict(nai.counts),
                   "OperatorPipeline": dict(op.counts), "Farsight": dict(far.counts)},
        "totals": {"Offline": off.enrich_count, "Naive": nai.enrich_count,
                   "OperatorPipeline": op.enrich_count, "Farsight": far.enrich_count},
        "farsight_iterations": far.iterations,
        "harness_wall_seconds": time.time() - t0,
    }


def run_wildlife_q5():
    t0 = time.time()
    img_rows, gold_species, aud_rows, gold_animal = an.load_data()
    counter = EnrichmentCounter()
    schema, text_real = an.build_schema(counter, gold_species, gold_animal)

    def make_engine():
        e = Engine()
        create_schema(e, schema, text_real=text_real)
        load_rows(e, schema.relation("IMAGEDATA"), img_rows)
        load_rows(e, schema.relation("AUDIODATA"), aud_rows)
        return e

    plan = [an.membership_q("img_elephant_cities", "IMAGEDATA", "has_elephant"),
            an.membership_q("aud_elephant_cities", "AUDIODATA", "is_elephant")]
    runs = an.run_plan(make_engine, schema, counter, plan)
    for off_r, far_r in zip(runs["offline"], runs["farsight"]):
        assert far_r.answer == off_r.answer, "wildlife Q5: subquery answers differ"
    ans = an.city_set(runs["farsight"][0].answer) | an.city_set(runs["farsight"][1].answer)
    ans_off = an.city_set(runs["offline"][0].answer) | an.city_set(runs["offline"][1].answer)
    assert ans == ans_off, "wildlife Q5: composed Farsight != composed Offline"

    con = duckdb.connect()
    con.execute(f"CREATE TABLE ImageData AS SELECT * FROM read_csv_auto('{an.IMG_CSV}')")
    con.execute(f"CREATE TABLE AudioData AS SELECT * FROM read_csv_auto('{an.AUD_CSV}')")
    with open(os.path.join(an.GOLD_SQL_DIR, "Q5.sql")) as f:
        gold_sql = f.read()
    gold_rows = frozenset(t[0] for t in con.execute(gold_sql).fetchall())
    con.close()
    assert ans == gold_rows, "wildlife Q5: answer != gold SQL"

    name = {"offline": "Offline", "naive": "Naive", "pipeline": "OperatorPipeline",
            "farsight": "Farsight"}
    counts = {name[s]: an.merged_counts(runs[s]) for s in runs}
    totals = {name[s]: an.totals(runs[s]) for s in runs}
    return {
        "harness": "experiments/sembench_animals.py (load_data, build_schema, "
                   "membership_q, run_plan, merged_counts)",
        "params": {"batch_size": an.BATCH_SIZE, "seed": an.SEED,
                   "n_images": len(img_rows), "n_audio": len(aud_rows)},
        "gold_sql": gold_sql.strip(),
        "farsight_equals_offline": True,
        "answer_cities": sorted(ans),
        "answer_equals_gold_sql": True,
        "counts": counts, "totals": totals,
        "farsight_iterations": sum(r.iterations for r in runs["farsight"]),
        "offline_note": "run_offline materializes every virtual cell of the "
                        "DECLARED schema (7 attributes over 200 images / 66 "
                        "clips = 998 cells), the paper's convention; Naive is "
                        "the query-scoped full-materialization number (266).",
        "harness_wall_seconds": time.time() - t0,
    }


# --------------------------------------------------------------------------- #
# 4. Cost model over call groups
# --------------------------------------------------------------------------- #

def cost_groups(groups, image_latency_s, audio_seconds=ASSUMED_AUDIO_SECONDS):
    """groups: [{label, n_calls, modalities:[...], instr, payload_text_tokens}]"""
    price = latency = 0.0
    rows = []
    for g in groups:
        mods = set(g["modalities"])
        payload = 0
        if "text" in mods:
            payload += g.get("payload_text_tokens", 0)
        if "image" in mods:
            payload += PRICE_LIST["image_base_tokens_gpt4o_mini"]
        a_s = audio_seconds if "audio" in mods else 0.0
        p = cell_price_usd(g["instr"], payload, a_s)
        l = cell_latency_s(mods, audio_seconds, image_latency_s)
        price += g["n_calls"] * p
        latency += g["n_calls"] * l
        rows.append({**g, "modalities": sorted(mods), "usd_per_call": p,
                     "seconds_per_call": l, "usd": g["n_calls"] * p,
                     "seconds": g["n_calls"] * l})
    return {"groups": rows, "total_calls": sum(g["n_calls"] for g in groups),
            "total_usd": price, "total_seconds": latency}


def make_groups(counts, modality_of, payload_text_tokens):
    out = []
    for attr, n in sorted(counts.items()):
        if n <= 0:
            continue
        mod = modality_of[attr]
        out.append({"label": attr, "n_calls": int(n), "modalities": [mod],
                    "instr": ntok(QUESTIONS[attr]),
                    "payload_text_tokens": payload_text_tokens})
    return out


# --------------------------------------------------------------------------- #
# 5. Palimpzest / LOTUS rows from the existing result files
# --------------------------------------------------------------------------- #

def pz_groups(query_key, question_to_attr, modality_of, payload_text_tokens):
    with open(os.path.join(RESULTS, "palimpzest_baseline.json")) as f:
        pz = json.load(f)
    q = pz["queries"][query_key]
    groups, mapping = [], {}
    for op, rec in q["measured"]["by_operator"].items():
        text = op.split("filter: ", 1)[1] if op.startswith("filter: ") else op
        attr = question_to_attr[text]
        mapping[attr] = rec["requests"]
        groups.append({"label": attr, "n_calls": rec["requests"],
                       "modalities": [modality_of[attr]],
                       "instr": ntok(QUESTIONS[attr]),
                       "payload_text_tokens": payload_text_tokens})
    return groups, mapping, q


def lotus_row(scenario, qid):
    with open(os.path.join(RESULTS, "sembench_lotus_results.json")) as f:
        lot = json.load(f)
    for r in lot["queries"]:
        if r["scenario"] == scenario and r["qid"] == qid:
            return r
    return None


# --------------------------------------------------------------------------- #
# 6. Cost-weighted allocation on medical Q5
# --------------------------------------------------------------------------- #

def medical_cost_weighted(weight_sets, image_latency_s):
    """Rerun Farsight on medical Q5 with VirtualAttribute.cost set to each
    weight set, for the proportional (Eq. 2) and selective-first allocators."""
    rows, gold_audio, gold_xray = med.load_patients()
    modality = {"audio_abnormal": "audio", "xray_abnormal": "image"}

    def build(costs):
        counter = EnrichmentCounter()
        audio = VirtualAttribute(
            "audio_abnormal", "PATIENTS",
            med.abnormal_oracle(counter, "audio_abnormal", gold_audio, med.AUDIO_NORMAL),
            cost=costs["audio_abnormal"], domain_min=0.0, domain_max=1.0)
        xray = VirtualAttribute(
            "xray_abnormal", "PATIENTS",
            med.abnormal_oracle(counter, "xray_abnormal", gold_xray, med.XRAY_NORMAL),
            cost=costs["xray_abnormal"], domain_min=0.0, domain_max=1.0)
        patients = Relation(
            "PATIENTS", "patient_id",
            ("patient_id", "age", "gender", "smoking_history", "did_family_have_cancer"),
            (audio, xray))
        schema = Schema((patients,))
        text_real = {("PATIENTS", "gender"), ("PATIENTS", "smoking_history")}
        return counter, schema, text_real

    def engine_for(schema, text_real):
        e = Engine()
        create_schema(e, schema, text_real=text_real)
        load_rows(e, schema.relation("PATIENTS"), rows)
        return e

    q = med.q5()
    counter0, schema0, tr0 = build({"audio_abnormal": 1.0, "xray_abnormal": 1.0})
    e = engine_for(schema0, tr0); counter0.reset()
    off = run_offline(e, q, schema0, counter0); e.close()

    out = []
    for wname, w in weight_sets.items():
        for aname, alloc in (("proportional (Eq. 2)", allocate_budget),
                             ("selective-first", allocate_selective_first)):
            counter, schema, tr = build(w["cost"])
            e = engine_for(schema, tr); counter.reset()
            t0 = time.time()
            far = run_farsight(e, q, schema, counter, batch_size=256, seed=0,
                               allocator=alloc)
            wall = time.time() - t0
            e.close()
            exact = far.answer == off.answer
            assert exact, f"medical Q5 [{wname}/{aname}]: Farsight != Offline"
            per_attr = dict(far.counts)
            costed = cost_groups(make_groups(per_attr, modality, 0), image_latency_s)
            out.append({
                "weight_set_used_as_cost": wname,
                "cost_values": w["cost"],
                "allocator": aname,
                "cells": far.enrich_count, "per_attr": per_attr,
                "iterations": far.iterations,
                "farsight_equals_offline": bool(exact),
                "answer_rows": len(far.answer),
                "usd_PRICE": costed["total_usd"],
                "seconds_LATENCY": costed["total_seconds"],
                "wall_seconds_harness": wall,
            })
    return out, {"Offline": off.enrich_count, "offline_answer_rows": len(off.answer)}


# --------------------------------------------------------------------------- #
# 7. Main
# --------------------------------------------------------------------------- #

def main():
    t_start = time.time()
    with open(IMGLAT) as f:
        imglat = json.load(f)
    image_latency_s = imglat["mean_latency_ms"] / 1000.0

    print("== classifying ecomm Q13 conjuncts ==", flush=True)
    cls = classify_q13_conjuncts()
    ec_text_tokens = cls["mean_text_tokens_o200k"]
    ec_modality = {f"PRODUCTS.{k}": v["modality"] for k, v in cls["attributes"].items()}
    for k, v in cls["attributes"].items():
        print(f"  {k:16s} rate={v['text_evidence_rate']:.3f} -> {v['modality']}", flush=True)

    print("== rerunning harnesses ==", flush=True)
    med_run = run_medical()
    print(f"  medical Q5   {med_run['totals']}  ({med_run['harness_wall_seconds']:.1f}s)", flush=True)
    ec_run = run_ecomm_q13()
    print(f"  ecomm Q13    {ec_run['totals']}  ({ec_run['harness_wall_seconds']:.1f}s)", flush=True)
    wl_run = run_wildlife_q5()
    print(f"  wildlife Q5  {wl_run['totals']}  ({wl_run['harness_wall_seconds']:.1f}s)", flush=True)

    med_mod = {"audio_abnormal": "audio", "xray_abnormal": "image"}
    wl_mod = {"has_elephant": "image", "is_elephant": "audio",
              "has_zebra": "image", "has_impala": "image", "has_monkey": "image",
              "animal": "audio", "is_monkey": "audio"}
    q2a_med = {QUESTIONS["audio_abnormal"]: "audio_abnormal",
               QUESTIONS["xray_abnormal"]: "xray_abnormal"}
    q2a_ec = {v: k for k, v in QUESTIONS.items() if k.startswith("PRODUCTS.")}

    queries = {}

    # ---------------- medical Q5 ----------------
    systems = {}
    for sysname, counts in med_run["counts"].items():
        g = make_groups(counts, med_mod, 0)
        systems[sysname] = {"source": "rerun of experiments/sembench_medical.py",
                            "per_attr": {k: int(v) for k, v in counts.items()},
                            **cost_groups(g, image_latency_s)}
    pzg, pzmap, pzq = pz_groups("sembench_medical_q5", q2a_med, med_mod, 0)
    systems["Palimpzest"] = {
        "source": "results/palimpzest_baseline.json -> sembench_medical_q5 "
                  "measured.by_operator (measured, gpt-5-2025-08-07)",
        "per_attr": pzmap, **cost_groups(pzg, image_latency_s)}
    lr = lotus_row("medical", "Q5")
    sel = lr["gold_selectivities"]
    lot_map = {"audio_abnormal": sel["n_never_smokers"],
               "xray_abnormal": sel["audio_abnormal_among_never"]}
    lg = make_groups(lot_map, med_mod, 0)
    systems["LOTUS (computed, inexpressible)"] = {
        "source": "results/sembench_lotus_results.json -> medical Q5: "
                  "expressible_in_lotus = false (no audio operator); the counts "
                  "are that file's computed chained_after_real_pushdown_audio_first "
                  "= 3369 split as 3337 audio + 32 x-ray. NOT a measured run.",
        "measured": False, "per_attr": lot_map, **cost_groups(lg, image_latency_s)}
    queries["medical_q5"] = {
        "description": "SemBench medical gold Q5: never-smokers with abnormal "
                       "lung AUDIO and abnormal chest X-RAY (image).",
        "attribute_modalities": med_mod,
        "payload_text_tokens_per_call": 0,
        "payload_note": "Q5 references no text attribute; the audio and image "
                        "cells carry only the instruction plus their own "
                        "modality payload.",
        "run": med_run, "systems": systems}

    # ---------------- ecomm Q13 ----------------
    systems = {}
    for sysname, counts in ec_run["counts"].items():
        g = make_groups(counts, ec_modality, ec_text_tokens)
        systems[sysname] = {"source": "rerun of experiments/sembench_ecomm.py",
                            "per_attr": {k: int(v) for k, v in counts.items()},
                            **cost_groups(g, image_latency_s)}
    pzg, pzmap, pzq = pz_groups("sembench_ecomm_q13", q2a_ec, ec_modality, ec_text_tokens)
    systems["Palimpzest"] = {
        "source": "results/palimpzest_baseline.json -> sembench_ecomm_q13 "
                  "measured.by_operator (measured, gpt-5-2025-08-07)",
        "per_attr": pzmap, **cost_groups(pzg, image_latency_s)}
    lr = lotus_row("ecomm", "Q13")
    lg = [{"label": "one fused multimodal sem_filter per product (image+text)",
           "n_calls": lr["lotus_calls"], "modalities": ["image", "text"],
           "instr": ntok(LOTUS_Q13_PROMPT),
           "payload_text_tokens": ec_text_tokens}]
    systems["LOTUS"] = {
        "source": "results/sembench_lotus_results.json -> ecomm Q13 (measured, "
                  "lotus-ai 1.1.4): one sem_filter per row, all eight conjuncts "
                  "fused into a single multimodal prompt, so there is no "
                  "per-attribute split.",
        "measured": True, "per_attr": {"fused": lr["lotus_calls"]},
        **cost_groups(lg, image_latency_s)}
    queries["ecomm_q13"] = {
        "description": "SemBench e-commerce gold Q13: eight-conjunct semantic "
                       "selection over product images and descriptions.",
        "attribute_modalities": ec_modality,
        "conjunct_classification": cls,
        "payload_text_tokens_per_call": ec_text_tokens,
        "run": ec_run, "systems": systems}

    # ---------------- wildlife Q5 ----------------
    systems = {}
    for sysname, counts in wl_run["counts"].items():
        g = make_groups({k: v for k, v in counts.items()
                         if k in ("has_elephant", "is_elephant")}, wl_mod, 0)
        extra = {k: int(v) for k, v in counts.items()
                 if k not in ("has_elephant", "is_elephant")}
        gx = [{"label": k, "n_calls": v, "modalities": [wl_mod[k]],
               "instr": ntok(QUESTIONS["has_elephant"] if wl_mod[k] == "image"
                             else QUESTIONS["is_elephant"]),
               "payload_text_tokens": 0} for k, v in sorted(extra.items()) if v]
        systems[sysname] = {"source": "rerun of experiments/sembench_animals.py",
                            "per_attr": {k: int(v) for k, v in counts.items()},
                            **cost_groups(g + gx, image_latency_s)}
    systems["Palimpzest"] = {
        "source": "ABSENT: neither results/palimpzest_baseline.json nor "
                  "results/sembench_pz_extra.json has a wildlife Q5 row "
                  "(sembench_pz_extra.json covers animals Q7 only).",
        "measured": None, "per_attr": None, "total_calls": None,
        "total_usd": None, "total_seconds": None, "groups": []}
    systems["LOTUS"] = {
        "source": "ABSENT: results/sembench_lotus_results.json has animals Q7 "
                  "only. That file also records that LOTUS has no audio "
                  "operator, so the AudioData arm of Q5 is inexpressible.",
        "measured": None, "per_attr": None, "total_calls": None,
        "total_usd": None, "total_seconds": None, "groups": []}
    queries["wildlife_q5"] = {
        "description": "SemBench wildlife gold Q5: cities with an elephant in "
                       "ImageData OR an elephant in AudioData. Chosen because "
                       "its gold SQL reads BOTH ImageData and AudioData "
                       "(Q5/Q6/Q8/Q9 do; Q7 is image-only).",
        "attribute_modalities": {"has_elephant": "image", "is_elephant": "audio"},
        "payload_text_tokens_per_call": 0,
        "run": wl_run, "systems": systems}

    # ---------------- weight sets (now that costs per cell are known) --------
    def per_cell(mod, payload_text, instr_attr):
        return {"usd": cell_price_usd(ntok(QUESTIONS[instr_attr]),
                                      payload_text if mod == "text" else
                                      (PRICE_LIST["image_base_tokens_gpt4o_mini"]
                                       if mod == "image" else 0),
                                      ASSUMED_AUDIO_SECONDS if mod == "audio" else 0.0),
                "seconds": cell_latency_s({mod}, ASSUMED_AUDIO_SECONDS, image_latency_s)}

    weights = {
        "PRICE": {"unit": "USD per cell", "price_list": PRICE_LIST,
                  "output_tokens_per_call": OUTPUT_TOKENS_PER_CALL,
                  "audio_seconds_per_clip": ASSUMED_AUDIO_SECONDS,
                  "audio_assumption": AUDIO_ASSUMPTION,
                  "per_cell_examples": {
                      "medical audio cell": per_cell("audio", 0, "audio_abnormal"),
                      "medical x-ray cell": per_cell("image", 0, "xray_abnormal"),
                      "ecomm text cell (gender)": per_cell("text", ec_text_tokens, "PRODUCTS.gender"),
                      "ecomm image cell (usage)": per_cell("image", ec_text_tokens, "PRODUCTS.usage"),
                      "wildlife image cell": per_cell("image", 0, "has_elephant"),
                      "wildlife audio cell": per_cell("audio", 0, "is_elephant")}},
        "LATENCY": {"unit": "seconds per cell (sequential)",
                    "text_s": TEXT_LATENCY_S, "text_source": TEXT_LATENCY_SOURCE,
                    "image_s": image_latency_s, "image_measurement": {
                        k: imglat[k] for k in
                        ("model", "n_calls", "prompt", "max_new_tokens", "dtype",
                         "device", "mean_latency_ms", "median_latency_ms",
                         "stdev_latency_ms", "min_latency_ms", "max_latency_ms",
                         "mean_image_px", "image_source", "warmup_calls_excluded",
                         "wall_seconds")},
                    "audio_s": ASSUMED_AUDIO_SECONDS / AUDIO_REALTIME_FACTOR + TEXT_LATENCY_S,
                    "audio_assumption": AUDIO_LATENCY_ASSUMPTION},
    }

    # audio price sensitivity
    sens = {}
    for secs in (5.0, 10.0, 30.0):
        per_q = {}
        for qk, qv in queries.items():
            per_sys = {}
            for sname, sv in qv["systems"].items():
                if not sv["groups"]:
                    continue
                per_sys[sname] = cost_groups(sv["groups"], image_latency_s, secs)["total_usd"]
            per_q[qk] = per_sys
        sens[f"{secs:g}s"] = per_q

    # ---------------- cost-weighted allocation rerun ------------------------
    print("== cost-weighted allocation on medical Q5 ==", flush=True)
    ws = {"PRICE": {"cost": {
              "audio_abnormal": per_cell("audio", 0, "audio_abnormal")["usd"],
              "xray_abnormal": per_cell("image", 0, "xray_abnormal")["usd"]}},
          "LATENCY": {"cost": {
              "audio_abnormal": per_cell("audio", 0, "audio_abnormal")["seconds"],
              "xray_abnormal": per_cell("image", 0, "xray_abnormal")["seconds"]}}}
    alloc_rows, alloc_off = medical_cost_weighted(ws, image_latency_s)
    unit_rows, _ = medical_cost_weighted(
        {"UNIT": {"cost": {"audio_abnormal": 1.0, "xray_abnormal": 1.0}}},
        image_latency_s)
    alloc_rows = unit_rows + alloc_rows
    for r in alloc_rows:
        print(f"  [{r['weight_set_used_as_cost']:7s}/{r['allocator']:20s}] "
              f"cells={r['cells']:5d} {r['per_attr']} usd={r['usd_PRICE']:.4f} "
              f"lat={r['seconds_LATENCY']:.1f}s exact={r['farsight_equals_offline']}",
              flush=True)

    report = {
        "name": "costweights",
        "question": "under per-attribute cost "
                    "weights, what do the mixed-modality queries cost per system "
                    "in estimated dollars and in wall-clock?",
        "date_utc": time.strftime("%Y-%m-%d", time.gmtime()),
        "weights": weights,
        "queries": queries,
        "audio_price_sensitivity_usd": sens,
        "cost_weighted_allocation_medical_q5": {
            "setting": "run_farsight(batch_size=256, seed=0) with "
                       "VirtualAttribute.cost set to the weight set's per-cell "
                       "cost; allocate_budget divides |nf[A]| by cost(A).",
            "offline_reference": alloc_off,
            "paper_unit_cost_reference": {
                "source": "results/sembench_medical_results.json",
                "proportional": {"calls": 4312,
                                 "per_attr": {"audio_abnormal": 2523,
                                              "xray_abnormal": 1789}},
                "selective_first": {"calls": 3369,
                                    "per_attr": {"audio_abnormal": 3337,
                                                 "xray_abnormal": 32}}},
            "rows": alloc_rows},
        "wall_seconds_total": time.time() - t_start,
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "costweights.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"wrote {OUT_DIR}/costweights.json  ({report['wall_seconds_total']:.1f}s)")
    return report


if __name__ == "__main__":
    main()
