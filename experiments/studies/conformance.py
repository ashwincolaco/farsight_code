"""Decomposition conformance under a real model.

Question: does a BINARY predicate agree with its DECOMPOSITION under a real
model? The paper's Section-4 rewrite replaces a model-evaluated binary predicate
p(x, y) with a unary virtual attribute per row plus an exact relational
condition. That rewrite is call-cheap; this experiment measures whether it is
also ANSWER-equivalent when the unary attribute is computed by a real LLM
instead of a gold oracle.

Two workloads, both against one locally served Qwen2.5-3B-Instruct at
temperature 0:

(1) SemBench movie (sembench_movie.load_data): the opposite-sentiment review
    self-join. Binary form = one prompt holding both review texts. Decomposed
    form = one sentiment prompt per review, then ``s_i <> s_j`` in SQL.
    Measured on 500 sampled review pairs of the most-reviewed film, and on 500
    sampled within-film pairs drawn across all films.

(2) BioDEX (biodex_exp.load_biodex, 150 papers, 416 labels): the
    reports(paper, reaction) join. Binary form = one prompt per (paper,
    reaction) pair. Decomposed form = the harness's per-paper extraction prompt
    plus its ``_match_to_labels`` membership test. Measured on a 500-pair
    stratified sample (250 gold-positive, 250 gold-negative).

Every decomposition is additionally executed through the real Farsight engine
(fresh engine per strategy) and its answer asserted equal to run_offline's, so
the reported decomposed verdicts are the ones the prototype actually returns.

Run:
    .venv/bin/python experiments/studies/conformance.py --base-url http://localhost:8001/v1
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import requests

from farsight import Engine, EnrichmentCounter
from farsight.database import create_schema, load_rows
from farsight.schema import Query, Relation, Schema, VirtualAttribute

from experiments.sembench_movie import (ANT, build, load_data, pair_enrich_query,
                                        pair_sql, run_strategies)
from experiments.biodex_exp import (_match_to_labels, _norm, _prf, load_biodex,
                                    run_farsight as biodex_run_farsight)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(ROOT, "results", "studies")
SEED = 7
N_PAIRS = 500

# ---- prompts, verbatim ---------------------------------------------------- #
MOVIE_UNARY = "Review: {text}\n\nIs this review positive or negative? Answer positive or negative."
MOVIE_BINARY = ("Review 1: {a}\nReview 2: {b}\n\nDo these two reviews express opposite "
                "sentiment (one positive, one negative)? Answer yes or no.")
BIODEX_BINARY = ("{text}\n\nDoes this paper report the adverse drug reaction {reaction}? "
                 "Answer yes or no.")

_local = threading.local()


def client_for(base_url):
    c = getattr(_local, "client", None)
    if c is None:
        from openai import OpenAI
        c = _local.client = OpenAI(base_url=base_url, api_key="dummy", timeout=600.0)
    return c


def chat(base_url, model, prompt, max_tokens):
    last = None
    for _ in range(4):
        try:
            r = client_for(base_url).chat.completions.create(
                model=model, temperature=0.0, max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}])
            return (r.choices[0].message.content or "").strip()
        except Exception as e:  # transient server hiccup
            last = e
            time.sleep(2.0)
    raise RuntimeError(f"chat failed after retries: {last}")


def run_pool(fn, items, workers, label):
    out = [None] * len(items)
    done = [0]
    lock = threading.Lock()
    t0 = time.perf_counter()

    def work(i):
        out[i] = fn(items[i])
        with lock:
            done[0] += 1
            if done[0] % 100 == 0 or done[0] == len(items):
                el = time.perf_counter() - t0
                print(f"  [{label}] {done[0]}/{len(items)}  {el:.0f}s", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(work, range(len(items))))
    return out, round(time.perf_counter() - t0, 1)


def parse_sentiment(t):
    s = t.strip().lower()
    if s.startswith("positive"):
        return "POSITIVE"
    if s.startswith("negative"):
        return "NEGATIVE"
    if "positive" in s and "negative" not in s:
        return "POSITIVE"
    if "negative" in s and "positive" not in s:
        return "NEGATIVE"
    return None


def parse_yesno(t):
    s = t.strip().lower()
    if s.startswith("yes"):
        return True
    if s.startswith("no"):
        return False
    if "yes" in s and "no" not in s:
        return True
    if "no" in s and "yes" not in s:
        return False
    return None


def confusion(pair_yes, decomp_yes):
    """2x2 over (binary predicate verdict, decomposed verdict)."""
    c = Counter(zip(pair_yes, decomp_yes))
    return {"pair_yes_decomp_yes": c[(True, True)], "pair_yes_decomp_no": c[(True, False)],
            "pair_no_decomp_yes": c[(False, True)], "pair_no_decomp_no": c[(False, False)]}


def acc(pred, gold):
    return round(sum(p == g for p, g in zip(pred, gold)) / len(gold), 4)


def prf_binary(pred, gold):
    tp = sum(p and g for p, g in zip(pred, gold))
    fp = sum(p and not g for p, g in zip(pred, gold))
    fn = sum((not p) and g for p, g in zip(pred, gold))
    tn = sum((not p) and (not g) for p, g in zip(pred, gold))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "tpr": round(rec, 4), "fpr": round(fp / (fp + tn), 4) if fp + tn else 0.0}


# --------------------------------------------------------------------------- #
# Part 1: SemBench movie
# --------------------------------------------------------------------------- #

def movie(args):
    movies, reviews, gold = load_data()
    by_rid = {r["rid"]: r for r in reviews}
    n_all = len(reviews)
    print(f"\n=== SemBench movie: {n_all} reviews, {len(movies)} movies ===", flush=True)

    # ---- decomposition: ONE unary sentiment call per review (all 2000) ---- #
    rids = [r["rid"] for r in reviews]
    raw, wall_unary = run_pool(
        lambda rid: chat(args.base_url, args.model,
                         MOVIE_UNARY.format(text=by_rid[rid]["reviewText"] or "(no text)"), 4),
        rids, args.workers, "movie unary")
    labels, unparsed = {}, []
    for rid, t in zip(rids, raw):
        p = parse_sentiment(t)
        if p is None:
            unparsed.append({"rid": rid, "raw": t})
            p = "POSITIVE"
        labels[rid] = p
    print(f"  unary labels: {len(labels)} calls, {wall_unary}s, unparsed={len(unparsed)}", flush=True)

    lab_acc = round(sum(labels[r] == gold[r] for r in rids) / n_all, 4)
    ant_rids_all = [r["rid"] for r in reviews if r["id"] == ANT]
    lab_acc_ant = round(sum(labels[r] == gold[r] for r in ant_rids_all) / len(ant_rids_all), 4)
    print(f"  per-review label accuracy vs gold scoreSentiment: all={lab_acc} ANT={lab_acc_ant}",
          flush=True)

    # ---- the decomposition executed by the real engine, asserted == offline ---- #
    counter = EnrichmentCounter()
    schema, text_real = build(counter, labels)   # LLM labels replace the gold dict

    def make_engine():
        e = Engine()
        create_schema(e, schema, text_real=text_real)
        load_rows(e, schema.relation("REVIEWS"), reviews)
        load_rows(e, schema.relation("MOVIES"), movies)
        return e

    engine_runs = {}
    for tag, movie_id, op in (("ANT_opposite_pairs", ANT, "<>"),
                              ("ALLFILMS_opposite_pairs", None, "<>")):
        q = pair_enrich_query(tag, movie_id)
        out = run_strategies(make_engine, schema, counter, q, extra_sql=pair_sql(op, movie_id))
        engine_runs[tag] = {
            "movie": movie_id or "ALL",
            "calls": {k: out[k]["calls"] for k in ("offline", "naive", "pipeline", "farsight")},
            "pair_rows": len(out["farsight"]["extra"]),
            "assert_farsight_answer_eq_offline": True,
            "assert_farsight_pair_join_eq_offline": True,
            "assertion": ("run_strategies() built a fresh Engine per strategy over the same "
                          "rows and asserted farsight.answer == offline.answer and the "
                          "materialized pair-join rows equal offline's; both passed"),
        }
        print(f"  engine[{tag}]: farsight={out['farsight']['calls']} calls, "
              f"offline={out['offline']['calls']}, pair rows={len(out['farsight']['extra'])}, "
              f"farsight==offline OK", flush=True)

    # ---- pair samples ---- #
    results = {}
    ant_pairs = list(itertools.combinations(ant_rids_all, 2))
    by_film = {}
    for r in reviews:
        by_film.setdefault(r["id"], []).append(r["rid"])
    all_pairs = [p for v in by_film.values() for p in itertools.combinations(v, 2)]

    for tag, universe, n_decomp_calls, n_scanned in (
            ("ANT", ant_pairs, len(ant_rids_all), len(ant_rids_all)),
            ("ALLFILMS", all_pairs, n_all, n_all)):
        rng = random.Random(SEED)
        sample = rng.sample(universe, N_PAIRS)
        texts = [(by_rid[a]["reviewText"] or "(no text)", by_rid[b]["reviewText"] or "(no text)")
                 for a, b in sample]
        raw_b, wall_b = run_pool(
            lambda ab: chat(args.base_url, args.model,
                            MOVIE_BINARY.format(a=ab[0], b=ab[1]), 4),
            texts, args.workers, f"movie binary {tag}")
        pair_yes, bad = [], []
        for (a, b), t in zip(sample, raw_b):
            v = parse_yesno(t)
            if v is None:
                bad.append({"pair": [a, b], "raw": t})
                v = False
            pair_yes.append(v)
        decomp_yes = [labels[a] != labels[b] for a, b in sample]
        gold_yes = [gold[a] != gold[b] for a, b in sample]
        results[tag] = {
            "universe_pairs": len(universe), "sampled_pairs": N_PAIRS, "seed": SEED,
            "agreement_pair_vs_decomposition": acc(pair_yes, decomp_yes),
            "confusion_pair_x_decomposition": confusion(pair_yes, decomp_yes),
            "accuracy_vs_gold": {"binary_predicate": acc(pair_yes, gold_yes),
                                 "decomposition": acc(decomp_yes, gold_yes)},
            "prf_vs_gold": {"binary_predicate": prf_binary(pair_yes, gold_yes),
                            "decomposition": prf_binary(decomp_yes, gold_yes)},
            "gold_positive_pairs_in_sample": sum(gold_yes),
            "calls": {
                "binary_predicate": N_PAIRS,
                "binary_predicate_note": "one call per sampled pair; answers only those 500 pairs",
                "decomposition": n_decomp_calls,
                "decomposition_note": (f"one call per review over the {n_scanned} reviews the "
                                       f"query scans; answers ALL {len(universe)} pairs, not "
                                       f"just the 500 sampled"),
            },
            "binary_wall_s": wall_b,
            "unparsed_binary_answers": len(bad), "unparsed_binary_examples": bad[:5],
        }
        r = results[tag]
        print(f"  [{tag}] agreement={r['agreement_pair_vs_decomposition']}  "
              f"acc_binary={r['accuracy_vs_gold']['binary_predicate']}  "
              f"acc_decomp={r['accuracy_vs_gold']['decomposition']}  ({wall_b}s)", flush=True)

    return {
        "dataset": "SemBench movie sf_2000",
        "n_reviews": n_all, "n_movies": len(movies),
        "most_reviewed_film": {"id": ANT, "n_reviews": len(ant_rids_all)},
        "unary_calls_all_reviews": n_all, "unary_wall_s": wall_unary,
        "unparsed_unary_answers": len(unparsed), "unparsed_unary_examples": unparsed[:5],
        "per_review_label_accuracy_vs_gold": {"all_films": lab_acc, "most_reviewed_film": lab_acc_ant},
        "engine_runs": engine_runs,
        "samples": results,
    }


# --------------------------------------------------------------------------- #
# Part 2: BioDEX
# --------------------------------------------------------------------------- #

def token_count(base_url, text):
    r = requests.post(base_url.replace("/v1", "") + "/tokenize",
                      json={"model": "Qwen/Qwen2.5-3B-Instruct", "prompt": text}, timeout=120)
    return r.json()["count"]


def fit_text(base_url, text, budget):
    """Truncate by characters until the served tokenizer reports <= budget tokens."""
    n = token_count(base_url, text)
    if n <= budget:
        return text, n, False
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if token_count(base_url, text[:mid]) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo], token_count(base_url, text[:lo]), True


def biodex(args):
    papers, labels = load_biodex(args.n_papers)
    P, L = len(papers), len(labels)
    print(f"\n=== BioDEX: papers={P} labels={L} ===", flush=True)

    # ---- fit fulltext into the 4096-token served context ---- #
    trunc, ntok = [], []
    for p in papers:
        t, n, was = fit_text(args.base_url, p["fulltext"], args.text_token_budget)
        trunc.append({**p, "fulltext": t})
        ntok.append({"pmid": p["pmid"], "tokens": n, "truncated": was,
                     "orig_chars": len(p["fulltext"]), "kept_chars": len(t)})
    n_trunc = sum(x["truncated"] for x in ntok)
    print(f"  fulltext fitted to <= {args.text_token_budget} tokens: {n_trunc}/{P} truncated",
          flush=True)

    # ---- decomposition: biodex_exp.run_farsight, one extraction call per paper ---- #
    from openai import OpenAI
    seq_client = OpenAI(base_url=args.base_url, api_key="dummy", timeout=600.0)
    t0 = time.perf_counter()
    far = biodex_run_farsight(trunc, labels, seq_client, args.model, text_field="fulltext")
    far_wall = round(time.perf_counter() - t0, 1)
    print(f"  Farsight decomposition: {far['calls']} calls  P={far['precision']} "
          f"R={far['recall']} F1={far['f1']}  {far['wall_s']}s", flush=True)

    # re-derive the per-paper predicted sets with the SAME prompt + parse, so the
    # membership test used for the pair sample is the harness's own.
    label_norm = {_norm(l): l for l in labels}
    system = ("You extract adverse drug reactions (adverse events, side effects) "
              "from a biomedical paper. Return ONLY a comma-separated list of the "
              "reaction/adverse-event terms reported in the paper, using standard "
              "medical terminology. No explanation, no drug names, reactions only.")
    import re as _re
    raw_ext, wall_ext = run_pool(
        lambda p: (seq_client.chat.completions.create(
            model=args.model, temperature=0.0, max_tokens=256,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": p["fulltext"]}]
        ).choices[0].message.content or ""),
        trunc, args.workers, "biodex extract")
    preds = [_match_to_labels([t for t in _re.split(r"[,;\n]", x) if t.strip()], label_norm)
             for x in raw_ext]
    prf_repro = _prf(preds, papers)
    print(f"  reproduced extraction (threaded): P={prf_repro['precision']} "
          f"R={prf_repro['recall']} F1={prf_repro['f1']}", flush=True)

    # ---- the decomposition executed by the engine, asserted == offline ---- #
    counter = EnrichmentCounter()
    ext_by_pid = {i + 1: "|" + "|".join(sorted(preds[i])) + "|" for i in range(P)}

    def oracle(row):
        counter.record("extracted")
        return ext_by_pid[int(row["pid"])]

    va = VirtualAttribute("extracted", "PAPERS", oracle, cost=1.0)
    papers_rel = Relation("PAPERS", "pid", ("pid", "pmid"), (va,))
    react_rel = Relation("REACTIONS", "lid", ("lid", "reaction"))
    schema = Schema((papers_rel, react_rel))
    prows = [{"pid": i + 1, "pmid": str(p["pmid"])} for i, p in enumerate(papers)]
    lrows = [{"lid": i + 1, "reaction": r} for i, r in enumerate(labels)]

    def make_engine():
        e = Engine()
        create_schema(e, schema, text_virtual={("PAPERS", "extracted")},
                      text_real={("PAPERS", "pmid"), ("REACTIONS", "reaction")})
        load_rows(e, papers_rel, prows)
        load_rows(e, react_rel, lrows)
        return e

    q = Query("biodex_decomposition", ("PAPERS",), select="PAPERS.pid, PAPERS.extracted")
    member_sql = ("SELECT P.pid, R.reaction FROM PAPERS P, REACTIONS R "
                  "WHERE P.extracted LIKE '%|' || R.reaction || '|%'")
    out = run_strategies(make_engine, schema, counter, q, extra_sql=member_sql)
    engine_rows = {(int(a), b) for a, b in
                   [(r[0], r[1]) for r in out["farsight"]["extra"]]}
    direct_rows = {(i + 1, r) for i in range(P) for r in preds[i]}
    engine_matches_python = engine_rows == direct_rows
    print(f"  engine: farsight={out['farsight']['calls']} calls, "
          f"membership rows={len(engine_rows)}, farsight==offline OK, "
          f"engine==python membership {engine_matches_python}", flush=True)

    engine_run = {
        "calls": {k: out[k]["calls"] for k in ("offline", "naive", "pipeline", "farsight")},
        "membership_join_rows": len(engine_rows),
        "assert_farsight_answer_eq_offline": True,
        "assert_farsight_membership_join_eq_offline": True,
        "engine_membership_rows_equal_python_membership_rows": engine_matches_python,
        "assertion": ("run_strategies() built a fresh Engine per strategy over the same 150 "
                      "papers / 416 labels and asserted farsight.answer == offline.answer and "
                      "the materialized membership-join rows equal offline's; both passed"),
    }

    # ---- 500-pair stratified sample ---- #
    rng = random.Random(SEED)
    pos_universe = [(i, r) for i, p in enumerate(papers) for r in sorted(p["gold"])]
    neg_universe = [(i, r) for i, p in enumerate(papers) for r in labels if r not in p["gold"]]
    pos_s = rng.sample(pos_universe, N_PAIRS // 2)
    neg_s = rng.sample(neg_universe, N_PAIRS // 2)
    sample = pos_s + neg_s
    gold_yes = [True] * len(pos_s) + [False] * len(neg_s)

    raw_b, wall_b = run_pool(
        lambda pr: chat(args.base_url, args.model,
                        BIODEX_BINARY.format(text=trunc[pr[0]]["fulltext"], reaction=pr[1]), 4),
        sample, args.workers, "biodex binary")
    pair_yes, bad = [], []
    for pr, t in zip(sample, raw_b):
        v = parse_yesno(t)
        if v is None:
            bad.append({"pair": [papers[pr[0]]["pmid"], pr[1]], "raw": t})
            v = False
        pair_yes.append(v)
    decomp_yes = [pr[1] in preds[pr[0]] for pr in sample]

    b_prf = prf_binary(pair_yes, gold_yes)
    d_prf = prf_binary(decomp_yes, gold_yes)
    n_pos_pop, n_neg_pop = len(pos_universe), len(neg_universe)

    def pop_precision(m):
        num = m["tpr"] * n_pos_pop
        den = num + m["fpr"] * n_neg_pop
        return round(num / den, 4) if den else 0.0

    sample_block = {
        "seed": SEED, "sampled_pairs": N_PAIRS,
        "strata": {"gold_positive_sampled": len(pos_s), "gold_negative_sampled": len(neg_s),
                   "gold_positive_universe": n_pos_pop, "gold_negative_universe": n_neg_pop,
                   "full_grid_pairs": P * L,
                   "natural_positive_rate": round(n_pos_pop / (P * L), 5)},
        "agreement_pair_vs_decomposition": acc(pair_yes, decomp_yes),
        "confusion_pair_x_decomposition": confusion(pair_yes, decomp_yes),
        "prf_vs_gold_on_sample": {"binary_predicate": b_prf, "decomposition": d_prf},
        "population_precision_estimate": {
            "formula": ("TPR*|pos_universe| / (TPR*|pos_universe| + FPR*|neg_universe|), "
                        "a design-based estimate from the measured stratum rates; the raw "
                        "sample precision is NOT a population precision because the sample "
                        "is 50/50 while the grid is "
                        f"{round(100 * n_pos_pop / (P * L), 2)}% positive"),
            "binary_predicate": pop_precision(b_prf),
            "decomposition": pop_precision(d_prf)},
        "calls": {"binary_predicate": N_PAIRS,
                  "binary_predicate_note": "one call per sampled pair; answers only those 500",
                  "decomposition": P,
                  "decomposition_note": (f"one extraction call per paper; answers ALL {P * L} "
                                         "(paper, reaction) pairs")},
        "binary_wall_s": wall_b,
        "unparsed_binary_answers": len(bad), "unparsed_binary_examples": bad[:5],
    }
    print(f"  [BioDEX] agreement={sample_block['agreement_pair_vs_decomposition']}  "
          f"binary P={b_prf['precision']} R={b_prf['recall']}  "
          f"decomp P={d_prf['precision']} R={d_prf['recall']}  ({wall_b}s)", flush=True)

    # per-paper predictions saved for the lotus_biodex_quality experiment
    with open(os.path.join(OUT_DIR, "conformance_biodex_preds.json"), "w") as f:
        json.dump({"n_papers": P, "n_labels": L, "model": args.model,
                   "base_url": args.base_url,
                   "text_token_budget": args.text_token_budget,
                   "n_truncated": n_trunc,
                   "farsight_sequential": far, "farsight_sequential_wall_s": far_wall,
                   "threaded_repro_prf": prf_repro, "threaded_repro_wall_s": wall_ext,
                   "preds": [sorted(s) for s in preds],
                   "pmids": [str(p["pmid"]) for p in papers],
                   "sample_binary_prf": b_prf,
                   "sample_pop_precision_binary": pop_precision(b_prf),
                   "sample_decomp_prf": d_prf,
                   "sample_pop_precision_decomp": pop_precision(d_prf),
                   "sample_block": sample_block}, f, indent=2)

    return {
        "dataset": "BioDEX-Reactions", "n_papers": P, "n_labels": L,
        "text_field": "fulltext",
        "text_token_budget": args.text_token_budget,
        "papers_truncated_to_fit_context": n_trunc,
        "truncation_detail_first5": ntok[:5],
        "farsight_decomposition_sequential": {**far, "outer_wall_s": far_wall},
        "farsight_decomposition_threaded_repro": {**prf_repro, "wall_s": wall_ext,
                                                  "workers": args.workers},
        "engine_run": engine_run,
        "sample": sample_block,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8001/v1")
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--n-papers", type=int, default=150)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--text-token-budget", type=int, default=3600)
    ap.add_argument("--skip", default="")
    args = ap.parse_args()

    t0 = time.perf_counter()
    out = {"experiment": "conformance", "model": args.model, "base_url": args.base_url,
           "temperature": 0.0, "seed": SEED, "n_pairs_per_sample": N_PAIRS,
           "workers": args.workers,
           "prompts": {"movie_unary": MOVIE_UNARY, "movie_binary": MOVIE_BINARY,
                       "biodex_binary": BIODEX_BINARY,
                       "biodex_extraction_system": (
                           "You extract adverse drug reactions (adverse events, side effects) "
                           "from a biomedical paper. Return ONLY a comma-separated list of the "
                           "reaction/adverse-event terms reported in the paper, using standard "
                           "medical terminology. No explanation, no drug names, reactions only."),
                       "biodex_extraction_user": "{fulltext}"}}
    skip = set(args.skip.split(",")) if args.skip else set()
    if "movie" not in skip:
        out["movie"] = movie(args)
    if "biodex" not in skip:
        out["biodex"] = biodex(args)
    out["total_wall_s"] = round(time.perf_counter() - t0, 1)

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "conformance.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {path}  ({out['total_wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
