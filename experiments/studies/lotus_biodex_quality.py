"""Answer quality of LOTUS and Farsight on the BioDEX join.

experiments/biodex_lotus.py records calls and filter time only. This experiment
runs the same LOTUS sem_join, keeps the verified (paper, reaction) pairs, and
scores them with the metric code, gold sets and 150 papers that
experiments/biodex_exp.py uses for Farsight (``biodex_exp._prf``). Farsight's
decomposition is run against the same server, so both numbers come from one
endpoint.

A third row adds the per-(paper, reaction) BINARY predicate measured on the
500-pair stratified sample of the ``conformance`` experiment, so the three
forms of the same join -- per-pair predicate, LOTUS top-K join, Farsight
decomposition -- sit in one table.

The LOTUS pipeline below is copied verbatim from experiments/biodex_lotus.py
(same K, same e5-base-v2 retriever, same FaissVS, same abstract[:1200] left
input, same sem_filter template, same CallCounter) with two additions: the
--base-url default is :8001 and the verified pairs are retained.

Run:
    .venv/bin/python experiments/studies/lotus_biodex_quality.py
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from experiments.lotus_baseline import CallCounter
from experiments.biodex_exp import (_match_to_labels, _norm, _prf, load_biodex,
                                    run_farsight as biodex_run_farsight)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(ROOT, "results", "studies")

LOTUS_FILTER_TEMPLATE = ("The medical paper abstract '{abstract}' reports the adverse drug "
                         "reaction '{reaction}'")


def run_lotus(papers, labels, args):
    import pandas as pd
    import lotus
    from lotus.models import LM, SentenceTransformersRM
    from lotus.vector_store import FaissVS

    lm = LM(model=f"openai/{args.model}", api_base=args.base_url, api_key="dummy",
            temperature=0.0, max_tokens=4)
    rm = SentenceTransformersRM(model="intfloat/e5-base-v2", device="cpu")
    lotus.settings.configure(lm=lm, rm=rm, vs=FaissVS())
    counter = CallCounter()
    counter.wrap(lm)

    papers_df = pd.DataFrame([{"abstract": p["abstract"][:1200], "pmid": p["pmid"]}
                              for p in papers])
    labels_df = pd.DataFrame([{"reaction": x} for x in labels])
    labels_df = labels_df.sem_index("reaction", args.index_dir)

    t0 = time.perf_counter()
    candidates = papers_df.sem_sim_join(labels_df, left_on="abstract",
                                        right_on="reaction", K=args.K)
    t_sim = time.perf_counter() - t0
    n_cand = len(candidates)
    print(f"  embedding sim-join: {n_cand} candidate pairs, {t_sim:.1f}s, 0 LLM calls",
          flush=True)

    counter.calls = 0
    t0 = time.perf_counter()
    verified = candidates.sem_filter(LOTUS_FILTER_TEMPLATE)
    t_filter = time.perf_counter() - t0
    lotus_calls = counter.calls
    print(f"  LOTUS sem_filter: {lotus_calls} LLM calls, {t_filter:.1f}s, "
          f"{len(verified)} verified pairs", flush=True)

    by_pmid = {str(p["pmid"]): set() for p in papers}
    cand_by_pmid = {str(p["pmid"]): set() for p in papers}
    for _, r in verified.iterrows():
        by_pmid[str(r["pmid"])].add(r["reaction"])
    for _, r in candidates.iterrows():
        cand_by_pmid[str(r["pmid"])].add(r["reaction"])
    preds = [by_pmid[str(p["pmid"])] for p in papers]
    cand_preds = [cand_by_pmid[str(p["pmid"])] for p in papers]
    return {
        "calls": lotus_calls, "candidate_pairs": n_cand, "verified_pairs": len(verified),
        "sim_join_s": round(t_sim, 1), "filter_s": round(t_filter, 1),
        "wall_s": round(t_sim + t_filter, 1),
        "prf": _prf(preds, papers),
        "prf_candidates_only_no_llm": _prf(cand_preds, papers),
        "preds": [sorted(s) for s in preds],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8001/v1")
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--n-papers", type=int, default=150)
    ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--index-dir", default="/tmp/biodex_labels_idx_8001")
    ap.add_argument("--conformance",
                    default=os.path.join(OUT_DIR, "conformance_biodex_preds.json"))
    args = ap.parse_args()

    t_start = time.time()
    papers, labels = load_biodex(args.n_papers)
    P, L = len(papers), len(labels)
    print(f"BioDEX: papers={P} labels={L} K={args.K}  naive=|P|*|L|={P*L}", flush=True)

    doc = {"experiment": "lotus_biodex_quality", "dataset": "BioDEX-Reactions",
           "model": args.model, "base_url": args.base_url, "temperature": 0.0,
           "n_papers": P, "n_labels": L, "K": args.K,
           "naive_join_calls": P * L,
           "metric_code": "experiments/biodex_exp._prf (micro-averaged over the 150 gold sets)",
           "lotus_filter_template": LOTUS_FILTER_TEMPLATE,
           "lotus_left_input": "paper['abstract'][:1200] (as in experiments/biodex_lotus.py)",
           "old_results": {
               "biodex_results.json": json.load(open(os.path.join(ROOT, "results", "biodex_results.json"))),
               "biodex_lotus_results.json": json.load(open(os.path.join(ROOT, "results", "biodex_lotus_results.json"))),
           }}

    # ---------------- LOTUS ---------------- #
    print("\n--- LOTUS sem_join ---", flush=True)
    doc["lotus"] = run_lotus(papers, labels, args)
    print(f"  LOTUS quality: {doc['lotus']['prf']}", flush=True)

    # ---------------- Farsight decomposition ---------------- #
    print("\n--- Farsight decomposition ---", flush=True)
    with open(args.conformance) as f:
        conf = json.load(f)
    far = conf["farsight_sequential"]
    doc["farsight"] = {
        "calls": far["calls"], "wall_s": far["wall_s"],
        "prf": {"precision": far["precision"], "recall": far["recall"], "f1": far["f1"]},
        "text_field": "fulltext",
        "text_token_budget": conf["text_token_budget"],
        "papers_truncated": conf["n_truncated"],
        "source": ("the run performed by experiments/studies/conformance.py: "
                   "experiments/biodex_exp.run_farsight against the same :8001 server, "
                   "sequential client, temperature 0"),
    }
    print(f"  Farsight (fulltext): {doc['farsight']['prf']}  {far['calls']} calls "
          f"{far['wall_s']}s", flush=True)

    # Farsight on the SAME left input LOTUS gets (abstract), for an input-matched row
    from openai import OpenAI
    client = OpenAI(base_url=args.base_url, api_key="dummy", timeout=600.0)
    t0 = time.perf_counter()
    far_ab = biodex_run_farsight(papers, labels, client, args.model, text_field="abstract")
    doc["farsight_abstract_input"] = {
        "calls": far_ab["calls"], "wall_s": far_ab["wall_s"],
        "prf": {"precision": far_ab["precision"], "recall": far_ab["recall"],
                "f1": far_ab["f1"]},
        "text_field": "abstract (paper['abstract'], capped at 2000 chars by load_biodex)",
        "why": ("LOTUS's sem_filter sees abstract[:1200] while biodex_exp.run_farsight "
                "defaults to the fulltext; this row runs the same decomposition on the "
                "abstract so one row of the table is input-matched to LOTUS"),
    }
    print(f"  Farsight (abstract): {doc['farsight_abstract_input']['prf']}  "
          f"{far_ab['calls']} calls {far_ab['wall_s']}s", flush=True)

    # ---------------- per-pair binary predicate (sample estimate) ---------------- #
    sb = conf["sample_block"]
    doc["binary_predicate_sample"] = {
        "kind": "SAMPLE ESTIMATE (not a full-grid measurement)",
        "n_pairs_measured": sb["sampled_pairs"],
        "strata": sb["strata"],
        "calls_measured": sb["calls"]["binary_predicate"],
        "calls_for_full_grid_if_run": P * L,
        "prf_on_sample": sb["prf_vs_gold_on_sample"]["binary_predicate"],
        "population_precision_estimate": sb["population_precision_estimate"]["binary_predicate"],
        "population_precision_formula": sb["population_precision_estimate"]["formula"],
        "source": "experiments/studies/conformance.py, 500-pair stratified sample, seed 7",
    }

    # ---------------- side-by-side table ---------------- #
    b = doc["binary_predicate_sample"]
    btpr = b["prf_on_sample"]["tpr"]
    bpop = b["population_precision_estimate"]
    bf1 = round(2 * bpop * btpr / (bpop + btpr), 3) if (bpop + btpr) else 0.0
    doc["table"] = [
        {"form": "Per-pair binary predicate (sample estimate)",
         "calls": P * L, "calls_measured": 500,
         "precision": bpop, "recall": round(btpr, 3), "f1": bf1,
         "wall_s": sb["binary_wall_s"],
         "note": ("measured on 500 of the 62,400 pairs (250 gold-positive, 250 "
                  "gold-negative, seed 7) with 16 concurrent requests. Recall is the "
                  "measured positive-stratum rate; precision is the design-based "
                  "population estimate from the measured TPR/FPR, NOT a full-grid "
                  "measurement; F1 is derived from those two. Calls = the full-grid "
                  "cost if it were run on all pairs; wall_s covers the 500 measured "
                  "pairs only.")},
        {"form": "LOTUS sem_join (top-K=20 prefilter + per-pair sem_filter)",
         "calls": doc["lotus"]["calls"], "calls_measured": doc["lotus"]["calls"],
         "precision": doc["lotus"]["prf"]["precision"],
         "recall": doc["lotus"]["prf"]["recall"], "f1": doc["lotus"]["prf"]["f1"],
         "wall_s": doc["lotus"]["wall_s"],
         "note": "full measurement over all 150 papers; input = abstract[:1200]"},
        {"form": "Farsight decomposition (unary extraction + relational membership)",
         "calls": doc["farsight"]["calls"], "calls_measured": doc["farsight"]["calls"],
         "precision": doc["farsight"]["prf"]["precision"],
         "recall": doc["farsight"]["prf"]["recall"], "f1": doc["farsight"]["prf"]["f1"],
         "wall_s": doc["farsight"]["wall_s"],
         "note": "full measurement over all 150 papers; input = fulltext truncated to "
                 f"{doc['farsight']['text_token_budget']} tokens "
                 f"({doc['farsight']['papers_truncated']}/{P} papers truncated)"},
        {"form": "Farsight decomposition, abstract input (input-matched to LOTUS)",
         "calls": doc["farsight_abstract_input"]["calls"],
         "calls_measured": doc["farsight_abstract_input"]["calls"],
         "precision": doc["farsight_abstract_input"]["prf"]["precision"],
         "recall": doc["farsight_abstract_input"]["prf"]["recall"],
         "f1": doc["farsight_abstract_input"]["prf"]["f1"],
         "wall_s": doc["farsight_abstract_input"]["wall_s"],
         "note": "full measurement over all 150 papers; input = abstract"},
    ]
    doc["wall_clock_s"] = round(time.time() - t_start, 1)

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "lotus_biodex_quality.json")
    with open(path, "w") as f:
        json.dump(doc, f, indent=2)
    print(f"\nwrote {path}  ({doc['wall_clock_s']}s)", flush=True)


if __name__ == "__main__":
    main()
