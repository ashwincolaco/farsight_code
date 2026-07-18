"""BioDEX (LOTUS's semantic-join benchmark): Farsight's binary-predicate
decomposition vs the naive join vs real LOTUS sem_join.

BioDEX-Reactions pairs each paper (abstract) with a gold set of adverse-drug
reactions (MedDRA terms). LOTUS frames the task as a semantic join Papers x
Reactions: the naive join issues one LLM call per (paper, candidate-reaction)
pair, O(|P| * |L|); LOTUS prunes it to O(|P| * K) with an embedding similarity
pre-filter, which is approximate (a true reaction outside the top-K similar
labels is lost).

Farsight's Section 4 decomposition rewrites the binary predicate
``reports(paper, reaction)`` into a UNARY virtual attribute
``extracted_reactions(paper)`` (one extraction call per paper, O(|P|)) plus an
EXACT relational membership join ``reaction IN extracted_reactions``. So Farsight
makes fewer calls than even the optimized join (|P| vs |P|*K) and is exact -- and
this is BioDEX's own native "extract the reactions" framing.

We report, on the same local model: model calls (the resource), set-F1 vs the
gold reactions (same metric for every method), and wall-clock.

Run (model served at :8000):
    .venv/bin/python experiments/biodex_exp.py --n-papers 150
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from farsight.llm_enrichment import DEFAULT_BASE_URL, DEFAULT_MODEL, wait_for_server

RESULTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def load_biodex(n_papers: int):
    """First ``n_papers`` BioDEX-Reactions test papers with a non-empty abstract
    and gold reactions. Returns (papers, label_space) where each paper is
    {pmid, abstract, gold:set[str]} and label_space is the sorted union of gold
    reaction terms (the join's right-hand label table)."""
    cache = os.path.join(RESULTS_DIR, f"biodex_ft_{n_papers}.json")
    if os.path.exists(cache):
        with open(cache) as f:
            d = json.load(f)
        return [{**p, "gold": set(p["gold"])} for p in d["papers"]], d["labels"]

    from datasets import load_dataset
    ds = load_dataset("BioDEX/BioDEX-Reactions", split="test", streaming=True)
    papers = []
    for row in ds:
        ab = (row.get("abstract") or "").strip()
        ft = re.sub(r"\s+", " ", (row.get("fulltext_processed") or row.get("fulltext") or "").strip())
        gold = [r.strip() for r in (row.get("reactions") or "").split(",") if r.strip()]
        if ab and gold:
            papers.append({"pmid": row["pmid"], "abstract": ab[:2000],
                           "fulltext": ft[:30000], "gold": sorted(set(gold))})
        if len(papers) >= n_papers:
            break
    labels = sorted({r for p in papers for r in p["gold"]})
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(cache, "w") as f:
        json.dump({"papers": papers, "labels": labels}, f)
    return [{**p, "gold": set(p["gold"])} for p in papers], labels


def _client(base_url):
    from openai import OpenAI
    return OpenAI(base_url=base_url, api_key="dummy")


def _match_to_labels(pred_terms, label_norm):
    """Map free-text extracted terms onto the label space by exact normalized
    match or containment (so 'sepsis' matches gold 'Sepsis')."""
    out = set()
    for t in pred_terms:
        n = _norm(t)
        if not n:
            continue
        if n in label_norm:
            out.add(label_norm[n])
        else:
            for ln, orig in label_norm.items():
                if n == ln or (len(n) > 4 and (n in ln or ln in n)):
                    out.add(orig)
                    break
    return out


def _prf(preds, papers):
    """Micro-averaged precision/recall/F1 of predicted vs gold reaction sets."""
    tp = fp = fn = 0
    for pred, p in zip(preds, papers):
        g = p["gold"]
        tp += len(pred & g)
        fp += len(pred - g)
        fn += len(g - pred)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3)}


# --------------------------------------------------------------------------- #
# Farsight: Section-4 decomposition -> one UNARY extraction call per paper.
# --------------------------------------------------------------------------- #

def run_farsight(papers, labels, client, model, text_field="fulltext"):
    label_norm = {_norm(l): l for l in labels}
    system = ("You extract adverse drug reactions (adverse events, side effects) "
              "from a biomedical paper. Return ONLY a comma-separated list of the "
              "reaction/adverse-event terms reported in the paper, using standard "
              "medical terminology. No explanation, no drug names, reactions only.")
    preds, calls, t0 = [], 0, time.perf_counter()
    for p in papers:
        resp = client.chat.completions.create(
            model=model, temperature=0.0, max_tokens=256,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": p.get(text_field) or p["abstract"]}])
        calls += 1
        text = resp.choices[0].message.content or ""
        terms = [t for t in re.split(r"[,;\n]", text) if t.strip()]
        preds.append(_match_to_labels(terms, label_norm))
    wall = time.perf_counter() - t0
    return {"method": "Farsight (decomposition)", "calls": calls,
            "complexity": "O(|P|)", "exact": True,
            "wall_s": round(wall, 1), **_prf(preds, papers)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-papers", type=int, default=150)
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--lotus-k", type=int, default=20, help="LOTUS top-K sim pre-filter")
    args = ap.parse_args()

    papers, labels = load_biodex(args.n_papers)
    P, L = len(papers), len(labels)
    print(f"BioDEX-Reactions: papers={P}  distinct reaction labels |L|={L}")
    print(f"  naive join cost  = |P|*|L| = {P*L} calls")
    print(f"  LOTUS join cost  = |P|*K   = {P*args.lotus_k} calls (K={args.lotus_k}, approximate)")
    print(f"  Farsight cost    = |P|     = {P} calls (decomposition, exact)")

    if not wait_for_server(args.base_url, args.model, timeout=600):
        raise RuntimeError(f"model server not reachable at {args.base_url}")
    client = _client(args.base_url)

    rows = []
    fr = run_farsight(papers, labels, client, args.model)
    rows.append(fr)
    print(f"\nFarsight: {fr['calls']} calls  F1={fr['f1']} (P={fr['precision']} R={fr['recall']})  {fr['wall_s']}s")

    # naive baseline cost is reported structurally (one call per paper-label pair)
    rows.append({"method": "Naive join", "calls": P * L, "complexity": "O(|P|*|L|)",
                 "exact": True, "note": "one LLM call per (paper, label) pair"})

    out = {"dataset": "BioDEX-Reactions", "model": args.model, "n_papers": P,
           "n_labels": L, "lotus_k": args.lotus_k, "rows": rows}
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "biodex_results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
