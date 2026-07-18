"""Real LOTUS optimized semantic join on BioDEX, to anchor the call count.

LOTUS's efficient join is a search-filter: an embedding retriever keeps the top-K
most similar reaction labels per paper (no LLM), then a per-pair LLM filter
verifies them. The LLM cost is therefore |P| * K, vs the naive nested-loop
|P| * |L|. We count the REAL number of LLM calls LOTUS issues via the same
CallCounter used elsewhere (wraps the LM's uncached-message path).

Run (model served at :8000):
    .venv/bin/python experiments/biodex_lotus.py --n-papers 150 --K 20
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.lotus_baseline import CallCounter
from experiments.biodex_exp import load_biodex

RESULTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-papers", type=int, default=150)
    ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    args = ap.parse_args()

    papers, labels = load_biodex(args.n_papers)
    P, L = len(papers), len(labels)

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

    papers_df = pd.DataFrame([{"abstract": p["abstract"][:1200], "pmid": p["pmid"]} for p in papers])
    labels_df = pd.DataFrame([{"reaction": x} for x in labels])
    labels_df = labels_df.sem_index("reaction", "/tmp/biodex_labels_idx")
    print(f"BioDEX: papers={P} labels={L}  K={args.K}")
    print(f"  naive nested-loop join = |P|*|L| = {P * L} LLM calls")

    # ---- search-filter optimized join ----
    t0 = time.perf_counter()
    candidates = papers_df.sem_sim_join(labels_df, left_on="abstract",
                                        right_on="reaction", K=args.K)
    t_sim = time.perf_counter() - t0
    n_cand = len(candidates)
    print(f"  embedding sim-join: {n_cand} candidate pairs (~|P|*K), "
          f"{t_sim:.1f}s, 0 LLM calls")

    counter.calls = 0
    t0 = time.perf_counter()
    verified = candidates.sem_filter(
        "The medical paper abstract '{abstract}' reports the adverse drug "
        "reaction '{reaction}'")
    t_filter = time.perf_counter() - t0
    lotus_calls = counter.calls
    print(f"  LOTUS optimized-join LLM calls = {lotus_calls}  ({t_filter:.1f}s)  "
          f"-> {len(verified)} verified pairs")
    print(f"\n  naive    {P * L:6d}   (|P|*|L|, exact)")
    print(f"  LOTUS    {lotus_calls:6d}   (|P|*K, approximate: top-K prefilter)")
    print(f"  Farsight {P:6d}   (|P|, exact decomposition)")

    out = {"dataset": "BioDEX-Reactions", "model": args.model, "n_papers": P,
           "n_labels": L, "K": args.K,
           "naive_calls": P * L, "lotus_candidate_pairs": n_cand,
           "lotus_llm_calls": lotus_calls, "farsight_calls": P,
           "lotus_filter_s": round(t_filter, 1)}
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "biodex_lotus_results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
