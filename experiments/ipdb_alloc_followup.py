"""Allocation follow-up to the iPDB comparison (FV1).

FV1 (lang = 'Hindi' AND is_negative = 1 across the movie-review join) showed a
scheduling loss, not a pruning loss: Equation 2 allocates each batch in
proportion to |nf|, so the 91,763-cell sentiment side draws ~62 of every 64
calls while the 3,039-cell lang side, whose failures permanently release
reviews from the sentiment filter, resolves slowly. iPDB's cost-ordered plan
runs the selective conjunct first and measured 3,220 tuples.

This script re-runs FV1 with a drain-selective-first allocator, the entire
batch to the attribute with the smallest nonzero filter, passed through
run_farsight's existing ``allocator`` parameter. Allocation is a scheduling
policy: exactness is unaffected by construction, only the call count moves.

Run: .venv/bin/python experiments/ipdb_alloc_followup.py
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from farsight import EnrichmentCounter, run_farsight, run_offline
from experiments.ipdb_semanticmovies import (
    QUERIES, RESULTS, build_schema, build_staging, load_gold, make_engine,
)

BATCH_SIZE = 64
SEED = 7


def allocate_selective_first(sizes, costs, B):
    """Give the whole batch to the attribute with the smallest nonzero filter.

    In a conjunction, the attribute with fewer pending cells is the cheaper
    side to resolve completely, and every materialized failure on it prunes
    the sibling's filter through the co-predicate guards. Draining it first
    is the dynamic-loop analogue of ordering a plan by predicate selectivity.
    """
    out = {a: 0 for a in sizes}
    pending = {a: n for a, n in sizes.items() if n > 0}
    if not pending or B <= 0:
        return out
    a = min(pending, key=lambda k: (pending[k], k))
    out[a] = min(B, pending[a])
    return out


def main():
    build_staging()
    gold_genre, gold_lang, gold_neg = load_gold()
    counter = EnrichmentCounter()
    schema, text_real = build_schema(counter, gold_genre, gold_lang, gold_neg)
    q = QUERIES["FV1"]

    e = make_engine(schema, text_real)
    counter.reset()
    off = run_offline(e, q, schema, counter)
    e.close()

    rows = {}
    for label, alloc in (("proportional (Eq. 2)", None),
                         ("selective-first", allocate_selective_first)):
        e = make_engine(schema, text_real)
        counter.reset()
        kwargs = {"batch_size": BATCH_SIZE, "seed": SEED}
        if alloc is not None:
            kwargs["allocator"] = alloc
        far = run_farsight(e, q, schema, counter, **kwargs)
        e.close()
        assert far.answer == off.answer, f"{label}: {len(far.answer)} rows != offline"
        rows[label] = {"calls": far.enrich_count, "per_attr": dict(far.counts),
                       "iterations": far.iterations}
        print(f"FV1 [{label:22s}] calls={far.enrich_count:6d} "
              f"per_attr={dict(far.counts)} iters={far.iterations} exact=True")

    print("iPDB measured (cost-ordered plan): 3220 tuples / 713 requests")

    if os.path.exists(RESULTS):
        with open(RESULTS) as f:
            report = json.load(f)
        report["queries"]["FV1"]["allocation_followup"] = {
            "note": ("scheduling, not pruning: same probes, same exact answer; "
                     "the allocator decides how much necessity gets revoked "
                     "before it is bought"),
            "runs": rows,
            "ipdb_measured_tuples": 3220,
        }
        with open(RESULTS, "w") as f:
            json.dump(report, f, indent=1)
        print(f"updated {RESULTS}")


if __name__ == "__main__":
    main()
