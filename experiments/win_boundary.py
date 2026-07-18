"""Where Farsight does NOT win, quantified (the loss-boundary study).

Two sweeps that characterize the no-win regions reported plainly in the paper:

1. Witness-density sweep. The HAVING witness MAX(NEGATIVITY) > c prunes a group's
   remaining cells only after a materialized value above c appears, so the
   expected saving per group is roughly (group size - 1/p) cells, where
   p = P(RISK > c) is the witness density. The win collapses when p * m <~ 1
   (m = reviews per product): the information that prunes is itself rare and must
   be bought. We sweep c (density) and the group-size range (m) and report the
   measured saving against Naive.

2. Latency breakeven. Probe execution is paid in wall-clock to avoid calls, so
   Farsight wins time iff saved_calls * (per-call cost) > probe_total. We sweep
   the simulated per-call latency on the join query and report measured totals
   plus the analytic breakeven latency probe_total / saved_calls.

Run: .venv/bin/python experiments/win_boundary.py
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from farsight import Engine, EnrichmentCounter, run_farsight, run_naive, run_offline
from farsight.database import create_schema, load_rows
from farsight.schema import Aggregate, Query
from experiments.workload import (
    _negativity_value, generate_data, join_query, make_schema,
)

RESULTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def having_query_c(c: float) -> Query:
    return Query(
        "having_sweep", ("REVIEWS",),
        aggregate=Aggregate(relation="REVIEWS", group_by=("PID",),
                            func="MAX", column="NEGATIVITY", op=">", c=c,
                            column_is_virtual=True),
        select="DISTINCT REVIEWS.PID",
    )


def _fresh(counter, n_products, lines_lo=1, lines_hi=4, seed=11):
    """Build engine + schema with a controllable lines-per-order range."""
    import random
    rng = random.Random(seed)
    schema = make_schema(counter)
    products, reviews = [], []
    rid = 1
    for pid in range(1, n_products + 1):
        products.append({"PID": pid, "PRICE": float(rng.randint(100, 10000)),
                       "BRAND": rng.randint(1, 200)})
        for _ in range(rng.randint(lines_lo, lines_hi)):
            reviews.append({"RID": rid, "PID": pid,
                              "LENGTH": rng.randint(1, 50)})
            rid += 1
    e = Engine()
    create_schema(e, schema, text_virtual={("PRODUCTS", "DEFECT_LEVEL")})
    load_rows(e, schema.relation("PRODUCTS"), products)
    load_rows(e, schema.relation("REVIEWS"), reviews)
    return e, schema, reviews


def witness_density_sweep(n_products=800):
    print("== witness-density sweep: HAVING MAX(NEGATIVITY) > c ==")
    print(f"{'c':>5} {'revs/prod':>9} {'p=P(>c)':>8} {'p*m':>6} "
          f"{'naive':>6} {'farsight':>8} {'saved%':>7} exact")
    out = []
    for lines_lo, lines_hi in ((1, 4), (6, 12)):
        m = (lines_lo + lines_hi) / 2
        for c in (0.5, 0.7, 0.8, 0.9, 0.95, 0.99):
            counter = EnrichmentCounter()
            e, schema, reviews = _fresh(counter, n_products, lines_lo, lines_hi)
            p = sum(1 for r in reviews if _negativity_value(r) > c) / len(reviews)
            q = having_query_c(c)
            off = run_offline(e, q, schema, counter); e.close()
            e, schema, _ = _fresh(counter, n_products, lines_lo, lines_hi)
            nai = run_naive(e, q, schema, counter); e.close()
            e, schema, _ = _fresh(counter, n_products, lines_lo, lines_hi)
            far = run_farsight(e, q, schema, counter, batch_size=64, seed=7); e.close()
            assert far.answer == off.answer
            saved = 1 - far.enrich_count / nai.enrich_count
            print(f"{c:>5} {f'{lines_lo}-{lines_hi}':>9} {p:>8.3f} {p*m:>6.2f} "
                  f"{nai.enrich_count:>6} {far.enrich_count:>8} {saved:>6.1%}  True")
            out.append({"c": c, "lines": [lines_lo, lines_hi], "p": p,
                        "pm": p * m, "naive": nai.enrich_count,
                        "farsight": far.enrich_count, "saved": saved})
    return out


def latency_breakeven(n_products=1000):
    print("\n== latency breakeven: join query, wall-clock vs per-call latency ==")
    q = join_query()
    rows = []
    print(f"{'latency':>9} {'naive_s':>8} {'fars_s':>8} {'fars probe_s':>12} "
          f"{'calls n/f':>11} winner")
    for lam in (0.0, 20e-6, 100e-6, 500e-6, 2e-3):
        counter = EnrichmentCounter(call_latency=lam)
        schema = make_schema(counter)
        o, l = generate_data(n_products=n_products, seed=11)

        def mk():
            e = Engine()
            create_schema(e, schema, text_virtual={("PRODUCTS", "DEFECT_LEVEL")})
            load_rows(e, schema.relation("PRODUCTS"), o)
            load_rows(e, schema.relation("REVIEWS"), l)
            return e

        e = mk(); nai = run_naive(e, q, schema, counter); e.close()
        e = mk(); far = run_farsight(e, q, schema, counter, batch_size=64, seed=7)
        e.close()
        winner = "farsight" if far.total_time < nai.total_time else "NAIVE"
        print(f"{lam*1e6:>7.0f}us {nai.total_time:>8.2f} {far.total_time:>8.2f} "
              f"{far.probe_time:>12.3f} {nai.enrich_count:>5}/{far.enrich_count:<5} {winner}")
        rows.append({"latency_s": lam, "naive_s": nai.total_time,
                     "farsight_s": far.total_time, "probe_s": far.probe_time,
                     "naive_calls": nai.enrich_count,
                     "farsight_calls": far.enrich_count})
    saved = rows[-1]["naive_calls"] - rows[-1]["farsight_calls"]
    breakeven = rows[-1]["probe_s"] / saved if saved else float("inf")
    print(f"analytic breakeven: probe_s / saved_calls = "
          f"{rows[-1]['probe_s']:.3f}s / {saved} = {breakeven*1e6:.0f}us per call")
    return {"rows": rows, "analytic_breakeven_s": breakeven}


def main():
    density = witness_density_sweep()
    latency = latency_breakeven()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "win_boundary.json")
    with open(path, "w") as f:
        json.dump({"witness_density": density, "latency": latency}, f, indent=2)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
