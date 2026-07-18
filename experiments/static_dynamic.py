"""STATIC vs DYNAMIC probing (ablation of the iterative loop).

The paper claims the DYNAMIC (iterative, re-probe-until-empty) loop enriches no
more cells than a STATIC (one-shot) probe, and strictly fewer when enriching some
cells reveals witnesses that prune others. Both synthesize the SAME probe queries
(``farsight.sqlsynth``); they differ only in whether witnesses produced mid-run
are allowed to prune still-NULL cells before those cells are enriched:

  - STATIC (``run_static``): synthesize each attribute's probe ONCE against the
    initial state, enrich every cell it returns, run the query. No re-probing.
  - DYNAMIC (``run_farsight``): re-probe after each small budget batch, so a
    witness materialized in one batch can prune cells in the next.

Two query classes carry the witnesses that let dynamic prune:
  - GROUP BY / HAVING (MAX(NEGATIVITY) > c): one over-threshold cell decides its whole
    group, pruning the group's other NULL cells on re-probe.
  - TOP-K: each enriched value can raise theta_k, pushing more rows below the
    per-row bound so they drop out of nf.

We run both on the real workload (cold start and a lightly warm cache) and assert
both equal the Offline (full-materialization) ground truth. Where they tie on the
real workload (because the first probe already isolates the minimal set, e.g.
tiny HAVING groups), we ALSO run a small DESIGNED HAVING instance (a few large
groups, each with one over-threshold cell among many NULL cells) where dynamic
strictly wins by a wide margin. Results -> results/static_dynamic.json.
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from farsight import (
    Aggregate,
    EnrichmentCounter,
    Engine,
    Query,
    Relation,
    Schema,
    VirtualAttribute,
    run_farsight,
    run_offline,
    run_static,
)
from farsight.database import create_schema, load_rows, seed_cache
from experiments.workload import (
    generate_data,
    having_query,
    make_schema,
    topk_query,
)

RESULTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

# Small per-iteration budget so witnesses can emerge BETWEEN dynamic iterations.
BATCH_SIZE = 8


def _load(eng, schema, orders, lineitems):
    create_schema(eng, schema, text_virtual={("PRODUCTS", "DEFECT_LEVEL")})
    load_rows(eng, schema.relation("PRODUCTS"), orders)
    load_rows(eng, schema.relation("REVIEWS"), lineitems)


def _compare(label, query, schema, counter, loader, p, seed=7):
    """Run Offline / Static / Dynamic on one instance and return a result row."""
    eng = Engine(); loader(eng); seed_cache(eng, schema, p, seed=seed)
    off = run_offline(eng, query, schema, counter); eng.close()

    eng = Engine(); loader(eng); seed_cache(eng, schema, p, seed=seed)
    st = run_static(eng, query, schema, counter); eng.close()

    eng = Engine(); loader(eng); seed_cache(eng, schema, p, seed=seed)
    dyn = run_farsight(eng, query, schema, counter,
                       batch_size=BATCH_SIZE, seed=seed); eng.close()

    static_ok = st.answer == off.answer
    dyn_ok = dyn.answer == off.answer
    assert static_ok and dyn_ok, (label, p, static_ok, dyn_ok)
    strict = dyn.enrich_count < st.enrich_count
    return {
        "label": label,
        "p": p,
        "offline": off.enrich_count,
        "static": st.enrich_count,
        "dynamic": dyn.enrich_count,
        "dynamic_iters": dyn.iterations,
        "static_matches_offline": static_ok,
        "dynamic_matches_offline": dyn_ok,
        "dynamic_strictly_wins": strict,
    }


# --------------------------------------------------------------------------- #
# Designed HAVING instance: a few large groups, each decided by one cell.
# --------------------------------------------------------------------------- #

def _designed_having(n_groups: int = 6, group_size: int = 40):
    """A schema + dataset where dynamic HAVING strictly dominates static.

    GROUPS(GKEY) x ITEM(IKEY, GKEY, SCORE*) with HAVING MAX(SCORE) > 0.5 per GKEY.
    Every group has exactly ONE over-threshold item (SCORE 0.9) and many under-
    threshold items (SCORE 0.1). On a cold start no group is decided, so the
    first probe admits ALL n_groups * group_size NULL cells: STATIC enriches them
    all. DYNAMIC, with a small batch, enriches a few cells per group; as soon as a
    group's over-threshold cell is materialized the group is decided and its
    remaining NULL cells leave nf on the next probe. The over-threshold item is
    placed LAST in each group so dynamic still has to probe a few rows first
    (otherwise the win would be trivially maximal); the point is that dynamic
    stops once the witness appears, while static cannot.
    """
    def score_fn(counter):
        def f(row):
            counter.record("SCORE")
            # one decisive item per group (the largest IKEY in the group)
            return 0.9 if row["DECISIVE"] == 1 else 0.1
        return f

    counter = EnrichmentCounter()
    score = VirtualAttribute("SCORE", "ITEM", score_fn(counter), cost=1.0,
                             domain_min=0.0, domain_max=1.0)
    item = Relation("ITEM", "IKEY", ("IKEY", "GKEY", "DECISIVE"), (score,))
    schema = Schema((item,))
    query = Query(
        name="designed_having",
        relations=("ITEM",),
        aggregate=Aggregate(relation="ITEM", group_by=("GKEY",),
                            func="MAX", column="SCORE", op=">", c=0.5,
                            column_is_virtual=True),
        select="DISTINCT ITEM.GKEY",
    )
    rows = []
    ikey = 1
    for g in range(1, n_groups + 1):
        for j in range(group_size):
            decisive = 1 if j == group_size - 1 else 0  # decisive item placed last
            rows.append({"IKEY": ikey, "GKEY": g, "DECISIVE": decisive})
            ikey += 1
    return schema, query, counter, rows


def _designed_loader(schema, rows):
    def loader(eng):
        # DECISIVE is a plain real column; SCORE virtual starts NULL.
        create_schema(eng, schema)
        load_rows(eng, schema.relation("ITEM"), rows)
    return loader


def run_designed(seed=7):
    schema, query, counter, rows = _designed_having()
    loader = _designed_loader(schema, rows)

    eng = Engine(); loader(eng)
    off = run_offline(eng, query, schema, counter); eng.close()

    eng = Engine(); loader(eng)
    st = run_static(eng, query, schema, counter); eng.close()

    eng = Engine(); loader(eng)
    dyn = run_farsight(eng, query, schema, counter,
                       batch_size=BATCH_SIZE, seed=seed); eng.close()

    assert st.answer == off.answer and dyn.answer == off.answer
    return {
        "label": "Designed HAVING",
        "p": 0.0,
        "offline": off.enrich_count,
        "static": st.enrich_count,
        "dynamic": dyn.enrich_count,
        "dynamic_iters": dyn.iterations,
        "static_matches_offline": st.answer == off.answer,
        "dynamic_matches_offline": dyn.answer == off.answer,
        "dynamic_strictly_wins": dyn.enrich_count < st.enrich_count,
    }


# --------------------------------------------------------------------------- #

def run(n_orders: int = 400, seed: int = 7):
    counter = EnrichmentCounter()
    schema = make_schema(counter)
    orders, lineitems = generate_data(n_products=n_orders, seed=seed)
    loader = lambda eng: _load(eng, schema, orders, lineitems)

    rows = []
    # Real-workload queries where re-probing genuinely helps: HAVING + TOP-K,
    # at cold start (p=0.0) and a lightly warm cache (p=0.5).
    for label, builder in [("HAVING", having_query), ("Top-K", topk_query)]:
        for p in (0.0, 0.5):
            rows.append(_compare(label, builder(), schema, counter, loader, p, seed))

    designed = run_designed(seed=seed)
    backend = Engine().backend
    return rows, designed, backend


def main():
    rows, designed, backend = run()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "static_dynamic.json")
    with open(path, "w") as f:
        json.dump({"backend": backend, "rows": rows, "designed": designed},
                  f, indent=2)

    print(f"backend: {backend}")
    hdr = f"{'instance':<18}{'p':>5}{'offline':>9}{'static':>8}{'dynamic':>9}{'iters':>7}{'win':>8}"
    print(hdr)
    for r in rows + [designed]:
        win = "STRICT" if r["dynamic_strictly_wins"] else "tie"
        print(f"{r['label']:<18}{r['p']:>5}{r['offline']:>9}{r['static']:>8}"
              f"{r['dynamic']:>9}{r['dynamic_iters']:>7}{win:>8}")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
