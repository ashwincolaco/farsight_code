"""Soundness regression: the DISTINCT / HAVING / TOP-K witnesses must stay exact
when the query also conjoins a virtual sibling predicate on the same relation.

The final query's group / distinct set ranges over rows passing the virtual
predicates too, so a witness aggregating over rows passing only the real
predicates could settle a group using a row the final query discards and prune
a necessary cell. The population-correct witnesses avoid this: settled
contributions come only from rows that DEFINITELY survive (sibling materialized
and passing), group membership admits rows that might still survive, and the
remaining potential is bounded by the declared domain. These brute-force checks
exercise that interaction, the way the original bug was found.
"""

from __future__ import annotations

import random

from farsight import Engine, EnrichmentCounter, run_farsight, run_offline
from farsight.database import create_schema, load_rows
from farsight.schema import Aggregate, Predicate, Query, Relation, Schema, VirtualAttribute

CATS = ("x", "y", "z")


def _build(seed: int, n: int = 40, n_groups: int = 6):
    rng = random.Random(seed)
    counter = EnrichmentCounter()
    flagv = {i: float(rng.random() < 0.5) for i in range(1, n + 1)}
    numv = {i: float(rng.randint(0, 5)) for i in range(1, n + 1)}
    catv = {i: CATS[rng.randrange(3)] for i in range(1, n + 1)}

    def flag_o(row):
        counter.record("flag"); return flagv[row["id"]]

    def num_o(row):
        counter.record("val"); return numv[row["id"]]

    def cat_o(row):
        counter.record("cat"); return catv[row["id"]]

    flag = VirtualAttribute("flag", "R", flag_o, cost=1.0, domain_min=0, domain_max=1)
    val = VirtualAttribute("val", "R", num_o, cost=1.0, domain_min=0, domain_max=5)
    cat = VirtualAttribute("cat", "R", cat_o, cost=1.0, domain_values=CATS)
    rel = Relation("R", "id", ("id", "grp"), (flag, val, cat))
    schema = Schema((rel,))
    rows = [{"id": i, "grp": i % n_groups} for i in range(1, n + 1)]

    def mk():
        e = Engine()
        create_schema(e, schema, text_virtual={("R", "cat")})
        load_rows(e, rel, rows)
        return e

    return mk, schema, counter


def _exact(mk, schema, counter, q, seed):
    e = mk(); counter.reset(); off = run_offline(e, q, schema, counter); e.close()
    e = mk(); counter.reset()
    far = run_farsight(e, q, schema, counter, batch_size=3, seed=seed)
    e.close()
    return far.answer == off.answer, far.answer, off.answer


def test_having_with_virtual_sibling_exact():
    for seed in range(8):
        for func, op, c in (("SUM", ">", 6.0), ("MAX", ">", 4.0), ("MIN", "<", 2.0)):
            mk, schema, counter = _build(seed)
            q = Query("hv", ("R",),
                      predicates=(Predicate("R", "flag", "=", 1, is_virtual=True),),
                      aggregate=Aggregate("R", ("grp",), func, "val", op, c, True),
                      select="DISTINCT R.grp")
            ok, fa, of = _exact(mk, schema, counter, q, seed)
            assert ok, f"HAVING {func}{op}{c} seed={seed}: {fa} != {of}"


def test_distinct_with_virtual_sibling_exact():
    for seed in range(12):
        mk, schema, counter = _build(seed)
        q = Query("dv", ("R",),
                  predicates=(Predicate("R", "flag", "=", 1, is_virtual=True),),
                  distinct_key=("R", "cat"), select="DISTINCT R.cat")
        ok, fa, of = _exact(mk, schema, counter, q, seed)
        assert ok, f"DISTINCT+sibling seed={seed}: {fa} != {of}"


def test_witness_recovers_pruning_under_sibling():
    """The population-correct witness must still PRUNE under a sibling predicate,
    not just stay sound: it enriches strictly fewer cells than the conservative
    fallback that suppresses the witness entirely, at the same exact answer."""
    import farsight.sqlsynth as sq
    mk, schema, counter = _build(3, n=300, n_groups=6)
    q = Query("dv", ("R",),
              predicates=(Predicate("R", "flag", "=", 1, is_virtual=True),),
              distinct_key=("R", "cat"), select="DISTINCT R.cat")
    e = mk(); counter.reset(); off = run_offline(e, q, schema, counter); e.close()
    e = mk(); counter.reset()
    sharp = run_farsight(e, q, schema, counter, batch_size=8, seed=3); e.close()
    orig = sq._phase1_clauses
    sq._phase1_clauses = lambda *a, **k: []  # conservative: suppress the witness
    e = mk(); counter.reset()
    supp = run_farsight(e, q, schema, counter, batch_size=8, seed=3); e.close()
    sq._phase1_clauses = orig
    assert sharp.answer == off.answer
    assert sharp.enrich_count < supp.enrich_count, \
        f"witness did not fire under sibling: {sharp.enrich_count} vs suppress {supp.enrich_count}"
