"""Regression tests for the soundness audit findings (one per confirmed bug).

Each test pins the minimized reproducer that exposed the bug, asserting
run_farsight returns exactly run_offline's answer across probe schedules.

  C1  a virtual attribute emitted only in SELECT must be enriched
  C2  TOP-K with ties at the threshold theta_k (DESC and ASC)
  C3  witnesses over a join with a virtual predicate on the partner
  C4  filter lifting across an edge blocked on a virtual join key
  H1  HAVING SUM > c with a negative domain_min
  H2  TOP-K with k = 0 (empty answer, no crash)
  M4  an enriched value outside the declared domain fails loudly
  L1  a HAVING aggregate that is itself emitted is never witness-pruned
"""

from __future__ import annotations

import random

import pytest

from farsight import Engine, EnrichmentCounter, run_farsight, run_offline
from farsight.database import create_schema, load_rows
from farsight.schema import Aggregate, JoinEdge, Predicate, Query, Relation, Schema, TopK, VirtualAttribute

CATS = ("x", "y", "z")


def _exact(mk, schema, counter, q, seeds=(0, 1, 7), batches=(1, 3, 8)):
    e = mk(); counter.reset(); off = run_offline(e, q, schema, counter); e.close()
    for seed in seeds:
        for b in batches:
            e = mk(); counter.reset()
            far = run_farsight(e, q, schema, counter, batch_size=b, seed=seed)
            e.close()
            assert far.answer == off.answer, \
                f"seed={seed} batch={b}: {far.answer} != {off.answer}"
    return off


# --------------------------------------------------------------------------- #
# C1: SELECT-only emitted virtual attribute
# --------------------------------------------------------------------------- #

def test_select_only_virtual_is_enriched():
    counter = EnrichmentCounter()
    scorev = {i: float(i) / 10 for i in range(1, 21)}
    score = VirtualAttribute(
        "score", "R", lambda r: (counter.record("score"), scorev[r["id"]])[1],
        cost=1.0, domain_min=0, domain_max=2)
    rel = Relation("R", "id", ("id", "flag"), (score,))
    schema = Schema((rel,))
    rows = [{"id": i, "flag": i % 2} for i in range(1, 21)]
    q = Query("emit", ("R",), predicates=(Predicate("R", "flag", ">", 0, is_virtual=False),),
              select="R.id, R.score")

    def mk():
        e = Engine(); create_schema(e, schema); load_rows(e, rel, rows); return e

    off = _exact(mk, schema, counter, q)
    # the emitted values must actually be present, not NULL
    assert all(v is not None for _, v in off.answer)
    # and Farsight must enrich only the surviving rows (10), not all 20
    e = mk(); counter.reset()
    far = run_farsight(e, q, schema, counter, batch_size=8, seed=0); e.close()
    assert far.enrich_count == 10


def test_select_star_emits_virtual():
    counter = EnrichmentCounter()
    scorev = {i: float(i % 5) for i in range(1, 11)}
    score = VirtualAttribute(
        "score", "R", lambda r: (counter.record("score"), scorev[r["id"]])[1],
        cost=1.0, domain_min=0, domain_max=4)
    rel = Relation("R", "id", ("id", "flag"), (score,))
    schema = Schema((rel,))
    rows = [{"id": i, "flag": i % 2} for i in range(1, 11)]
    q = Query("star", ("R",), predicates=(Predicate("R", "flag", "=", 1, is_virtual=False),),
              select="*")

    def mk():
        e = Engine(); create_schema(e, schema); load_rows(e, rel, rows); return e

    off = _exact(mk, schema, counter, q)
    assert all(r[-1] is not None for r in off.answer)


# --------------------------------------------------------------------------- #
# C2 / H2: TOP-K ties at the threshold; k = 0
# --------------------------------------------------------------------------- #

def _topk_fixture(vals, k, descending=True):
    counter = EnrichmentCounter()
    lo, hi = min(vals.values()), max(vals.values())
    v = VirtualAttribute("val", "R", lambda r: (counter.record("val"), vals[r["id"]])[1],
                         cost=1.0, domain_min=lo, domain_max=hi)
    rel = Relation("R", "id", ("id",), (v,))
    schema = Schema((rel,))
    rows = [{"id": i} for i in vals]
    q = Query("tk", ("R",), topk=TopK("R", "val", k, descending=descending),
              select="R.id, R.val")

    def mk():
        e = Engine(); create_schema(e, schema); load_rows(e, rel, rows); return e

    return mk, schema, counter, q


def test_topk_ties_at_threshold_desc():
    # two rows tied at domain_max; k = 1 must pick the same row as Offline
    mk, schema, counter, q = _topk_fixture({1: 1.0, 2: 1.0}, k=1)
    _exact(mk, schema, counter, q, seeds=(0, 1, 5, 7), batches=(1, 2))


def test_topk_ties_at_threshold_asc():
    # ascending variant: ties at domain_min, and no NULL row may leak into the answer
    mk, schema, counter, q = _topk_fixture({1: 0.0, 2: 0.0, 3: 1.0}, k=2, descending=False)
    off = _exact(mk, schema, counter, q, seeds=(0, 1, 5, 7), batches=(1, 2))
    assert all(v is not None for _, v in off.answer)


def test_topk_many_ties_randomized():
    for seed in range(6):
        rng = random.Random(seed)
        vals = {i: float(rng.randint(0, 3)) for i in range(1, 25)}  # heavy ties
        mk, schema, counter, q = _topk_fixture(vals, k=5)
        _exact(mk, schema, counter, q, seeds=(seed,), batches=(1, 4))


def test_topk_k_zero():
    mk, schema, counter, q = _topk_fixture({1: 0.4, 2: 0.9}, k=0)
    e = mk(); counter.reset(); off = run_offline(e, q, schema, counter); e.close()
    e = mk(); counter.reset()
    far = run_farsight(e, q, schema, counter, batch_size=2, seed=0); e.close()
    assert off.answer == [] and far.answer == []
    assert far.enrich_count == 0


# --------------------------------------------------------------------------- #
# C3: witnesses over a join with a virtual predicate on the partner
# --------------------------------------------------------------------------- #

def _join_fixture(seed, n_l=24, agg=None, topk=None, distinct=False):
    rng = random.Random(seed)
    counter = EnrichmentCounter()
    catv = {i: CATS[rng.randrange(3)] for i in range(1, n_l + 1)}
    valv = {i: float(rng.randint(0, 5)) for i in range(1, n_l + 1)}
    flagv = {i: float(rng.random() < 0.5) for i in range(1, n_l + 1)}

    cat = VirtualAttribute("cat", "L", lambda r: (counter.record("cat"), catv[r["id"]])[1],
                           cost=1.0, domain_values=CATS)
    val = VirtualAttribute("val", "L", lambda r: (counter.record("val"), valv[r["id"]])[1],
                           cost=1.0, domain_min=0, domain_max=5)
    mflag = VirtualAttribute("mflag", "M", lambda r: (counter.record("mflag"), flagv[r["lid"]])[1],
                             cost=1.0, domain_min=0, domain_max=1)
    L = Relation("L", "id", ("id", "grp"), (cat, val))
    M = Relation("M", "mid", ("mid", "lid"), (mflag,))
    schema = Schema((L, M))
    l_rows = [{"id": i, "grp": i % 4} for i in range(1, n_l + 1)]
    m_rows = [{"mid": i, "lid": i} for i in range(1, n_l + 1)]

    q = Query("jw", ("L", "M"), joins=(JoinEdge("L", "id", "M", "lid"),),
              predicates=(Predicate("M", "mflag", "=", 1, is_virtual=True),),
              aggregate=agg, topk=topk,
              distinct_key=("L", "cat") if distinct else None,
              select="DISTINCT L.cat" if distinct else
                     ("DISTINCT L.grp" if agg else "L.id, L.val"))

    def mk():
        e = Engine(); create_schema(e, schema); load_rows(e, L, l_rows); load_rows(e, M, m_rows)
        return e

    return mk, schema, counter, q


def test_join_distinct_with_virtual_partner_predicate():
    for seed in range(8):
        mk, schema, counter, q = _join_fixture(seed, distinct=True)
        _exact(mk, schema, counter, q, seeds=(seed, seed + 1), batches=(1, 3))


def test_join_having_with_virtual_partner_predicate():
    for seed in range(6):
        agg = Aggregate("L", ("grp",), "SUM", "val", ">", 8.0, True)
        mk, schema, counter, q = _join_fixture(seed, agg=agg)
        _exact(mk, schema, counter, q, seeds=(seed,), batches=(1, 3))


def test_join_topk_with_virtual_partner_predicate():
    for seed in range(6):
        tk = TopK("L", "val", 3)
        mk, schema, counter, q = _join_fixture(seed, topk=tk)
        _exact(mk, schema, counter, q, seeds=(seed,), batches=(1, 3))


def test_cross_relation_copredicate_prunes():
    """The maybe-form closure is not just sound, it pays: rows whose only join
    partner has materialized as failing drop out of the probe-side filter."""
    mk, schema, counter, q = _join_fixture(3, n_l=200, distinct=False)
    e = mk(); counter.reset(); off = run_offline(e, q, schema, counter); e.close()
    e = mk(); counter.reset()
    far = run_farsight(e, q, schema, counter, batch_size=8, seed=3); e.close()
    assert far.answer == off.answer
    # offline enriches all 200 cells of each attribute; farsight must beat the
    # naive 400 by skipping val on rows whose partner failed mflag = 1
    assert far.enrich_count < 400


# --------------------------------------------------------------------------- #
# C4: filter lifting across an edge blocked on a virtual join key
# --------------------------------------------------------------------------- #

def _lift_fixture(s_vals):
    counter = EnrichmentCounter()
    av = {1: 4.0, 2: 1.0}
    a = VirtualAttribute("a", "R", lambda r: (counter.record("a"), av[r["id"]])[1],
                         cost=1.0, domain_min=0, domain_max=5)
    R = Relation("R", "id", ("id",), (a,))
    S = Relation("S", "sid", ("sid", "b"))
    schema = Schema((R, S))
    q = Query("lift", ("R", "S"), joins=(JoinEdge("R", "a", "S", "b"),),
              predicates=(Predicate("R", "a", ">", 0, is_virtual=True),
                          Predicate("S", "b", ">", 3, is_virtual=False)),
              select="R.id")

    def mk():
        e = Engine(); create_schema(e, schema)
        load_rows(e, R, [{"id": 1}, {"id": 2}])
        load_rows(e, S, [{"sid": i + 1, "b": v} for i, v in enumerate(s_vals)])
        return e

    return mk, schema, counter, q


def test_filter_lift_virtual_join_key_enriches_when_needed():
    # an S row passes b > 3, and R row 1 (a = 4) joins it: the lift must NOT
    # prune the probe down to nothing
    mk, schema, counter, q = _lift_fixture([4.0, 2.0])
    off = _exact(mk, schema, counter, q, seeds=(0, 1), batches=(1, 2))
    assert off.answer  # sanity: the answer is nonempty


def test_filter_lift_virtual_join_key_prunes_when_impossible():
    # no S row passes b > 3: no completion can ever join, so the probe prunes
    # everything and the (empty) answer is reached with zero calls
    mk, schema, counter, q = _lift_fixture([2.0, 3.0])
    e = mk(); counter.reset(); off = run_offline(e, q, schema, counter); e.close()
    e = mk(); counter.reset()
    far = run_farsight(e, q, schema, counter, batch_size=2, seed=0); e.close()
    assert off.answer == [] and far.answer == []
    assert far.enrich_count == 0


# --------------------------------------------------------------------------- #
# H1: HAVING SUM > c with a negative domain_min
# --------------------------------------------------------------------------- #

def _negsum_fixture(vals, c, dmin, dmax):
    counter = EnrichmentCounter()
    v = VirtualAttribute("val", "R", lambda r: (counter.record("val"), vals[r["id"]])[1],
                         cost=1.0, domain_min=dmin, domain_max=dmax)
    rel = Relation("R", "id", ("id", "grp"), (v,))
    schema = Schema((rel,))
    rows = [{"id": i, "grp": 0} for i in vals]
    q = Query("ns", ("R",), aggregate=Aggregate("R", ("grp",), "SUM", "val", ">", c, True),
              select="DISTINCT R.grp")

    def mk():
        e = Engine(); create_schema(e, schema); load_rows(e, rel, rows); return e

    return mk, schema, counter, q


def test_sum_negative_domain_minimized():
    # the audit reproducer: values {7, -2}, true sum 5, HAVING SUM > 6.
    # the old witness settled the group after seeing 7 and pruned the -2 cell.
    mk, schema, counter, q = _negsum_fixture({1: 7.0, 2: -2.0}, c=6.0, dmin=-2, dmax=7)
    _exact(mk, schema, counter, q, seeds=(0, 1, 5), batches=(1,))


def test_sum_negative_domain_randomized():
    for seed in range(8):
        rng = random.Random(seed)
        vals = {i: float(rng.randint(-3, 7)) for i in range(1, 31)}
        counter = EnrichmentCounter()
        v = VirtualAttribute("val", "R", lambda r: (counter.record("val"), vals[r["id"]])[1],
                             cost=1.0, domain_min=-3, domain_max=7)
        rel = Relation("R", "id", ("id", "grp"), (v,))
        schema = Schema((rel,))
        rows = [{"id": i, "grp": i % 5} for i in vals]
        q = Query("ns", ("R",),
                  aggregate=Aggregate("R", ("grp",), "SUM", "val", ">", 6.0, True),
                  select="DISTINCT R.grp")

        def mk():
            e = Engine(); create_schema(e, schema); load_rows(e, rel, rows); return e

        _exact(mk, schema, counter, q, seeds=(seed,), batches=(1, 3))


def test_sum_negative_threshold_all_null_group():
    """c < 0 on a non-negative domain: an all-NULL group is decided true by
    completion-invariance, but the final SQL sum of a fully-pruned group is
    NULL, not a passing value. The NULL-aware settled sum must keep the group
    undecided until a member is materialized."""
    mk, schema, counter, q = _negsum_fixture({1: 0.0, 2: 1.0}, c=-1.0, dmin=0, dmax=5)
    off = _exact(mk, schema, counter, q, seeds=(0, 1, 5), batches=(1, 2))
    assert off.answer  # the group truly passes (sum 1 > -1)


def test_sum_negative_domain_max_no_false_positive():
    """dmax < 0: a settle-OUT after partial enrichment would leave pruned NULLs
    contributing nothing, inflating the final sum past c. The witness must be
    disabled for any domain admitting negatives."""
    mk, schema, counter, q = _negsum_fixture(
        {i: -1.0 for i in range(1, 6)}, c=-3.0, dmin=-1, dmax=-1)
    off = _exact(mk, schema, counter, q, seeds=(0, 1), batches=(1, 2))
    assert off.answer == []  # true sum -5 <= -3: the group must NOT appear


# --------------------------------------------------------------------------- #
# Witness populations must apply the attribute's OWN virtual predicate
# --------------------------------------------------------------------------- #

def test_topk_own_virtual_predicate():
    """A materialized row failing the sort column's own predicate is out of the
    final ranking and must not set the threshold theta_k."""
    for seed in range(6):
        rng = random.Random(seed)
        vals = {i: round(rng.uniform(0, 1), 3) for i in range(1, 25)}
        counter = EnrichmentCounter()
        v = VirtualAttribute("val", "R", lambda r: (counter.record("val"), vals[r["id"]])[1],
                             cost=1.0, domain_min=0, domain_max=1)
        rel = Relation("R", "id", ("id",), (v,))
        schema = Schema((rel,))
        rows = [{"id": i} for i in vals]
        q = Query("tkp", ("R",),
                  predicates=(Predicate("R", "val", "<=", 0.5, is_virtual=True),),
                  topk=TopK("R", "val", 3), select="R.id, R.val")

        def mk():
            e = Engine(); create_schema(e, schema); load_rows(e, rel, rows); return e

        _exact(mk, schema, counter, q, seeds=(seed,), batches=(1, 4))


def test_distinct_own_virtual_predicate():
    """A materialized value failing the distinct key's own predicate is not in
    the final distinct set and must not count toward domain saturation."""
    for seed in range(6):
        rng = random.Random(seed)
        catv = {i: CATS[rng.randrange(3)] for i in range(1, 31)}
        counter = EnrichmentCounter()
        cat = VirtualAttribute("cat", "R", lambda r: (counter.record("cat"), catv[r["id"]])[1],
                               cost=1.0, domain_values=CATS)
        rel = Relation("R", "id", ("id",), (cat,))
        schema = Schema((rel,))
        rows = [{"id": i} for i in catv]
        q = Query("dop", ("R",),
                  predicates=(Predicate("R", "cat", "!=", "x", is_virtual=True),),
                  distinct_key=("R", "cat"), select="DISTINCT R.cat")

        def mk():
            e = Engine(); create_schema(e, schema); load_rows(e, rel, rows); return e

        _exact(mk, schema, counter, q, seeds=(seed,), batches=(1, 3))


# --------------------------------------------------------------------------- #
# M4: declared-domain violations fail loudly
# --------------------------------------------------------------------------- #

def test_out_of_domain_enrichment_raises():
    counter = EnrichmentCounter()
    v = VirtualAttribute("val", "R", lambda r: (counter.record("val"), 2.0)[1],
                         cost=1.0, domain_min=0, domain_max=1)  # oracle returns 2.0
    rel = Relation("R", "id", ("id",), (v,))
    schema = Schema((rel,))
    q = Query("dg", ("R",), predicates=(Predicate("R", "val", ">", 0, is_virtual=True),),
              select="R.id")
    e = Engine(); create_schema(e, schema); load_rows(e, rel, [{"id": 1}])
    with pytest.raises(ValueError, match="above the declared domain_max"):
        run_offline(e, q, schema, counter)
    e.close()


# --------------------------------------------------------------------------- #
# Join fan-out: the final SUM ranges over the join result, so a per-row
# witness cannot bound it; the SUM witness must be suppressed under joins.
# --------------------------------------------------------------------------- #

def test_sum_witness_suppressed_under_join_fanout():
    counter = EnrichmentCounter()
    val = VirtualAttribute("val", "L", lambda r: (counter.record("val"), 5.0)[1],
                           cost=1.0, domain_min=0, domain_max=5)
    mflag = VirtualAttribute("mflag", "M", lambda r: (counter.record("mflag"), 1.0)[1],
                             cost=1.0, domain_min=0, domain_max=1)
    L = Relation("L", "id", ("id", "grp"), (val,))
    M = Relation("M", "mid", ("mid", "lid"), (mflag,))
    schema = Schema((L, M))
    # one L row with TWO join partners: the final SUM sees 5 + 5 = 10 > 7,
    # while any per-row bound caps at 5
    q = Query("fanout", ("L", "M"), joins=(JoinEdge("L", "id", "M", "lid"),),
              predicates=(Predicate("M", "mflag", "=", 1, is_virtual=True),),
              aggregate=Aggregate("L", ("grp",), "SUM", "val", ">", 7.0, True),
              select="DISTINCT L.grp")

    def mk():
        e = Engine(); create_schema(e, schema)
        load_rows(e, L, [{"id": 1, "grp": 0}])
        load_rows(e, M, [{"mid": 1, "lid": 1}, {"mid": 2, "lid": 1}])
        return e

    off = _exact(mk, schema, counter, q, seeds=(0, 1, 7), batches=(1, 2, 8))
    assert off.answer == [(0.0,)]


# --------------------------------------------------------------------------- #
# A virtual attribute used ONLY as a join key must still be probed
# --------------------------------------------------------------------------- #

def test_virtual_join_key_only_is_enriched():
    counter = EnrichmentCounter()
    a = VirtualAttribute("a", "R", lambda r: (counter.record("a"), 1.0)[1],
                         cost=1.0, domain_min=0, domain_max=1)
    R = Relation("R", "id", ("id",), (a,))
    S = Relation("S", "sid", ("sid", "b"))
    schema = Schema((R, S))
    q = Query("vk", ("R", "S"), joins=(JoinEdge("R", "a", "S", "b"),), select="R.id")

    def mk():
        e = Engine(); create_schema(e, schema)
        load_rows(e, R, [{"id": 1}]); load_rows(e, S, [{"sid": 1, "b": 1.0}])
        return e

    off = _exact(mk, schema, counter, q, seeds=(0, 1), batches=(1, 2))
    assert off.answer == [(1,)]


# --------------------------------------------------------------------------- #
# HAVING witness arming: only when SELECT emits group keys alone
# --------------------------------------------------------------------------- #

def test_having_count_star_with_own_predicate():
    """COUNT(*) observes which rows of a decided group survive their own
    predicate, so the witness must not prune under it."""
    counter = EnrichmentCounter()
    vals = {1: 5.0, 2: 5.0}
    v = VirtualAttribute("val", "R", lambda r: (counter.record("val"), vals[r["id"]])[1],
                         cost=1.0, domain_min=0, domain_max=5)
    rel = Relation("R", "id", ("id", "grp"), (v,))
    schema = Schema((rel,))
    q = Query("cs", ("R",),
              predicates=(Predicate("R", "val", ">", 0.0, is_virtual=True),),
              aggregate=Aggregate("R", ("grp",), "SUM", "val", ">", 4.0, True),
              select="R.grp, COUNT(*)")

    def mk():
        e = Engine(); create_schema(e, schema)
        load_rows(e, rel, [{"id": 1, "grp": 0.0}, {"id": 2, "grp": 0.0}])
        return e

    off = _exact(mk, schema, counter, q, seeds=(0, 1), batches=(1,))
    assert off.answer == [(0.0, 2)]


def test_having_null_group_key():
    """SQL groups NULL keys together; the witness group-match must be
    NULL-safe or the NULL-keyed group is settled and vanishes."""
    counter = EnrichmentCounter()
    vals = {1: 5.0, 2: 5.0}
    v = VirtualAttribute("val", "R", lambda r: (counter.record("val"), vals[r["id"]])[1],
                         cost=1.0, domain_min=0, domain_max=5)
    rel = Relation("R", "id", ("id", "grp"), (v,))
    schema = Schema((rel,))
    q = Query("ng", ("R",),
              aggregate=Aggregate("R", ("grp",), "SUM", "val", ">", 4.0, True),
              select="DISTINCT R.grp")

    def mk():
        e = Engine(); create_schema(e, schema)
        load_rows(e, rel, [{"id": 1, "grp": None}, {"id": 2, "grp": None}])
        return e

    off = _exact(mk, schema, counter, q, seeds=(0, 1, 7), batches=(1, 2))
    assert off.answer == [(None,)]


# --------------------------------------------------------------------------- #
# Non-tree join graphs (parallel edges) disable witnesses, never unsound
# --------------------------------------------------------------------------- #

def test_parallel_edge_with_virtual_key_chain_unblocked():
    """With a parallel edge keyed by a still-virtual attribute, the closure
    chain must connect through the UNBLOCKED edge; joining through the blocked
    one compares against NULL and silently empties the probe."""
    counter = EnrichmentCounter()
    vk = VirtualAttribute("vk1", "L", lambda r: (counter.record("vk1"), 1.0)[1],
                          cost=1.0, domain_min=0, domain_max=1)
    L = Relation("L", "id", ("id", "k2"), (vk,))
    M = Relation("M", "mid", ("mid", "j1", "j2"))
    schema = Schema((L, M))
    q = Query("pvk", ("L", "M"),
              joins=(JoinEdge("L", "vk1", "M", "j1"), JoinEdge("L", "k2", "M", "j2")),
              select="L.id")

    def mk():
        e = Engine(); create_schema(e, schema)
        load_rows(e, L, [{"id": 1, "k2": 7.0}])
        load_rows(e, M, [{"mid": 1, "j1": 1.0, "j2": 7.0}])
        return e

    off = _exact(mk, schema, counter, q, seeds=(0, 1), batches=(1, 2))
    assert off.answer == [(1,)]


def test_witness_arming_rejects_partner_column_name_collision():
    """SELECT M.grp, where M is a join partner whose column merely shares the
    group key's name, must NOT arm the witness. Bare non-grouped SELECT columns
    are sqlite-legal SQL only (DuckDB rejects them), so this runs on sqlite."""
    counter = EnrichmentCounter()
    vals = {1: 5.0, 2: 5.0}
    v = VirtualAttribute("val", "R", lambda r: (counter.record("val"), vals[r["id"]])[1],
                         cost=1.0, domain_min=0, domain_max=5)
    R = Relation("R", "id", ("id", "grp", "mk"), (v,))
    M = Relation("M", "mid", ("mid", "grp"))
    schema = Schema((R, M))
    q = Query("nc", ("R", "M"), joins=(JoinEdge("R", "mk", "M", "mid"),),
              predicates=(Predicate("R", "val", ">", 0.0, is_virtual=True),),
              aggregate=Aggregate("R", ("grp",), "MAX", "val", ">", 4.0, True),
              select="M.grp")

    def mk():
        e = Engine(backend="sqlite"); create_schema(e, schema)
        load_rows(e, R, [{"id": 1, "grp": 0.0, "mk": 1}, {"id": 2, "grp": 0.0, "mk": 1}])
        load_rows(e, M, [{"mid": 1, "grp": 100.0}])
        return e

    _exact(mk, schema, counter, q, seeds=(0, 1), batches=(1, 2))


def test_parallel_join_edges_stay_exact():
    for seed in range(4):
        rng = random.Random(seed)
        catv = {i: CATS[rng.randrange(3)] for i in range(1, 13)}
        counter = EnrichmentCounter()
        cat = VirtualAttribute("cat", "L", lambda r: (counter.record("cat"), catv[r["id"]])[1],
                               cost=1.0, domain_values=CATS)
        L = Relation("L", "id", ("id", "k1", "k2"), (cat,))
        M = Relation("M", "mid", ("mid", "j1", "j2"))
        schema = Schema((L, M))
        l_rows = [{"id": i, "k1": i % 3, "k2": i % 4} for i in catv]
        m_rows = [{"mid": i, "j1": i % 3, "j2": (i + 1) % 4} for i in range(1, 13)]
        q = Query("pe", ("L", "M"),
                  joins=(JoinEdge("L", "k1", "M", "j1"), JoinEdge("L", "k2", "M", "j2")),
                  distinct_key=("L", "cat"), select="DISTINCT L.cat")

        def mk():
            e = Engine(); create_schema(e, schema)
            load_rows(e, L, l_rows); load_rows(e, M, m_rows); return e

        _exact(mk, schema, counter, q, seeds=(seed,), batches=(1, 3))


# --------------------------------------------------------------------------- #
# Missing versus genuine NULL: the materialization flag
# --------------------------------------------------------------------------- #

def _nullable_fixture(vals, **q_kwargs):
    counter = EnrichmentCounter()
    v = VirtualAttribute("val", "R", lambda r: (counter.record("val"), vals[r["id"]])[1],
                         cost=1.0, domain_min=0, domain_max=5, nullable=True)
    rel = Relation("R", "id", ("id",), (v,))
    schema = Schema((rel,))
    q = Query("nul", ("R",), select=q_kwargs.pop("select", "R.id"), **q_kwargs)

    def mk():
        e = Engine(); create_schema(e, schema)
        load_rows(e, rel, [{"id": i} for i in vals]); return e

    return mk, schema, counter, q


def test_nullable_oracle_terminates_and_is_exact():
    # the oracle returns a genuine NULL for half the rows; without the flag the
    # cell would never leave the necessity filter and the loop would not end
    vals = {i: (None if i % 2 else float(i % 5)) for i in range(1, 13)}
    mk, schema, counter, q = _nullable_fixture(
        vals, predicates=(Predicate("R", "val", ">", 1, is_virtual=True),))
    off = _exact(mk, schema, counter, q, seeds=(0, 1), batches=(1, 4))
    # rows whose value is genuinely NULL fail the predicate, like plain SQL
    assert all(vals[i] is not None and vals[i] > 1 for (i,) in off.answer)


def test_nullable_distinct_keeps_null_in_answer():
    # a computed genuine NULL is its own DISTINCT value; the final-query guard
    # reads the flag, not IS NOT NULL, so the NULL row survives
    vals = {1: None, 2: "a", 3: "a"}
    counter = EnrichmentCounter()
    v = VirtualAttribute("cat", "R", lambda r: (counter.record("cat"), vals[r["id"]])[1],
                         cost=1.0, domain_values=("a", "b"), nullable=True)
    rel = Relation("R", "id", ("id",), (v,))
    schema = Schema((rel,))
    q = Query("nd", ("R",), distinct_key=("R", "cat"), select="DISTINCT R.cat")

    def mk():
        e = Engine(); create_schema(e, schema)
        load_rows(e, rel, [{"id": i} for i in vals]); return e

    off = _exact(mk, schema, counter, q, seeds=(0, 1), batches=(1, 2))
    assert any(r[0] is None for r in off.answer)


def test_non_nullable_none_fails_loudly():
    counter = EnrichmentCounter()
    v = VirtualAttribute("val", "R", lambda r: (counter.record("val"), None)[1],
                         cost=1.0, domain_min=0, domain_max=1)
    rel = Relation("R", "id", ("id",), (v,))
    schema = Schema((rel,))
    q = Query("nn", ("R",), predicates=(Predicate("R", "val", ">", 0, is_virtual=True),),
              select="R.id")
    e = Engine(); create_schema(e, schema); load_rows(e, rel, [{"id": 1}])
    with pytest.raises(ValueError, match="not declared nullable"):
        run_offline(e, q, schema, counter)
    e.close()


# --------------------------------------------------------------------------- #
# L1: an emitted HAVING aggregate is never witness-pruned
# --------------------------------------------------------------------------- #

def test_having_aggregate_emitted_is_exact():
    # the emitted aggregate may be the tested one, in any case, or a DIFFERENT
    # aggregate over the same column; all need exact values
    for select in ("R.grp, MAX(R.val)", "R.grp, max(R.val)", "R.grp, SUM(R.val)"):
        for seed in range(4):
            rng = random.Random(seed)
            vals = {i: float(rng.randint(0, 5)) for i in range(1, 31)}
            counter = EnrichmentCounter()
            v = VirtualAttribute("val", "R", lambda r: (counter.record("val"), vals[r["id"]])[1],
                                 cost=1.0, domain_min=0, domain_max=5)
            rel = Relation("R", "id", ("id", "grp"), (v,))
            schema = Schema((rel,))
            rows = [{"id": i, "grp": i % 4} for i in vals]
            q = Query("ema", ("R",),
                      aggregate=Aggregate("R", ("grp",), "MAX", "val", ">", 3.0, True),
                      select=select)

            def mk():
                e = Engine(); create_schema(e, schema); load_rows(e, rel, rows); return e

            _exact(mk, schema, counter, q, seeds=(seed,), batches=(2, 8))
