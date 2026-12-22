"""Unit tests for the rate-rank allocators (the
default), version tags, the post-saturation domain audit, and the
declaration-time conformance check."""

from __future__ import annotations

import itertools
import operator
import random

import pytest

from farsight import (
    Engine, EnrichmentCounter, Predicate, Query, Relation, Schema, VirtualAttribute,
    check_conformance, run_farsight, run_offline,
)
from farsight.allocate import RateRankAllocator, RateRankPerCostAllocator
from farsight.database import create_schema, load_rows
from farsight.invalidate import VERSION_CATALOG

BACKENDS = ["duckdb", "sqlite"]


# --------------------------------------------------------------------------- #
# Rate rank
# --------------------------------------------------------------------------- #

def test_rate_rank_first_call_splits_evenly_by_name():
    alloc = RateRankAllocator()
    assert alloc({"b": 10, "a": 10, "c": 10}, {"a": 1, "b": 1, "c": 1}, 8) == \
        {"b": 3, "a": 3, "c": 2}
    # a share above an attribute's pending count is capped, not passed on
    assert RateRankAllocator()({"a": 1, "b": 100}, {"a": 1, "b": 1}, 10) == {"a": 1, "b": 5}


def test_rate_rank_gives_the_batch_to_the_highest_observed_rate():
    alloc = RateRankAllocator()
    costs = {"a": 1.0, "b": 1.0}
    assert alloc({"a": 100, "b": 100}, costs, 10) == {"a": 5, "b": 5}
    # a dropped 10 (5 its own), b dropped 40 (5 its own): b's extra 35 is
    # released by a, a's extra 5 by b -> rate(a) = 35/5, rate(b) = 5/5
    assert alloc({"a": 90, "b": 60}, costs, 10) == {"a": 10, "b": 0}
    assert alloc.rates == {"a": 7.0, "b": 1.0}


def test_rate_rank_ties_break_by_smaller_probe_then_name():
    alloc = RateRankAllocator()
    alloc.rates = {"a": 1.0, "b": 1.0, "c": 1.0}
    alloc._prev_sizes = None            # no new observation on this call
    assert alloc({"a": 9, "b": 4, "c": 4}, {}, 3) == {"a": 0, "b": 3, "c": 0}
    assert RateRankAllocator()({"a": 0, "b": 0}, {}, 10) == {"a": 0, "b": 0}


def test_rate_rank_per_cost_splits_by_inverse_cost_then_ranks_rate_per_cost():
    alloc = RateRankPerCostAllocator()
    costs = {"a": 1.0, "b": 4.0}
    assert alloc({"a": 100, "b": 100}, costs, 10) == {"a": 8, "b": 2}
    alloc.rates = {"a": 2.0, "b": 4.0}
    alloc._prev_sizes = None
    # rate per cost: a 2.0, b 1.0
    assert alloc({"a": 50, "b": 50}, costs, 10) == {"a": 10, "b": 0}
    unit = {"a": 1.0, "b": 1.0}
    assert RateRankPerCostAllocator()({"a": 7, "b": 7}, unit, 9) == \
        RateRankAllocator()({"a": 7, "b": 7}, unit, 9)


def _conjunction_case(backend="duckdb"):
    counter = EnrichmentCounter()
    rng = random.Random(3)
    av = {i: int(rng.random() < 0.3) for i in range(1, 301)}
    bv = {i: int(rng.random() < 0.7) for i in range(1, 301)}
    a = VirtualAttribute("a", "R", lambda r: (counter.record("a"), av[r["id"]])[1],
                         domain_min=0, domain_max=1)
    b = VirtualAttribute("b", "R", lambda r: (counter.record("b"), bv[r["id"]])[1],
                         domain_min=0, domain_max=1)
    rel = Relation("R", "id", ("id", "g"), (a, b))
    schema = Schema((rel,))
    rows = [{"id": i, "g": i % 4} for i in range(1, 301)]
    q = Query("conj", ("R",), predicates=(
        Predicate("R", "g", "!=", 0, is_virtual=False),
        Predicate("R", "a", "=", 1, is_virtual=True),
        Predicate("R", "b", "=", 1, is_virtual=True)), select="R.id")

    def mk():
        e = Engine(backend); create_schema(e, schema); load_rows(e, rel, rows); return e
    return mk, schema, counter, q


def test_run_farsight_defaults_to_a_fresh_rate_rank():
    mk, schema, counter, q = _conjunction_case()
    e = mk(); off = run_offline(e, q, schema, counter); e.close()
    runs = []
    for allocator in (None, RateRankAllocator(), None):
        e = mk()
        r = run_farsight(e, q, schema, counter, batch_size=16, seed=1, allocator=allocator)
        e.close()
        assert r.answer == off.answer
        runs.append((r.enrich_count, dict(r.counts), r.iterations))
    assert runs[0] == runs[1] == runs[2]


# --------------------------------------------------------------------------- #
# Version tags
# --------------------------------------------------------------------------- #

def _labelled(counter, version, fn):
    return VirtualAttribute("lab", "R", lambda r: (counter.record("lab"), fn(r["x"]))[1],
                            domain_min=0, domain_max=1, version=version)


def _version_case(backend, version_a, version_b):
    counter = EnrichmentCounter()
    v1 = _labelled(counter, version_a, lambda x: int(x % 3 == 0))
    v2 = _labelled(counter, version_b, lambda x: int(x % 5 == 0))
    rows = [{"id": i, "x": i * 7 % 101} for i in range(1, 61)]
    q = Query("sel", ("R",), predicates=(Predicate("R", "lab", "=", 1, is_virtual=True),),
              select="R.id")

    def schema_of(attr):
        return Schema((Relation("R", "id", ("id", "x"), (attr,)),))

    def mk(schema):
        e = Engine(backend)
        create_schema(e, schema)
        load_rows(e, schema.relation("R"), rows)
        return e
    return counter, schema_of(v1), schema_of(v2), q, mk


@pytest.mark.parametrize("backend", BACKENDS)
def test_version_tag_resets_a_revised_attribute(backend):
    counter, s1, s2, q, mk = _version_case(backend, "fn=mod3;model=m1", "fn=mod5;model=m1")
    e2 = mk(s2); off2 = run_offline(e2, q, s2, counter); e2.close()
    e1 = mk(s1); off1 = run_offline(e1, q, s1, counter); e1.close()
    assert off1.answer != off2.answer

    e = mk(s1)
    r1 = run_farsight(e, q, s1, counter, batch_size=8, seed=0)
    assert r1.answer == off1.answer and r1.enrich_count == 60
    assert e.query(f"SELECT version FROM {VERSION_CATALOG}") == [("fn=mod3;model=m1",)]
    r1b = run_farsight(e, q, s1, counter, batch_size=8, seed=0)      # same version
    assert r1b.enrich_count == 0 and r1b.answer == off1.answer
    r2 = run_farsight(e, q, s2, counter, batch_size=8, seed=0)       # revised function
    assert r2.enrich_count == 60 and r2.answer == off2.answer
    assert e.query(f"SELECT version FROM {VERSION_CATALOG}") == [("fn=mod5;model=m1",)]
    e.close()


@pytest.mark.parametrize("backend", BACKENDS)
def test_without_a_version_nothing_is_recorded_or_reset(backend):
    counter, s1, s2, q, mk = _version_case(backend, None, None)
    e1 = mk(s1); off1 = run_offline(e1, q, s1, counter); e1.close()
    e = mk(s1)
    run_farsight(e, q, s1, counter, batch_size=8, seed=0)
    r = run_farsight(e, q, s2, counter, batch_size=8, seed=0)
    # the revised function is never called: the stale cells answer, as before
    assert r.enrich_count == 0 and r.answer == off1.answer
    with pytest.raises(Exception):
        e.query(f"SELECT COUNT(*) FROM {VERSION_CATALOG}")
    e.close()


# --------------------------------------------------------------------------- #
# Post-saturation domain audit
# --------------------------------------------------------------------------- #

def _rare_case(declared, rare_passes_filter=True):
    counter = EnrichmentCounter()
    vals = {i: ("a" if i % 2 else "b") for i in range(1, 201)}
    vals[150] = "c"                                   # one rare value
    topic = VirtualAttribute("topic", "D",
                             lambda r: (counter.record("topic"), vals[r["id"]])[1],
                             domain_values=declared)
    rel = Relation("D", "id", ("id", "keep"), (topic,))
    schema = Schema((rel,))
    rows = [{"id": i, "keep": 0 if (i == 150 and not rare_passes_filter) else 1}
            for i in range(1, 201)]
    q = Query("distinct", ("D",), predicates=(Predicate("D", "keep", "=", 1, is_virtual=False),),
              distinct_key=("D", "topic"), select="DISTINCT D.topic")

    def mk():
        e = Engine(); create_schema(e, schema); load_rows(e, rel, rows); return e
    return mk, schema, counter, q


def test_audit_off_returns_the_silent_answer_and_on_raises_the_domain_error():
    mk, schema, counter, q = _rare_case(("a", "b"))
    e = mk()
    r = run_farsight(e, q, schema, counter, batch_size=8, seed=0)
    e.close()
    assert [t[0] for t in r.answer] == ["a", "b"] and r.audit_cells == 0
    e = mk()
    with pytest.raises(ValueError, match="outside the declared domain_values"):
        run_farsight(e, q, schema, counter, batch_size=8, seed=0, audit_k=1000)
    e.close()


def test_audit_reads_only_surviving_cells_and_never_writes_back():
    # the rare value sits on a row the real predicate removes: never audited
    mk, schema, counter, q = _rare_case(("a", "b"), rare_passes_filter=False)
    e = mk()
    r = run_farsight(e, q, schema, counter, batch_size=8, seed=0, audit_k=1000)
    e.close()
    loop_cells = r.enrich_count - r.audit_cells
    assert r.audit_cells == 199 - loop_cells        # every surviving missing cell
    assert [t[0] for t in r.answer] == ["a", "b"]
    # correct domain: the audit costs k cells, writes none, changes nothing
    mk, schema, counter, q = _rare_case(("a", "b", "c"))
    e = mk(); off = run_offline(e, q, schema, counter); e.close()
    e = mk()
    plain = run_farsight(e, q, schema, counter, batch_size=8, seed=0)
    e.close()
    e = mk()
    r = run_farsight(e, q, schema, counter, batch_size=8, seed=0, audit_k=10)
    written = e.query("SELECT COUNT(*) FROM D WHERE topic__m = 1")[0][0]
    e.close()
    assert r.answer == off.answer == plain.answer
    assert r.audit_cells == 10 and r.enrich_count == plain.enrich_count + 10
    assert written == plain.enrich_count


# --------------------------------------------------------------------------- #
# Conformance check
# --------------------------------------------------------------------------- #

def _reviews():
    return [{"id": i, "s": "pos" if (i * 7) % 3 else "neg"} for i in range(1, 41)]


def test_conformance_agrees_on_a_faithful_decomposition():
    pairs = list(itertools.combinations(_reviews(), 2))
    agreement, dis = check_conformance(
        pairs, lambda l, r: l["s"] != r["s"], lambda r: r["s"], lambda r: r["s"],
        operator.ne, k=100, seed=7)
    assert agreement == 1.0 and dis == []


def test_conformance_reports_the_disagreeing_pairs_of_the_harness_sample():
    pairs = list(itertools.combinations(_reviews(), 2))
    calls = {"left": 0}

    def left_fn(r):
        calls["left"] += 1
        return r["s"]

    def pair_fn(l, r):          # unfaithful whenever the left review id is a multiple of 5
        return l["s"] != r["s"] and l["id"] % 5 != 0

    agreement, dis = check_conformance(pairs, pair_fn, left_fn, lambda r: r["s"],
                                       operator.ne, k=150, seed=7)
    sample = random.Random(7).sample(pairs, 150)
    expected = [(l, r, False, True) for l, r in sample
                if l["s"] != r["s"] and l["id"] % 5 == 0]
    assert dis == expected and expected
    assert agreement == (150 - len(expected)) / 150
    assert calls["left"] == len({id(l) for l, _ in sample})   # one value per row
    everything, _ = check_conformance(pairs, pair_fn, left_fn, lambda r: r["s"],
                                      operator.ne, k=10 ** 6)
    assert everything < 1.0
