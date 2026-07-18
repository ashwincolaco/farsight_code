"""Unit tests for budget allocation (Equation 2) and probe synthesis structure."""

from farsight import allocate_budget, build_query, build_schema, synthesize_probe
from farsight.allocate import allocate_round_robin
from farsight.enrichment import EnrichmentCounter


def test_allocation_sums_to_budget_when_capacity_allows():
    sizes = {"A": 100, "B": 100}
    costs = {"A": 1.0, "B": 1.0}
    alloc = allocate_budget(sizes, costs, B=10)
    assert sum(alloc.values()) == 10
    assert alloc["A"] == alloc["B"] == 5


def test_allocation_favors_cheaper_attribute():
    # equal pending counts, B is twice as expensive -> A gets more budget
    sizes = {"A": 100, "B": 100}
    costs = {"A": 1.0, "B": 2.0}
    alloc = allocate_budget(sizes, costs, B=12)
    assert alloc["A"] > alloc["B"]
    assert sum(alloc.values()) == 12


def test_allocation_caps_at_pending_count():
    sizes = {"A": 2, "B": 100}
    costs = {"A": 1.0, "B": 1.0}
    alloc = allocate_budget(sizes, costs, B=50)
    assert alloc["A"] <= 2
    assert sum(alloc.values()) == 50


def test_allocation_zero_when_no_candidates():
    alloc = allocate_budget({"A": 0, "B": 0}, {"A": 1.0, "B": 1.0}, B=10)
    assert alloc == {"A": 0, "B": 0}


def test_round_robin_splits_equally_and_respects_caps():
    # cost-blind: equal split regardless of cost, capped at pending counts.
    alloc = allocate_round_robin({"A": 100, "B": 100}, {"A": 1.0, "B": 8.0}, B=10)
    assert alloc["A"] == alloc["B"] == 5
    capped = allocate_round_robin({"A": 2, "B": 100}, {"A": 1.0, "B": 1.0}, B=20)
    assert capped["A"] <= 2
    assert sum(capped.values()) == 20


def test_probe_pushes_real_predicate_and_closure():
    counter = EnrichmentCounter()
    schema = build_schema(counter)
    query = build_query()
    risk = schema.virtual_attribute("LINEITEM", "RISK")
    sql = synthesize_probe(query, schema, risk)
    # missing-cell guard, closure semi-join to ORDERS, and the lifted real predicate.
    assert "COALESCE(LINEITEM.RISK__m, 0) = 0" in sql
    assert "EXISTS" in sql and "ORDERS" in sql
    assert "TOTALPRICE > 5000" in sql
