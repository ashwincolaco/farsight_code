"""Exactness gate for the full workload (experiments section).

For every workload query and on every available backend, asserts:
  (1) Farsight's answer equals the Offline (full-materialization) ground truth,
      and Naive's answer equals it too;
  (2) enrich(Farsight) <= enrich(Naive) <= enrich(Offline).
"""

import pytest

from farsight import (
    Engine,
    EnrichmentCounter,
    run_farsight,
    run_naive,
    run_offline,
    run_operator_pipeline,
)
from farsight.database import create_schema, load_rows
from farsight.engine import _HAVE_DUCKDB
from experiments.workload import all_queries, generate_data, make_schema

BACKENDS = (["duckdb"] if _HAVE_DUCKDB else []) + ["sqlite"]
QUERIES = all_queries()
QUERY_IDS = [q.name for q in QUERIES]


def _load(engine, schema, products, reviews):
    create_schema(engine, schema, text_virtual={("PRODUCTS", "DEFECT_LEVEL")})
    load_rows(engine, schema.relation("PRODUCTS"), products)
    load_rows(engine, schema.relation("REVIEWS"), reviews)


def _run_query(backend, query, n_products=400):
    counter = EnrichmentCounter()
    schema = make_schema(counter)
    products, reviews = generate_data(n_products=n_products, seed=7)
    out = {}
    for name, fn in [("offline", run_offline), ("naive", run_naive),
                     ("operator", run_operator_pipeline), ("farsight", run_farsight)]:
        eng = Engine(backend)
        _load(eng, schema, products, reviews)
        out[name] = fn(eng, query, schema, counter)
        eng.close()
    return out


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("query", QUERIES, ids=QUERY_IDS)
def test_farsight_answer_equals_offline(backend, query):
    r = _run_query(backend, query)
    assert r["farsight"].answer == r["offline"].answer, query.name
    assert r["naive"].answer == r["offline"].answer, query.name
    assert r["operator"].answer == r["offline"].answer, query.name


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("query", QUERIES, ids=QUERY_IDS)
def test_enrichment_inequality(backend, query):
    r = _run_query(backend, query)
    # Farsight never enriches more than any baseline; OperatorPipeline (relation-
    # local pushdown but no structural/witness pruning) sits at or below Naive
    # and at or above Farsight.
    assert (r["farsight"].enrich_count
            <= r["operator"].enrich_count
            <= r["naive"].enrich_count
            <= r["offline"].enrich_count), (
        query.name,
        r["farsight"].enrich_count, r["operator"].enrich_count,
        r["naive"].enrich_count, r["offline"].enrich_count,
    )
