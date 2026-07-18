"""Exactness gate for the warm-cache regime (partially materialized state).

Pre-materializing a fraction p of virtual cells with their TRUE value must not
change any query's answer (every strategy still equals the Offline ground truth)
and must only ever REDUCE Farsight's enrichment calls (more witnesses -> more
pruning). Checked on every available backend, for each query class and each p.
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
from farsight.database import create_schema, load_rows, seed_cache
from farsight.engine import _HAVE_DUCKDB
from experiments.workload import all_queries, generate_data, make_schema

BACKENDS = (["duckdb"] if _HAVE_DUCKDB else []) + ["sqlite"]
QUERIES = all_queries()
QUERY_IDS = [q.name for q in QUERIES]
P_VALUES = [0.0, 0.5, 0.9]


def _load(engine, schema, products, reviews):
    create_schema(engine, schema, text_virtual={("PRODUCTS", "DEFECT_LEVEL")})
    load_rows(engine, schema.relation("PRODUCTS"), products)
    load_rows(engine, schema.relation("REVIEWS"), reviews)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("query", QUERIES, ids=QUERY_IDS)
@pytest.mark.parametrize("p", P_VALUES)
def test_warmcache_exact_and_monotone(backend, query, p):
    counter = EnrichmentCounter()
    schema = make_schema(counter)
    products, reviews = generate_data(n_products=300, seed=7)
    res = {}
    for name, fn in [("offline", run_offline), ("naive", run_naive),
                     ("operator", run_operator_pipeline), ("farsight", run_farsight)]:
        eng = Engine(backend)
        _load(eng, schema, products, reviews)
        seed_cache(eng, schema, p, seed=7)
        res[name] = fn(eng, query, schema, counter)
        eng.close()
    for name in res:
        assert res[name].answer == res["offline"].answer, (query.name, p, name)
    assert (res["farsight"].enrich_count
            <= res["operator"].enrich_count
            <= res["naive"].enrich_count)
