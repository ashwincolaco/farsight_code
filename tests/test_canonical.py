"""Exactness gate for the canonical Crisis-Triage example (Sections 2.1 / 5.5).

Asserts the paper's required result on both backends:
  - Farsight enriches exactly 2 cells (L.RISK[1001], O.SLA_RISK[1001]),
  - Naive enriches 7, Offline enriches 7 (all virtual cells),
  - all three return the identical final answer.
"""

import pytest

from farsight import (
    Engine,
    EnrichmentCounter,
    build_query,
    build_schema,
    load_canonical,
    run_farsight,
    run_naive,
    run_offline,
)
from farsight.engine import _HAVE_DUCKDB

BACKENDS = (["duckdb"] if _HAVE_DUCKDB else []) + ["sqlite"]


def _run_all(backend):
    counter = EnrichmentCounter()
    schema = build_schema(counter)
    query = build_query()
    out = {}
    for name, fn in [("offline", run_offline), ("naive", run_naive),
                     ("farsight", run_farsight)]:
        eng = Engine(backend)
        load_canonical(eng, schema)
        out[name] = fn(eng, query, schema, counter)
        eng.close()
    return out


@pytest.mark.parametrize("backend", BACKENDS)
def test_canonical_counts(backend):
    r = _run_all(backend)
    assert r["farsight"].enrich_count == 2, r["farsight"].counts
    assert r["naive"].enrich_count == 7
    assert r["offline"].enrich_count == 7


@pytest.mark.parametrize("backend", BACKENDS)
def test_canonical_enriches_exactly_1001(backend):
    r = _run_all(backend)
    # The two enriched cells are RISK on LINEITEM 1001 and SLA_RISK on ORDERS 1001.
    assert r["farsight"].counts == {"RISK": 1, "SLA_RISK": 1}


@pytest.mark.parametrize("backend", BACKENDS)
def test_canonical_answers_identical(backend):
    r = _run_all(backend)
    expected = [(1001, 24.0, 0.83, 8000.0, "High")]
    assert r["offline"].answer == expected
    assert r["naive"].answer == r["offline"].answer
    assert r["farsight"].answer == r["offline"].answer


@pytest.mark.parametrize("backend", BACKENDS)
def test_canonical_inequality(backend):
    r = _run_all(backend)
    assert (r["farsight"].enrich_count
            <= r["naive"].enrich_count
            <= r["offline"].enrich_count)
