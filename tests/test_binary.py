"""Exactness gate for the binary-predicate decomposition (Section 4).

For the CPU / Motherboard ``compatible`` predicate, on every available backend:
  (a) the DECOMPOSED strategy (unary probe machinery + relational conjunction)
      returns the IDENTICAL set of compatible pairs as the DIRECT-BINARY
      cross-product baseline, and
  (b) the decomposed strategy makes far fewer model calls than the cross-product
      (O(|R|+|S|) unary calls vs O(|R|*|S|) binary calls).
"""

import pytest

from farsight import binary as B
from farsight.engine import Engine, _HAVE_DUCKDB
from farsight.enrichment import EnrichmentCounter

BACKENDS = (["duckdb"] if _HAVE_DUCKDB else []) + ["sqlite"]


def _run(backend, n_cpu=60, n_mb=60):
    counter = EnrichmentCounter()
    schema = B.make_schema(counter)
    binp = B.build_binary_predicate(counter)
    decomp = B.build_decomposition(schema, binp)
    cpus, mbs = B.generate_data(n_cpu=n_cpu, n_mb=n_mb, seed=11)

    e = Engine(backend); B.load_db(e, schema, cpus, mbs)
    dec = B.run_decomposed(e, decomp, schema, counter); e.close()
    e = Engine(backend); B.load_db(e, schema, cpus, mbs)
    dirb = B.run_direct_binary(e, decomp, schema, counter); e.close()
    return dec, dirb


@pytest.mark.parametrize("backend", BACKENDS)
def test_decomposed_matches_direct_binary(backend):
    dec, dirb = _run(backend)
    assert dec.answer == dirb.answer
    assert len(dec.answer) > 0  # the dataset has compatible pairs


@pytest.mark.parametrize("backend", BACKENDS)
def test_decomposed_far_fewer_calls(backend):
    dec, dirb = _run(backend)
    # unary cost is O(|R|+|S|); binary cost is O(|R|*|S|): a large gap.
    assert dec.enrich_count < dirb.enrich_count
    assert dec.enrich_count * 4 < dirb.enrich_count


@pytest.mark.parametrize("backend", BACKENDS)
def test_decomposed_counts_are_unary_only(backend):
    dec, dirb = _run(backend)
    assert set(dec.counts) == {"c.socket", "c.power_req",
                               "m.socket", "m.power_supply"}
    assert set(dirb.counts) == {"compatible"}
