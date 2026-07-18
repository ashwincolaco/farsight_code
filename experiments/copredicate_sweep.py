"""Mechanism sweep for the conjunctive co-predicate rule.

A two-attribute conjunctive query A=1 AND B=1 over N synthetic rows with a
deterministic mock oracle whose pass rate we vary. The co-predicate guard prunes
each attribute on the rows the other already excluded, so the saving grows as the
predicates get more selective (more rows fail one conjunct). Exact throughout.

Run: .venv/bin/python experiments/copredicate_sweep.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from farsight import Engine, EnrichmentCounter, run_farsight, run_offline
from farsight.database import create_schema, load_rows
from farsight.schema import Predicate, Query, Relation, Schema, VirtualAttribute

N = 2000


def _oracle(counter, attr, mod, thr):
    def f(row):
        counter.record(attr)
        return 1.0 if (row["id"] * mod % 100) < thr else 0.0
    return f


def main():
    print(f"conjunctive A=1 AND B=1 over N={N}; co-predicate saving vs selectivity")
    print(f"  {'pass%':>6}{'Offline':>9}{'Farsight':>10}{'saved%':>9}  exact")
    for thr in (90, 70, 50, 30, 10):
        counter = EnrichmentCounter()
        a = VirtualAttribute("a", "R", _oracle(counter, "a", 1, thr), cost=1.0, domain_min=0, domain_max=1)
        b = VirtualAttribute("b", "R", _oracle(counter, "b", 7, thr), cost=1.0, domain_min=0, domain_max=1)
        rel = Relation("R", "id", ("id",), (a, b))
        schema = Schema((rel,))
        rows = [{"id": i} for i in range(1, N + 1)]

        def mk():
            e = Engine(); create_schema(e, schema); load_rows(e, rel, rows); return e

        q = Query("conj", ("R",), predicates=(
            Predicate("R", "a", "=", 1, is_virtual=True),
            Predicate("R", "b", "=", 1, is_virtual=True)), select="R.id")
        e = mk(); counter.reset(); off = run_offline(e, q, schema, counter); e.close()
        e = mk(); counter.reset(); far = run_farsight(e, q, schema, counter, batch_size=128, seed=0); e.close()
        saved = 100 * (off.enrich_count - far.enrich_count) / off.enrich_count
        assert far.answer == off.answer
        print(f"  {thr:>5}%{off.enrich_count:>9}{far.enrich_count:>10}{saved:>8.0f}%  exact")


if __name__ == "__main__":
    main()
