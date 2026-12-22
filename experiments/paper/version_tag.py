"""A version tag resets a revised attribute automatically (Section 7.5).

Synthetic workload (experiments/workload.py, 2,000 products, 4,895 reviews),
B = 64, seed 7, run_farsight's default allocator. Both virtual attributes
declare a version; NEGATIVITY is then revised to the different deterministic
function of experiments/studies/invalidation.py (_revised_negativity_value)
under a new version string. On one engine:

  1. cold join under v1                       (records v1 in the catalog)
  2. the same join again under v1             (versions match: nothing reset)
  3. the join under the revised NEGATIVITY    (run_farsight sees v2 != v1, resets
                                               the column, records v2, re-enriches)
  4. the HAVING query under the revised NEGATIVITY on a second engine that ran
     only the cold join under v1

Controls: the manual path (invalidate_attribute, then the revised function with
no version strings) must cost exactly the same; without version strings the
revised function is never called and the stale answer comes back; every
versioned answer is asserted equal to run_offline's under the revised function
on a fresh engine. The reset itself (sync_versions) is timed on its own.

Run:  .venv/bin/python experiments/paper/version_tag.py
Out:  results/paper/version_tag.json
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import replace

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from farsight import Engine, EnrichmentCounter, Schema, run_farsight, run_offline  # noqa: E402
from farsight.database import create_schema, load_rows  # noqa: E402
from farsight.invalidate import VERSION_CATALOG, invalidate_attribute, sync_versions  # noqa: E402
from experiments.studies.invalidation import _revised_negativity_value  # noqa: E402
from experiments.workload import generate_data, having_query, join_query, make_schema  # noqa: E402

OUT = os.path.join(ROOT, "results", "paper", "version_tag.json")
B, SEED = 64, 7
V_DEFECT = "fn=workload._defect_value;model=mock;v1"
V_NEG1 = "fn=workload._negativity_value;model=mock;v1"
V_NEG2 = "fn=invalidation._revised_negativity_value;model=mock;v2"


def with_versions(schema, counter, neg_version, defect_version, revised):
    rels = []
    for rel in schema.relations:
        attrs = []
        for a in rel.virtual:
            if a.name == "NEGATIVITY":
                fn = a.enrich
                if revised:
                    def fn(row, _c=counter):
                        _c.record("NEGATIVITY")
                        return _revised_negativity_value(row)
                a = replace(a, enrich=fn, version=neg_version)
            else:
                a = replace(a, version=defect_version)
            attrs.append(a)
        rels.append(replace(rel, virtual=tuple(attrs)))
    return Schema(tuple(rels))


def main():
    t_all = time.perf_counter()
    counter = EnrichmentCounter()
    base = make_schema(counter)
    prods, revs = generate_data(n_products=2000, seed=SEED)
    s_v1 = with_versions(base, counter, V_NEG1, V_DEFECT, revised=False)
    s_v2 = with_versions(base, counter, V_NEG2, V_DEFECT, revised=True)
    s_plain_rev = with_versions(base, counter, None, None, revised=True)

    def fresh(schema):
        e = Engine()
        create_schema(e, schema, text_virtual={("PRODUCTS", "DEFECT_LEVEL")})
        load_rows(e, schema.relation("PRODUCTS"), prods)
        load_rows(e, schema.relation("REVIEWS"), revs)
        return e

    def offline(schema, q):
        e = fresh(schema)
        r = run_offline(e, q, schema, counter)
        e.close()
        return r

    def far(e, schema, q):
        t0 = time.perf_counter()
        r = run_farsight(e, q, schema, counter, batch_size=B, seed=SEED)
        return r, time.perf_counter() - t0

    def rec(r, wall):
        return {"cells": r.enrich_count, "per_attr": dict(r.counts),
                "iterations": r.iterations, "answer_rows": len(r.answer),
                "wall_s": round(wall, 3)}

    def catalog(e):
        return sorted(e.query(f"SELECT relation, attribute, version FROM {VERSION_CATALOG}"))

    jq, hq = join_query(), having_query()
    off_j1, off_j2, off_h2 = offline(s_v1, jq), offline(s_v2, jq), offline(s_v2, hq)
    assert off_j1.answer != off_j2.answer, "the revision must change the join's answer"

    # ---- the session ----
    e = fresh(s_v1)
    r1, w1 = far(e, s_v1, jq)
    cat1 = catalog(e)
    r2, w2 = far(e, s_v1, jq)
    r3, w3 = far(e, s_v2, jq)
    cat3 = catalog(e)
    e.close()
    assert r1.answer == off_j1.answer and r2.answer == off_j1.answer
    assert r2.enrich_count == 0
    assert r3.answer == off_j2.answer, "versioned rerun != Offline under the revised function"

    e = fresh(s_v1)
    far(e, s_v1, jq)
    r4, w4 = far(e, s_v2, hq)
    e.close()
    assert r4.answer == off_h2.answer, "versioned HAVING != Offline under the revised function"

    # ---- controls ----
    e = fresh(s_v1)
    far(e, s_v1, jq)
    t0 = time.perf_counter()
    reset = sync_versions(e, s_v2, jq.referenced_virtual(s_v2))
    t_sync = time.perf_counter() - t0
    e.close()

    e = fresh(s_plain_rev)
    far(e, base, jq)
    invalidate_attribute(e, base.relation("REVIEWS"), "NEGATIVITY")
    m3, _ = far(e, s_plain_rev, jq)
    e.close()
    e = fresh(s_plain_rev)
    far(e, base, jq)
    invalidate_attribute(e, base.relation("REVIEWS"), "NEGATIVITY")
    m4, _ = far(e, s_plain_rev, hq)
    e.close()
    assert (m3.enrich_count, dict(m3.counts), m3.iterations) == \
        (r3.enrich_count, dict(r3.counts), r3.iterations)
    assert (m4.enrich_count, dict(m4.counts), m4.iterations) == \
        (r4.enrich_count, dict(r4.counts), r4.iterations)

    e = fresh(s_plain_rev)
    far(e, base, jq)
    stale, _ = far(e, s_plain_rev, jq)
    e.close()

    e = fresh(s_v2)
    cold_j2, wc = far(e, s_v2, jq)
    e.close()
    e = fresh(s_v2)
    cold_h2, wh = far(e, s_v2, hq)
    e.close()

    out = {
        "workload": "experiments/workload.py, 2,000 products, 4,895 reviews",
        "batch_size": B, "seed": SEED,
        "allocator": "run_farsight default (rate rank)",
        "versions": {"DEFECT_LEVEL": V_DEFECT, "NEGATIVITY_before": V_NEG1,
                     "NEGATIVITY_after": V_NEG2},
        "session": {
            "1_cold_join_v1": rec(r1, w1), "catalog_after_1": cat1,
            "2_join_again_v1": rec(r2, w2),
            "3_join_after_revision_v2": rec(r3, w3), "catalog_after_3": cat3,
            "4_having_after_revision_v2_on_engine_warmed_by_the_v1_join": rec(r4, w4),
        },
        "cold_under_v2": {"join": rec(cold_j2, wc), "having": rec(cold_h2, wh)},
        "offline": {"join_v1": off_j1.enrich_count, "join_v2": off_j2.enrich_count,
                    "having_v2": off_h2.enrich_count},
        "controls": {
            "manual_invalidate_attribute_then_revised_join": rec(m3, 0.0),
            "manual_invalidate_attribute_then_revised_having": rec(m4, 0.0),
            "manual_equals_versioned": True,
            "sync_versions_alone_seconds": round(t_sync, 6),
            "sync_versions_reset": reset,
            "no_version_strings_revised_join": {
                **rec(stale, 0.0),
                "answer_equals_offline_under_revised_function": stale.answer == off_j2.answer,
                "answer_equals_offline_under_original_function": stale.answer == off_j1.answer,
            },
        },
        "assertions": ("versioned runs 1-4 equal run_offline on a fresh engine under the "
                       "function in force; the versioned and manual paths cost the same "
                       "cells, per attribute, and iterations"),
        "wall_s": round(time.perf_counter() - t_all, 1),
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["session"], indent=1))
    print(json.dumps(out["controls"], indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
