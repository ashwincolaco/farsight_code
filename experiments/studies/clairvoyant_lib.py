"""Shared machinery for the certificate column of Table 3.

Two metrics per query:

(a) HINDSIGHT REDUNDANCY. Run Farsight in the paper configuration, record the
    set of cells it enriched, then materialize the whole database (Offline).
    For each enriched cell c, set c back to missing (value NULL, flag 0), run
    c's attribute's probe against that otherwise-complete state, and see whether
    c's primary key comes back. If it does not, c's value never influenced the
    answer given the final state: c is hindsight-redundant.

(b) MINIMUM CERTIFICATE. The smallest set of cells whose final values alone
    prove the answer, computed per query shape from the Offline state. The
    formula used for each query is recorded alongside the number.

Nothing here modifies the existing harnesses or the farsight package: the
recorder rebuilds the Schema with wrapped enrichment functions using
dataclasses.replace, which leaves names, costs and domains untouched.
"""

from __future__ import annotations

import dataclasses
import random
import time

from farsight.schema import Relation, Schema
from farsight.sqlsynth import synthesize_probe


# --------------------------------------------------------------------------- #
# Recording which cells Farsight enriched
# --------------------------------------------------------------------------- #

class CellRecorder:
    """Wraps every virtual attribute's enrich function so each call appends
    (relation, attribute, primary key). Recording is off unless ``on`` is True,
    so Offline / Naive runs sharing the same schema do not pollute the set."""

    def __init__(self):
        self.cells: list[tuple[str, str, object]] = []
        self.on = False

    def wrap(self, schema: Schema) -> Schema:
        rels = []
        for rel in schema.relations:
            vs = tuple(dataclasses.replace(v, enrich=self._wrap(rel, v))
                       for v in rel.virtual)
            rels.append(dataclasses.replace(rel, virtual=vs))
        return Schema(tuple(rels))

    def _wrap(self, rel: Relation, v):
        orig = v.enrich
        pk = rel.primary_key
        rname, vname = rel.name, v.name

        def f(row, _orig=orig, _pk=pk, _r=rname, _v=vname):
            if self.on:
                self.cells.append((_r, _v, row[_pk]))
            return _orig(row)
        return f

    def reset(self):
        self.cells = []


# --------------------------------------------------------------------------- #
# (a) hindsight redundancy
# --------------------------------------------------------------------------- #

def hindsight_redundancy(engine, query, schema, cells, seed: int = 7,
                         budget_s: float = 1200.0, sample_floor: int = 2000,
                         probe_overrides: dict | None = None,
                         progress_every: int = 250, label: str = ""):
    """``engine`` must hold the FULLY MATERIALIZED (Offline) state of the same
    data Farsight ran on. ``cells`` is the list of (relation, attr, pk) Farsight
    enriched. Returns a dict of counts.

    Cost control: we time the first 40 cells; if finishing all of them would take
    longer than ``budget_s``, we fall back to a uniform random sample (seed
    ``seed``) of max(sample_floor, whatever fits in the budget) cells.
    """
    probes = {}
    attrs = {}
    for rname, vname, _ in cells:
        if (rname, vname) in probes:
            continue
        attr = schema.virtual_attribute(rname, vname)
        attrs[(rname, vname)] = attr
        probes[(rname, vname)] = (probe_overrides or {}).get(
            (rname, vname), synthesize_probe(query, schema, attr))

    uniq = sorted(set(cells), key=lambda c: (c[0], c[1], str(c[2])))
    order = list(uniq)

    def one(cell):
        rname, vname, pk = cell
        rel = schema.relation(rname)
        pkc = rel.primary_key
        cur = engine.query(
            f"SELECT {vname} FROM {rname} WHERE {pkc} = ?", (pk,))[0][0]
        engine.execute(
            f"UPDATE {rname} SET {vname} = NULL, {vname}__m = 0 WHERE {pkc} = ?", (pk,))
        got = engine.query_one_column(probes[(rname, vname)])
        engine.execute(
            f"UPDATE {rname} SET {vname} = ?, {vname}__m = 1 WHERE {pkc} = ?", (cur, pk))
        return pk in got

    t0 = time.perf_counter()
    probe_n = min(40, len(order))
    results = [one(c) for c in order[:probe_n]]
    per_cell = (time.perf_counter() - t0) / max(probe_n, 1)
    est_total = per_cell * len(order)

    sampled = False
    sample_n = len(order)
    if est_total > budget_s and len(order) > sample_floor:
        sample_n = max(sample_floor, int(budget_s / per_cell))
        sample_n = min(sample_n, len(order))
        sampled = True
        rng = random.Random(seed)
        order = rng.sample(uniq, sample_n)
        results = []
        print(f"  [{label}] {len(uniq)} cells x {per_cell*1000:.1f} ms/cell "
              f"= {est_total:.0f}s > {budget_s:.0f}s budget; sampling {sample_n} "
              f"(seed {seed})", flush=True)
        t0 = time.perf_counter()

    for i, c in enumerate(order[len(results):], start=len(results)):
        results.append(one(c))
        if progress_every and (i + 1) % progress_every == 0:
            print(f"  [{label}] hindsight {i+1}/{len(order)} "
                  f"({time.perf_counter()-t0:.0f}s)", flush=True)

    necessary = sum(1 for r in results if r)
    redundant = len(results) - necessary
    return {
        "enriched_cells_total": len(cells),
        "enriched_cells_unique": len(uniq),
        "evaluated": len(results),
        "sampled": sampled,
        "sample_seed": seed if sampled else None,
        "hindsight_necessary": necessary,
        "hindsight_redundant": redundant,
        "hindsight_redundant_fraction": redundant / len(results) if results else None,
        "ms_per_cell": round(per_cell * 1000, 3),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def scalar(engine, sql):
    return engine.query(sql)[0][0]
