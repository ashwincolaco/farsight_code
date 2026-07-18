"""The three execution strategies (Section 7 baselines + Farsight).

All three materialize virtual cells then run the user's query Q on the host
engine over the resulting state. They differ only in *which* cells they enrich:

- Offline:  enrich every virtual cell in the database (ground truth).
- Naive On-the-Fly: enrich every virtual cell that Q references on the rows the
  query scans, with no structural pruning.
- Farsight: the probe-and-prune loop of Algorithm 1.

Each returns a Result with the final answer rows and the per-attribute
enrichment counts, plus a coarse runtime breakdown.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

from .allocate import allocate_budget
from .database import fetch_row, null_pks, write_back
from .engine import Engine
from .enrichment import EnrichmentCounter
from .schema import Query, Schema, VirtualAttribute
from .sqlsynth import _real_pred_sql, render_final_query, synthesize_probe


@dataclass
class Result:
    strategy: str
    answer: list[tuple]
    enrich_count: int
    counts: dict[str, int] = field(default_factory=dict)
    iterations: int = 0
    probe_time: float = 0.0
    enrich_time: float = 0.0
    final_time: float = 0.0

    @property
    def total_time(self) -> float:
        return self.probe_time + self.enrich_time + self.final_time


def _run_final(engine: Engine, query: Query, schema: Schema) -> tuple[list[tuple], float]:
    sql = render_final_query(query, schema)
    t0 = time.perf_counter()
    rows = engine.query(sql)
    return _canonical(rows), time.perf_counter() - t0


def _canonical(rows: list[tuple]) -> list[tuple]:
    """Order-insensitive canonical form for answer comparison."""
    return sorted(rows, key=lambda r: tuple(str(x) for x in r))


def _check_domain(attr: VirtualAttribute, value) -> None:
    """Witness and threshold pruning trust the declared domain; an enriched
    value outside it would silently break exactness, so fail loudly instead.
    A genuine NULL result is allowed only when the attribute declares it."""
    if value is None:
        if not attr.nullable:
            raise ValueError(
                f"{attr.relation}.{attr.name}: enrichment returned None but the "
                f"attribute is not declared nullable")
        return
    if attr.domain_values is not None and value not in attr.domain_values:
        raise ValueError(
            f"{attr.relation}.{attr.name}: enriched value {value!r} is outside "
            f"the declared domain_values {attr.domain_values}")
    if isinstance(value, (int, float)):
        if attr.domain_min is not None and value < attr.domain_min:
            raise ValueError(
                f"{attr.relation}.{attr.name}: enriched value {value!r} is below "
                f"the declared domain_min {attr.domain_min}")
        if attr.domain_max is not None and value > attr.domain_max:
            raise ValueError(
                f"{attr.relation}.{attr.name}: enriched value {value!r} is above "
                f"the declared domain_max {attr.domain_max}")


def _enrich_cell(engine, rel, attr: VirtualAttribute, pk, counter: EnrichmentCounter):
    row = fetch_row(engine, rel, pk)
    value = attr.enrich(row)
    _check_domain(attr, value)
    write_back(engine, rel, attr.name, pk, value)
    return value


# --------------------------------------------------------------------------- #
# Offline imputation
# --------------------------------------------------------------------------- #

def run_offline(engine: Engine, query: Query, schema: Schema, counter: EnrichmentCounter) -> Result:
    counter.reset()
    t_enrich = 0.0
    for rel in schema.relations:
        for attr in rel.virtual:
            for pk in null_pks(engine, rel, attr.name):
                t0 = time.perf_counter()
                _enrich_cell(engine, rel, attr, pk, counter)
                t_enrich += time.perf_counter() - t0
    answer, t_final = _run_final(engine, query, schema)
    return Result("Offline", answer, counter.total, dict(counter.counts),
                  iterations=1, enrich_time=t_enrich, final_time=t_final)


# --------------------------------------------------------------------------- #
# Naive on-the-fly
# --------------------------------------------------------------------------- #

def run_naive(engine: Engine, query: Query, schema: Schema, counter: EnrichmentCounter) -> Result:
    """Enrich every NULL cell of every virtual attribute Q references, on all
    rows of that attribute's relation that the query scans. No structural
    pruning: we do not push real predicates or join filters under the enrichment.
    """
    counter.reset()
    t_enrich = 0.0
    for attr in query.referenced_virtual(schema):
        rel = schema.relation(attr.relation)
        for pk in null_pks(engine, rel, attr.name):
            t0 = time.perf_counter()
            _enrich_cell(engine, rel, attr, pk, counter)
            t_enrich += time.perf_counter() - t0
    answer, t_final = _run_final(engine, query, schema)
    return Result("Naive", answer, counter.total, dict(counter.counts),
                  iterations=1, enrich_time=t_enrich, final_time=t_final)


# --------------------------------------------------------------------------- #
# OperatorPipeline: in-harness MODEL of a semantic-operator execution strategy
# --------------------------------------------------------------------------- #

def run_operator_pipeline(
    engine: Engine, query: Query, schema: Schema, counter: EnrichmentCounter
) -> Result:
    """An in-harness MODEL of how a LOTUS-style semantic-operator system would
    execute the query. NOT the real LOTUS runtime (which needs its own engine and
    an LLM API); we reuse the SAME mock enrichment so call counts are directly
    comparable to Farsight.

    The execution model: a virtual predicate is a per-row ``sem_filter`` that
    calls the model once per scanned row, and a virtual join predicate is a
    ``sem_join`` over the post-real-filter nested loop. Real predicates that sit
    directly on the scanned relation are applied first (operator ordering gives
    this pushdown for free), but there is NO Phase-I witness pruning (DISTINCT /
    HAVING / Top-K) and NO structural pruning across joins (a row is enriched even
    when no join partner survives). So it enriches every virtual cell that
    survives the relation-local real predicates, and nothing less.
    """
    counter.reset()
    t_enrich = 0.0
    for attr in query.referenced_virtual(schema):
        rel = schema.relation(attr.relation)
        # relation-local real predicates the operator applies before sem_filter
        local = [p for p in query.real_predicates() if p.relation == attr.relation]
        conds = [f"COALESCE({attr.name}__m, 0) = 0"] + [_real_pred_sql(p, rel.name) for p in local]
        sql = (f"SELECT {rel.primary_key} FROM {rel.name} {rel.name} "
               f"WHERE " + " AND ".join(conds))
        for pk in engine.query_one_column(sql):
            t0 = time.perf_counter()
            _enrich_cell(engine, rel, attr, pk, counter)
            t_enrich += time.perf_counter() - t0
    answer, t_final = _run_final(engine, query, schema)
    return Result("OperatorPipeline", answer, counter.total, dict(counter.counts),
                  iterations=1, enrich_time=t_enrich, final_time=t_final)


# --------------------------------------------------------------------------- #
# Farsight: probe-and-prune loop (Algorithm 1)
# --------------------------------------------------------------------------- #

def run_farsight(
    engine: Engine,
    query: Query,
    schema: Schema,
    counter: EnrichmentCounter,
    batch_size: int = 64,
    seed: int = 0,
    allocator=allocate_budget,
) -> Result:
    counter.reset()
    rng = random.Random(seed)
    attrs = query.referenced_virtual(schema)
    costs = {a.name: a.cost for a in attrs}
    probes = {a.name: synthesize_probe(query, schema, a) for a in attrs}

    iterations = 0
    t_probe = 0.0
    t_enrich = 0.0
    while True:
        iterations += 1
        nf: dict[str, list] = {}
        for a in attrs:
            t0 = time.perf_counter()
            nf[a.name] = engine.query_one_column(probes[a.name])
            t_probe += time.perf_counter() - t0

        sizes = {a.name: len(nf[a.name]) for a in attrs}
        if all(s == 0 for s in sizes.values()):
            break

        alloc = allocator(sizes, costs, batch_size)
        for a in attrs:
            b_i = alloc[a.name]
            if b_i <= 0:
                continue
            candidates = list(nf[a.name])
            chosen = candidates if b_i >= len(candidates) else rng.sample(candidates, b_i)
            rel = schema.relation(a.relation)
            for pk in chosen:
                t0 = time.perf_counter()
                _enrich_cell(engine, rel, a, pk, counter)
                t_enrich += time.perf_counter() - t0

    answer, t_final = _run_final(engine, query, schema)
    return Result("Farsight", answer, counter.total, dict(counter.counts),
                  iterations=iterations, probe_time=t_probe,
                  enrich_time=t_enrich, final_time=t_final)


# --------------------------------------------------------------------------- #
# Static one-shot probing (the DYNAMIC loop's non-iterative ablation)
# --------------------------------------------------------------------------- #

def run_static(
    engine: Engine, query: Query, schema: Schema, counter: EnrichmentCounter
) -> Result:
    """STATIC probing: synthesize each attribute's probe ONCE against the INITIAL
    state, enrich every cell it returns, then run the query. No re-probing.

    This is the one-shot ablation of the DYNAMIC ``run_farsight`` loop. Both run
    the same probe synthesis, so they agree on the answer; they differ only in
    whether witnesses produced by enriching some cells are allowed to prune others
    before those others are enriched. Static computes nf once, against the
    witnesses present before any query-time enrichment, so it cannot benefit from
    witnesses that only emerge mid-run. Dynamic re-probes after each batch and so
    enriches the same set or strictly fewer (never more).
    """
    counter.reset()
    attrs = query.referenced_virtual(schema)
    probes = {a.name: synthesize_probe(query, schema, a) for a in attrs}

    t_probe = 0.0
    t_enrich = 0.0
    for a in attrs:
        t0 = time.perf_counter()
        nf = engine.query_one_column(probes[a.name])
        t_probe += time.perf_counter() - t0
        rel = schema.relation(a.relation)
        for pk in nf:
            t0 = time.perf_counter()
            _enrich_cell(engine, rel, a, pk, counter)
            t_enrich += time.perf_counter() - t0

    answer, t_final = _run_final(engine, query, schema)
    return Result("Static", answer, counter.total, dict(counter.counts),
                  iterations=1, probe_time=t_probe,
                  enrich_time=t_enrich, final_time=t_final)
