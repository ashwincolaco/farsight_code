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
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .allocate import RateRankAllocator, allocate_budget  # noqa: F401 (harnesses import allocate_budget from here)
from .database import fetch_row, null_pks, write_back, write_back_many
from .engine import Engine
from .enrichment import EnrichmentCounter
from .invalidate import sync_versions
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
    # finer split of enrich_time (fetch input row / run f_A / UPDATE write-back)
    fetch_time: float = 0.0
    model_time: float = 0.0
    writeback_time: float = 0.0
    # cells enriched by the post-saturation domain audit (run_farsight audit_k);
    # included in enrich_count, never written back
    audit_cells: int = 0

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
    value, _t = _enrich_cell_timed(engine, rel, attr, pk, counter)
    return value


def _enrich_cell_timed(engine, rel, attr: VirtualAttribute, pk, counter: EnrichmentCounter):
    """Enrich one cell; also return (fetch, model, write-back) seconds."""
    t0 = time.perf_counter()
    row = fetch_row(engine, rel, pk)
    t1 = time.perf_counter()
    value = attr.enrich(row)
    t2 = time.perf_counter()
    _check_domain(attr, value)
    write_back(engine, rel, attr.name, pk, value)
    t3 = time.perf_counter()
    return value, (t1 - t0, t2 - t1, t3 - t2)


def _enrich_batch(engine, rel, attr: VirtualAttribute, pks, counter: EnrichmentCounter):
    """Enrich the given cells and write them back with one batched UPDATE
    (Section 6.2). Returns (fetch, model, write-back) seconds. The domain check
    runs per value before anything is written, so a violation aborts the batch
    unwritten, as a rejected write should."""
    t_fetch = t_model = 0.0
    pairs = []
    for pk in pks:
        t0 = time.perf_counter()
        row = fetch_row(engine, rel, pk)
        t1 = time.perf_counter()
        value = attr.enrich(row)
        t2 = time.perf_counter()
        _check_domain(attr, value)
        pairs.append((pk, value))
        t_fetch += t1 - t0
        t_model += t2 - t1
    t0 = time.perf_counter()
    write_back_many(engine, rel, attr.name, pairs)
    return t_fetch, t_model, time.perf_counter() - t0


WRITE_CHUNK = 512  # cells per batched UPDATE in the eager strategies


def audit_sample(engine, query: Query, schema: Schema, attr: VirtualAttribute,
                 k: int, rng: random.Random) -> list[tuple]:
    """Post-saturation domain audit: draw k cells uniformly from the cells of
    ``attr`` that are still missing on rows passing the query's real
    predicates on that relation (all of them when at most k remain), and
    enrich them. Values are NOT written back, so the materialized state and the
    answer are untouched; each call is counted. Returns (pk, value) pairs in
    draw order. ``run_farsight(audit_k=k)`` checks each against the declared
    domain."""
    rel = schema.relation(attr.relation)
    conds = [f"COALESCE({rel.name}.{attr.flag}, 0) = 0"]
    conds += [_real_pred_sql(p, rel.name) for p in query.real_predicates()
              if p.relation == rel.name]
    pks = sorted(engine.query_one_column(
        f"SELECT {rel.name}.{rel.primary_key} FROM {rel.name} {rel.name} "
        f"WHERE " + " AND ".join(conds)))
    sample = pks if k >= len(pks) else rng.sample(pks, k)
    return [(pk, attr.enrich(fetch_row(engine, rel, pk))) for pk in sample]


# --------------------------------------------------------------------------- #
# Offline imputation
# --------------------------------------------------------------------------- #

def run_offline(engine: Engine, query: Query, schema: Schema, counter: EnrichmentCounter) -> Result:
    counter.reset()
    t_enrich = 0.0
    t_fetch = t_model = t_wb = 0.0
    for rel in schema.relations:
        for attr in rel.virtual:
            pks = null_pks(engine, rel, attr.name)
            for i in range(0, len(pks), WRITE_CHUNK):
                tf, tm, tw = _enrich_batch(engine, rel, attr, pks[i:i + WRITE_CHUNK], counter)
                t_fetch += tf; t_model += tm; t_wb += tw
    t_enrich = t_fetch + t_model + t_wb
    answer, t_final = _run_final(engine, query, schema)
    return Result("Offline", answer, counter.total, dict(counter.counts),
                  iterations=1, enrich_time=t_enrich, final_time=t_final,
                  fetch_time=t_fetch, model_time=t_model, writeback_time=t_wb)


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
    t_fetch = t_model = t_wb = 0.0
    for attr in query.referenced_virtual(schema):
        rel = schema.relation(attr.relation)
        pks = null_pks(engine, rel, attr.name)
        for i in range(0, len(pks), WRITE_CHUNK):
            tf, tm, tw = _enrich_batch(engine, rel, attr, pks[i:i + WRITE_CHUNK], counter)
            t_fetch += tf; t_model += tm; t_wb += tw
    t_enrich = t_fetch + t_model + t_wb
    answer, t_final = _run_final(engine, query, schema)
    return Result("Naive", answer, counter.total, dict(counter.counts),
                  iterations=1, enrich_time=t_enrich, final_time=t_final,
                  fetch_time=t_fetch, model_time=t_model, writeback_time=t_wb)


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
    t_fetch = t_model = t_wb = 0.0
    for attr in query.referenced_virtual(schema):
        rel = schema.relation(attr.relation)
        # relation-local real predicates the operator applies before sem_filter
        local = [p for p in query.real_predicates() if p.relation == attr.relation]
        conds = [f"COALESCE({attr.name}__m, 0) = 0"] + [_real_pred_sql(p, rel.name) for p in local]
        sql = (f"SELECT {rel.primary_key} FROM {rel.name} {rel.name} "
               f"WHERE " + " AND ".join(conds))
        pks = engine.query_one_column(sql)
        for i in range(0, len(pks), WRITE_CHUNK):
            tf, tm, tw = _enrich_batch(engine, rel, attr, pks[i:i + WRITE_CHUNK], counter)
            t_fetch += tf; t_model += tm; t_wb += tw
    t_enrich = t_fetch + t_model + t_wb
    answer, t_final = _run_final(engine, query, schema)
    return Result("OperatorPipeline", answer, counter.total, dict(counter.counts),
                  iterations=1, enrich_time=t_enrich, final_time=t_final,
                  fetch_time=t_fetch, model_time=t_model, writeback_time=t_wb)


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
    allocator=None,
    workers: int = 1,
    audit_k: int = 0,
) -> Result:
    """``allocator`` defaults to a fresh ``RateRankAllocator`` (rate rank);
    pass ``allocate_budget`` for the proportional rule of Equation 1.

    ``workers > 1`` runs the enrichment functions of one batch concurrently
    (a batched client, Section 6.2); row fetch and write-back stay sequential on
    the single engine connection. Call counts and answers are unaffected.

    Attributes that declare a ``version`` are first synchronized with the
    version catalog (``sync_versions``): a revised function resets its column.

    ``audit_k > 0`` adds the post-saturation domain audit: once every probe is
    empty, for each referenced attribute that declares a domain, k still-missing
    cells (``audit_sample``) are enriched and checked against the domain; a
    value outside it raises the write-back domain error instead of returning an
    answer. The audit draws from the loop's random stream after the loop."""
    counter.reset()
    rng = random.Random(seed)
    if allocator is None:
        allocator = RateRankAllocator()
    attrs = query.referenced_virtual(schema)
    sync_versions(engine, schema, attrs)
    costs = {a.name: a.cost for a in attrs}
    probes = {a.name: synthesize_probe(query, schema, a) for a in attrs}

    iterations = 0
    t_probe = 0.0
    t_enrich = 0.0
    t_fetch = t_model = t_wb = 0.0
    while True:
        iterations += 1
        nf: dict[str, list] = {}
        for a in attrs:
            t0 = time.perf_counter()
            # sorted so that a seed reproduces a run: the probe carries no
            # ORDER BY and a parallel scan returns keys in varying order
            nf[a.name] = sorted(engine.query_one_column(probes[a.name]))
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
            if workers <= 1:
                tf, tm, tw = _enrich_batch(engine, rel, a, chosen, counter)
                t_fetch += tf; t_model += tm; t_wb += tw
                t_enrich += tf + tm + tw
            else:
                # batched client: fetch sequentially, call f_A concurrently, write back sequentially
                t0 = time.perf_counter()
                rows = [(pk, fetch_row(engine, rel, pk)) for pk in chosen]
                t_fetch += time.perf_counter() - t0
                t0 = time.perf_counter()
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    values = list(ex.map(lambda pr: a.enrich(pr[1]), rows))
                t_model += time.perf_counter() - t0
                t0 = time.perf_counter()
                for value in values:
                    _check_domain(a, value)
                write_back_many(engine, rel, a.name, [(pk, v) for (pk, _row), v in zip(rows, values)])
                t_wb += time.perf_counter() - t0
                t_enrich = t_fetch + t_model + t_wb

    audit_cells = 0
    if audit_k > 0:
        for a in attrs:
            if (a.domain_values is None and a.domain_min is None
                    and a.domain_max is None):
                continue
            audited = audit_sample(engine, query, schema, a, audit_k, rng)
            audit_cells += len(audited)
            for _pk, value in audited:
                _check_domain(a, value)

    answer, t_final = _run_final(engine, query, schema)
    return Result("Farsight", answer, counter.total, dict(counter.counts),
                  iterations=iterations, probe_time=t_probe,
                  enrich_time=t_enrich, final_time=t_final,
                  fetch_time=t_fetch, model_time=t_model, writeback_time=t_wb,
                  audit_cells=audit_cells)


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
