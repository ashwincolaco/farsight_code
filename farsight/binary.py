"""Binary-predicate decomposition (Section 4).

A binary virtual predicate ``compatible(c CPU, m Motherboard)`` is decomposed at
schema-design time into unary virtual attributes plus a conjunction of relational
conditions. The decomposition is PROVIDED as data (as if the user accepted a
one-shot LLM proposal); no API call is made. At runtime the ordinary unary probe
machinery materializes the unary attributes and the conjunction is evaluated
relationally, so a binary predicate that would cost O(|R|*|S|) model calls
collapses to O(|R| + |S|) unary calls.

This module provides:
  - the CPU / Motherboard dataset and its decomposition,
  - ``decomposed_query`` : the join query the unary machinery runs,
  - ``run_decomposed``   : Farsight's unary loop over the decomposed query,
  - ``run_direct_binary``: the fallback that calls the binary model once per
    surviving (CPU, Motherboard) pair (the paper's cross-product baseline).

Both strategies materialize the same relational state and return the identical
set of compatible pairs; only their model-call counts differ.
"""

from __future__ import annotations

import time

from .database import create_schema, fetch_row, load_rows
from .engine import Engine
from .enrichment import EnrichmentCounter
from .schema import (
    BinaryPredicate,
    Decomposition,
    JoinEdge,
    Predicate,
    Query,
    Relation,
    Schema,
    VirtualAttribute,
)
from .strategies import Result, _enrich_cell
from .sqlsynth import _validate_sql


# --------------------------------------------------------------------------- #
# Ground-truth unary values (deterministic; the same physical facts the binary
# model would have to infer). compatible(c, m) is TRUE iff the decomposition
# holds, so the two strategies agree by construction.
# --------------------------------------------------------------------------- #

_SOCKETS = ("AM4", "AM5", "LGA1700", "LGA1200")


def _cpu_socket(row: dict) -> str:
    return _SOCKETS[row["CPUKEY"] % len(_SOCKETS)]


def _cpu_power_req(row: dict) -> float:
    # 65..170 W, deterministic from the key
    return 65.0 + (row["CPUKEY"] * 37) % 106


def _mb_socket(row: dict) -> str:
    return _SOCKETS[row["MBKEY"] % len(_SOCKETS)]


def _mb_power_supply(row: dict) -> float:
    # 90..220 W deliverable, deterministic from the key
    return 90.0 + (row["MBKEY"] * 53) % 131


# --------------------------------------------------------------------------- #
# Schema + dataset
# --------------------------------------------------------------------------- #

def make_schema(counter: EnrichmentCounter) -> Schema:
    def csock(r):
        counter.record("c.socket"); return _cpu_socket(r)

    def cpow(r):
        counter.record("c.power_req"); return _cpu_power_req(r)

    def msock(r):
        counter.record("m.socket"); return _mb_socket(r)

    def mpow(r):
        counter.record("m.power_supply"); return _mb_power_supply(r)

    c_socket = VirtualAttribute("c_socket", "CPU", csock, cost=1.0,
                                domain_values=_SOCKETS)
    c_power = VirtualAttribute("c_power_req", "CPU", cpow, cost=1.0,
                               domain_min=65.0, domain_max=170.0)
    m_socket = VirtualAttribute("m_socket", "MOTHERBOARD", msock, cost=1.0,
                                domain_values=_SOCKETS)
    m_power = VirtualAttribute("m_power_supply", "MOTHERBOARD", mpow, cost=1.0,
                               domain_min=90.0, domain_max=220.0)

    cpu = Relation("CPU", "CPUKEY", ("CPUKEY", "IN_STOCK"), (c_socket, c_power))
    mb = Relation("MOTHERBOARD", "MBKEY", ("MBKEY", "IN_STOCK"),
                  (m_socket, m_power))
    return Schema((cpu, mb))


def build_binary_predicate(counter: EnrichmentCounter) -> BinaryPredicate:
    """The binary virtual predicate ``compatible(c, m)``. Its mock evaluates the
    same physical facts the decomposition exposes, so the direct-binary and
    decomposed strategies return the identical set of pairs."""
    def evaluate(c: dict, m: dict) -> bool:
        counter.record("compatible")
        return (_cpu_socket(c) == _mb_socket(m)
                and _cpu_power_req(c) <= _mb_power_supply(m))
    return BinaryPredicate("compatible", "CPU", "MOTHERBOARD", evaluate)


def build_decomposition(schema: Schema, binary: BinaryPredicate) -> Decomposition:
    """The PROVIDED decomposition of ``compatible``: four unary virtual attributes
    and the conjunction ``c.socket = m.socket AND c.power_req <= m.power_supply``."""
    return Decomposition(
        binary=binary,
        left_attrs=(schema.virtual_attribute("CPU", "c_socket"),
                    schema.virtual_attribute("CPU", "c_power_req")),
        right_attrs=(schema.virtual_attribute("MOTHERBOARD", "m_socket"),
                     schema.virtual_attribute("MOTHERBOARD", "m_power_supply")),
        conjuncts=(("c_socket", "=", "m_socket"),
                   ("c_power_req", "<=", "m_power_supply")),
    )


def generate_data(n_cpu: int = 60, n_mb: int = 60, seed: int = 11):
    import random
    rng = random.Random(seed)
    cpus = [{"CPUKEY": i, "IN_STOCK": 1 if rng.random() < 0.5 else 0}
            for i in range(1, n_cpu + 1)]
    mbs = [{"MBKEY": i, "IN_STOCK": 1 if rng.random() < 0.5 else 0}
           for i in range(1, n_mb + 1)]
    return cpus, mbs


def load_db(engine: Engine, schema: Schema, cpus, mbs):
    create_schema(engine, schema,
                  text_virtual={("CPU", "c_socket"), ("MOTHERBOARD", "m_socket")})
    load_rows(engine, schema.relation("CPU"), cpus)
    load_rows(engine, schema.relation("MOTHERBOARD"), mbs)


# --------------------------------------------------------------------------- #
# The decomposed query (what the unary machinery actually runs)
# --------------------------------------------------------------------------- #

def decomposed_query(decomp: Decomposition) -> Query:
    """Render the binary predicate as the join query over the unary attributes.

    The equality conjunct ``c.socket = m.socket`` becomes an equijoin edge (the
    ordinary equijoin the probe machinery understands); the inequality conjunct
    ``c.power_req <= m.power_supply`` becomes a residual predicate applied after
    enrichment. Real predicates (``IN_STOCK = 1`` on both sides) sit directly on
    each relation and are pushed under the unary enrichment by the probe.
    """
    b = decomp.binary
    eq = next((l, r) for (l, op, r) in decomp.conjuncts if op == "=")
    return Query(
        name="compatible_decomposed",
        relations=(b.left, b.right),
        joins=(JoinEdge(b.left, eq[0], b.right, eq[1]),),
        predicates=(
            Predicate(b.left, "IN_STOCK", "=", 1, is_virtual=False),
            Predicate(b.right, "IN_STOCK", "=", 1, is_virtual=False),
        ),
        select=_pair_select(b),
    )


def _decomposed_probe(
    decomp: Decomposition, schema: Schema, attr: VirtualAttribute
) -> str:
    """The unary necessity filter for one decomposed attribute. The equijoin key
    is virtual on BOTH sides, so no equijoin pushdown is available (Section 4.4);
    the only sound cross-relation prune is partner-existence via the partner's
    REAL predicate. So a NULL cell is necessary iff its row is in-stock AND some
    in-stock partner exists. Pure SQL, like every Farsight probe."""
    b = decomp.binary
    rel = schema.relation(attr.relation)
    partner = b.right if attr.relation == b.left else b.left
    sql = (
        f"SELECT {rel.primary_key} FROM {rel.name} {rel.name} "
        f"WHERE COALESCE({rel.name}.{attr.name}__m, 0) = 0 "
        f"AND {rel.name}.IN_STOCK = 1 "
        f"AND EXISTS (SELECT 1 FROM {partner} p WHERE p.IN_STOCK = 1)"
    )
    _validate_sql(sql)
    return sql


def _pair_select(b: BinaryPredicate) -> str:
    return f"{b.left}.{_pk(b.left)}, {b.right}.{_pk(b.right)}"


def _pk(rel: str) -> str:
    return {"CPU": "CPUKEY", "MOTHERBOARD": "MBKEY"}[rel]


def _final_pairs_sql(decomp: Decomposition) -> str:
    """The relational evaluation of the conjunction over materialized unary
    attributes: the set of compatible (CPUKEY, MBKEY) pairs."""
    b = decomp.binary
    conds = [f"{b.left}.IN_STOCK = 1", f"{b.right}.IN_STOCK = 1"]
    for (l, op, r) in decomp.conjuncts:
        conds.append(f"{b.left}.{l} {op} {b.right}.{r}")
    return (f"SELECT {_pair_select(b)} FROM {b.left}, {b.right} "
            f"WHERE " + " AND ".join(conds))


# --------------------------------------------------------------------------- #
# DECOMPOSED strategy: unary probe machinery + relational conjunction
# --------------------------------------------------------------------------- #

def run_decomposed(
    engine: Engine, decomp: Decomposition, schema: Schema,
    counter: EnrichmentCounter, batch_size: int = 64, seed: int = 0,
) -> Result:
    """Evaluate ``compatible`` via the ordinary unary necessity-filter machinery.

    All four unary attributes are referenced by the decomposed query (two as the
    equijoin key, two by the residual inequality), so the unary probe materializes
    each cell only when it survives the relation-local real predicate and has a
    join partner. The conjunction is then evaluated relationally (no model calls).
    Counts only unary enrichment calls.
    """
    counter.reset()
    attrs = list(decomp.left_attrs) + list(decomp.right_attrs)
    probes = {a.name: _decomposed_probe(decomp, schema, a) for a in attrs}

    iterations = 0
    t_probe = t_enrich = 0.0
    while True:
        iterations += 1
        any_pending = False
        for a in attrs:
            t0 = time.perf_counter()
            pending = engine.query_one_column(probes[a.name])
            t_probe += time.perf_counter() - t0
            if not pending:
                continue
            any_pending = True
            chosen = pending[:batch_size]
            rel = schema.relation(a.relation)
            for pk in chosen:
                t0 = time.perf_counter()
                _enrich_cell(engine, rel, a, pk, counter)
                t_enrich += time.perf_counter() - t0
        if not any_pending:
            break

    t0 = time.perf_counter()
    pairs = engine.query(_final_pairs_sql(decomp))
    t_final = time.perf_counter() - t0
    answer = sorted(pairs, key=lambda r: tuple(str(x) for x in r))
    return Result("Decomposed", answer, counter.total, dict(counter.counts),
                  iterations=iterations, probe_time=t_probe,
                  enrich_time=t_enrich, final_time=t_final)


# --------------------------------------------------------------------------- #
# DIRECT-BINARY baseline: one binary model call per surviving pair
# --------------------------------------------------------------------------- #

def run_direct_binary(
    engine: Engine, decomp: Decomposition, schema: Schema,
    counter: EnrichmentCounter,
    left_where: str = "IN_STOCK = 1", right_where: str = "IN_STOCK = 1",
) -> Result:
    """The fallback the paper describes: evaluate the binary predicate on the
    cross-product of post-real-filter survivors, calling the binary model once per
    surviving pair. No decomposition, no unary attributes.

    ``left_where`` / ``right_where`` are the relation-local REAL predicates the
    fallback pushes under the model call on each side (operator ordering gives
    this for free), so the model is called only on the survivor cross product
    ``O(|sigma_real(L)| * |sigma_real(R)|)``. They default to the CPU/Motherboard
    ``IN_STOCK = 1`` stock filter; other workloads pass their own real filter.
    The primary keys come from the schema, so the fallback is workload-agnostic."""
    counter.reset()
    b = decomp.binary
    left_rel = schema.relation(b.left)
    right_rel = schema.relation(b.right)
    lpk, rpk = left_rel.primary_key, right_rel.primary_key
    left_keys = engine.query_one_column(
        f"SELECT {lpk} FROM {b.left} WHERE {left_where}")
    right_keys = engine.query_one_column(
        f"SELECT {rpk} FROM {b.right} WHERE {right_where}")
    right_rows = {rk: fetch_row(engine, right_rel, rk) for rk in right_keys}
    pairs = []
    t0 = time.perf_counter()
    for lk in left_keys:
        lrow = fetch_row(engine, left_rel, lk)
        for rk in right_keys:
            if b.evaluate(lrow, right_rows[rk]):
                pairs.append((lk, rk))
    t_eval = time.perf_counter() - t0
    answer = sorted(pairs, key=lambda r: tuple(str(x) for x in r))
    return Result("DirectBinary", answer, counter.total, dict(counter.counts),
                  iterations=1, enrich_time=t_eval)
