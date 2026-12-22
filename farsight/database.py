"""Database materialization helpers.

Creates the relational tables from a Schema and loads row data. Each virtual
column gets a companion materialization-flag column ``<name>__m`` (0 = not yet
computed, 1 = computed), so a computed SQL NULL is distinguishable from a cell
that simply has not been enriched. Provides the standard read/write paths
Farsight and the baselines use: fetch a row by primary key, and write a virtual
value back via UPDATE keyed by the PRIMARY KEY (never a rowid, which is
unstable across writes); the write sets the flag.
"""

from __future__ import annotations

from dataclasses import replace

from .engine import Engine
from .schema import Relation, Schema, VirtualAttribute


def _col_type(backend: str, is_text: bool) -> str:
    if is_text:
        return "VARCHAR" if backend == "duckdb" else "TEXT"
    return "DOUBLE" if backend == "duckdb" else "REAL"


def create_schema(engine: Engine, schema: Schema,
                  text_virtual: set[tuple[str, str]] = frozenset(),
                  text_real: set[tuple[str, str]] = frozenset()):
    """Create tables. ``text_virtual`` marks (relation, attr) virtual columns that
    are categorical (text); ``text_real`` marks (relation, column) REAL columns
    that hold text (e.g. a review body). Everything else is numeric. Real columns
    not listed in ``text_real`` are typed DOUBLE/REAL; loaders coerce as needed."""
    for rel in schema.relations:
        cols = [f"{rel.primary_key} BIGINT"]
        for rc in rel.real_columns:
            if rc == rel.primary_key:
                continue
            is_text = (rel.name, rc) in text_real
            cols.append(f"{rc} {_col_type(engine.backend, is_text)}")
        for v in rel.virtual:
            is_text = (rel.name, v.name) in text_virtual or v.domain_values is not None
            cols.append(f"{v.name} {_col_type(engine.backend, is_text)}")
            cols.append(f"{v.flag} SMALLINT DEFAULT 0")
        engine.execute(f"CREATE TABLE {rel.name} ({', '.join(cols)})")


def declare_attribute(engine: Engine, target, attr: VirtualAttribute):
    """Declare a virtual attribute on an already-populated table, in session.

    The value column and its companion materialization-flag column are added with
    plain ALTER TABLE ADD COLUMN, exactly the pair ``create_schema`` emits at
    build time; the flag defaults to 0, so every existing row starts in the
    not-yet-computed state and the probe's ``COALESCE(flag, 0) = 0`` guard sees
    the new column as entirely unmaterialized. No data is rewritten and no
    already-materialized cell of any other attribute is touched.

    ``target`` is the Schema (or the Relation) the attribute belongs to; the
    return value is the same kind of object with ``attr`` appended to the
    relation's ``virtual`` tuple, which is what subsequent queries pass to
    ``run_farsight``. Both are frozen dataclasses, so this is a new object, not a
    mutation: a query still running against the old schema does not see the new
    attribute."""
    rel = target.relation(attr.relation) if isinstance(target, Schema) else target
    is_text = attr.domain_values is not None
    engine.execute(f"ALTER TABLE {rel.name} ADD COLUMN {attr.name} "
                   f"{_col_type(engine.backend, is_text)}")
    engine.execute(f"ALTER TABLE {rel.name} ADD COLUMN {attr.flag} SMALLINT DEFAULT 0")
    new_rel = replace(rel, virtual=rel.virtual + (attr,))
    if isinstance(target, Schema):
        return Schema(tuple(new_rel if r.name == rel.name else r
                            for r in target.relations))
    return new_rel


def load_rows(engine: Engine, rel: Relation, rows: list[dict]):
    """Insert rows. Missing virtual columns are inserted as NULL."""
    all_cols = [rel.primary_key] + [c for c in rel.real_columns if c != rel.primary_key]
    vcols = [v.name for v in rel.virtual]
    cols = all_cols + vcols
    ph = engine.placeholder()
    placeholders = ", ".join([ph] * len(cols))
    sql = f"INSERT INTO {rel.name} ({', '.join(cols)}) VALUES ({placeholders})"
    for row in rows:
        params = tuple(row.get(c, None) for c in cols)
        engine.execute(sql, params)


def fetch_row(engine: Engine, rel: Relation, pk_value) -> dict:
    """Fetch a row's columns by primary key as a dict (enrichment input)."""
    cols = [rel.primary_key] + [c for c in rel.real_columns if c != rel.primary_key]
    cols += [v.name for v in rel.virtual]
    ph = engine.placeholder()
    sql = f"SELECT {', '.join(cols)} FROM {rel.name} WHERE {rel.primary_key} = {ph}"
    rows = engine.query(sql, (pk_value,))
    return dict(zip(cols, rows[0]))


def write_back(engine: Engine, rel: Relation, attr_name: str, pk_value, value):
    """Write a materialized virtual value back via UPDATE keyed by PRIMARY KEY,
    setting the materialization flag (the value itself may be NULL).
    Guarded on the flag still being 0: the first committed value wins, keeping
    each cell single-valued under concurrent writers."""
    ph = engine.placeholder()
    sql = (f"UPDATE {rel.name} SET {attr_name} = {ph}, {attr_name}__m = 1 "
           f"WHERE {rel.primary_key} = {ph} AND COALESCE({attr_name}__m, 0) = 0")
    engine.execute(sql, (value, pk_value))


def write_back_many(engine: Engine, rel: Relation, attr_name: str, pairs) -> None:
    """Batched write-back (Section 6.2): one UPDATE per batch of (pk, value)
    pairs instead of one per cell. Same semantics as ``write_back``: keyed by
    primary key, sets the materialization flag, and guarded on the flag still
    being 0 so the first committed value wins. Written as an UPDATE ... FROM a
    derived table of the pairs, which runs unchanged on DuckDB and sqlite."""
    pairs = list(pairs)
    if not pairs:
        return
    ph = engine.placeholder()
    CHUNK = 400  # keeps the parameter count well under sqlite's default limit
    for i in range(0, len(pairs), CHUNK):
        chunk = pairs[i:i + CHUNK]
        rows_sql = " UNION ALL ".join(f"SELECT {ph} AS pk, {ph} AS val" for _ in chunk)
        params = tuple(x for pk, v in chunk for x in (pk, v))
        sql = (f"UPDATE {rel.name} SET {attr_name} = v.val, {attr_name}__m = 1 "
               f"FROM ({rows_sql}) AS v "
               f"WHERE {rel.name}.{rel.primary_key} = v.pk "
               f"AND COALESCE({rel.name}.{attr_name}__m, 0) = 0")
        engine.execute(sql, params)


def null_pks(engine: Engine, rel: Relation, attr_name: str) -> list:
    """Primary keys of rows where the virtual attribute is not yet computed."""
    sql = (f"SELECT {rel.primary_key} FROM {rel.name} "
           f"WHERE COALESCE({attr_name}__m, 0) = 0")
    return engine.query_one_column(sql)


def seed_cache(engine: Engine, schema: Schema, p: float, seed: int = 0):
    """Warm-cache regime: pre-materialize a deterministic fraction ``p`` of every
    virtual cell with its TRUE enrichment value, simulating cells already cached
    from prior work. The seed values are written via the same enrichment mock and
    write-back path, so the cached state is identical to what a query-time
    enrichment would produce. Seeding writes are NOT query-time work: strategies
    reset their counter before running, so seeded cells cost zero query-time
    calls and are simply skipped by the IS NULL guards."""
    import random
    rng = random.Random(seed)
    for rel in schema.relations:
        for attr in rel.virtual:
            pks = null_pks(engine, rel, attr.name)
            k = int(round(p * len(pks)))
            for pk in rng.sample(pks, k):
                row = fetch_row(engine, rel, pk)
                write_back(engine, rel, attr.name, pk, attr.enrich(row))
