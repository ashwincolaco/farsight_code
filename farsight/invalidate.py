"""Invalidation of materialized virtual cells (middleware, not engine).

A virtual cell is the pair (state, value): the state lives in the companion
materialization-flag column ``<attr>__m`` (0 = not yet computed, 1 = computed)
and the value lives in ``<attr>`` itself (see ``farsight.database``). Write-back
moves a cell from state 0 to state 1. Two events make an already-materialized
cell *wrong* rather than merely old:

  * a base column that the enrichment function reads is UPDATEd, so f_A(row)
    would now return a different value for that row (cell-level invalidation);
  * the enrichment function itself is revised -- a new prompt, a new model, a new
    rubric -- so every cell of that column was produced by a function that no
    longer exists (column-level invalidation).

Invalidation is simply the inverse of write-back: it returns the affected cells
to state 0 with a NULL value, which is exactly the state the rest of the system
already knows how to handle. The next query's probe sees them as not-yet-computed
and the ordinary probe-and-prune loop re-enriches only the ones its necessity
filter still needs, which is generally a strict subset of the invalidated set
(and can be empty). No engine change is required: both entry points are a single
standard UPDATE, so this stays middleware.

Isolation rule: invalidation runs BETWEEN queries, never inside the loop. The
loop's exactness argument assumes the base data and the enrichment function are
fixed for the duration of one query; an invalidation that landed mid-loop could
retract a value the loop had already used to prune. Serializing invalidation
against whole queries (the host engine's own transactions suffice) restores the
assumption, and the post-invalidation state is just another partially
materialized start state, which is what the exactness and termination arguments
are stated for.
"""

from __future__ import annotations

from .engine import Engine
from .schema import Relation, Schema, VirtualAttribute

# Catalog table: the committed version of each versioned virtual attribute.
VERSION_CATALOG = "farsight_attribute_versions"


def invalidate_cells(engine: Engine, rel: Relation, attr_name: str, pks) -> int:
    """Return the ``attr_name`` cells of the given primary keys to the
    unmaterialized state (flag 0, value NULL). Returns the number of primary
    keys submitted. One UPDATE; no-op on an empty ``pks``."""
    pks = list(pks)
    if not pks:
        return 0
    ph = engine.placeholder()
    in_list = ", ".join([ph] * len(pks))
    engine.execute(
        f"UPDATE {rel.name} SET {attr_name} = NULL, {attr_name}__m = 0 "
        f"WHERE {rel.primary_key} IN ({in_list})",
        tuple(pks))
    return len(pks)


def invalidate_attribute(engine: Engine, rel: Relation, attr_name: str) -> None:
    """Return every ``attr_name`` cell of ``rel`` to the unmaterialized state.
    This is the revised-enrichment-function case: one UPDATE over the column."""
    engine.execute(
        f"UPDATE {rel.name} SET {attr_name} = NULL, {attr_name}__m = 0")


def sync_versions(engine: Engine, schema: Schema,
                  attrs: list[VirtualAttribute]) -> list[str]:
    """Version tags: the automatic form of ``invalidate_attribute``.

    For each attribute in ``attrs`` that declares a ``version``, compare it with
    the version recorded in the catalog table; if they differ, or none is
    recorded (cells of unknown provenance), reset the column and record the
    declared version. Attributes without a version are skipped, and the catalog
    table is created only once some attribute declares one. Runs between
    queries (``run_farsight`` calls it before its first probe), per the
    isolation rule above. Returns the reset attributes as ``relation.name``."""
    versioned = [a for a in attrs if a.version is not None]
    if not versioned:
        return []
    engine.execute(f"CREATE TABLE IF NOT EXISTS {VERSION_CATALOG} "
                   f"(relation VARCHAR, attribute VARCHAR, version VARCHAR)")
    ph = engine.placeholder()
    where = f"WHERE relation = {ph} AND attribute = {ph}"
    reset = []
    for a in versioned:
        rows = engine.query(f"SELECT version FROM {VERSION_CATALOG} {where}",
                            (a.relation, a.name))
        if rows and rows[0][0] == a.version:
            continue
        invalidate_attribute(engine, schema.relation(a.relation), a.name)
        engine.execute(f"DELETE FROM {VERSION_CATALOG} {where}", (a.relation, a.name))
        engine.execute(f"INSERT INTO {VERSION_CATALOG} VALUES ({ph}, {ph}, {ph})",
                       (a.relation, a.name, a.version))
        reset.append(f"{a.relation}.{a.name}")
    return reset
