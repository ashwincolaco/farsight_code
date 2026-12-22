"""Schema, query, and workload representation for Farsight.

A query Q is represented as an explicit Python structure (relations, join keys,
real predicates, virtual predicates, aggregate / limit / distinct clauses) rather
than parsed from an arbitrary SQL string. This is deliberate: we control the
workload, and the explicit structure lets probe-query synthesis (Section 4 of the
paper) be exact instead of best-effort SQL rewriting. We still keep a sqlglot
dependency for rendering and for parsing a query's SQL form when one is supplied
(see ``farsight.sqlsynth``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Literal, Optional


def _emitted(select: str, relation: str, attr: str) -> bool:
    """Whether the SELECT list emits ``relation.attr``. A bare ``*`` (not part
    of an expression like COUNT(*)) emits every column. Matching by name is
    deliberately generous: a false positive only enriches a cell the query may
    not read (sound), while a miss would silently return NULL for an emitted
    value."""
    if re.search(r"(?<![\w(])\*", select):
        return True
    qualified = rf"\b{re.escape(relation)}\.{re.escape(attr)}\b"
    bare = rf"(?<!\.)\b{re.escape(attr)}\b"
    return re.search(f"{qualified}|{bare}", select, re.IGNORECASE) is not None


# --------------------------------------------------------------------------- #
# Virtual attributes and relations
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class VirtualAttribute:
    """A virtual (computed-on-demand) attribute on a relation.

    ``domain_max`` / ``domain_values`` declare ``dom(A_i)`` from the paper:
      - numeric attributes carry a tight ``domain_max`` (the bound used for
        TOP-K thresholding and SUM witness checks),
      - categorical attributes carry ``domain_values``.
    ``enrich`` is the deterministic mock ``f_{A_i}``; ``cost`` is ``cost(f_{A_i})``
    used by budget allocation (Equation 2).

    Missing versus NULL: a virtual cell is a pair (state, value). The state
    lives in a companion materialization-flag column ``<name>__m`` (0 = not
    yet computed, 1 = computed); the value column holds the oracle's output,
    which may itself be a genuine SQL NULL when ``nullable`` is declared. A
    non-nullable oracle returning None fails loudly at write-back.

    ``version`` optionally names the function that produces the cells (its
    identity, prompt hash, model). When set, ``run_farsight`` compares it with
    the version recorded for this attribute and resets the column if they
    differ (``farsight.invalidate.sync_versions``); when None, nothing is
    recorded or compared.
    """
    name: str
    relation: str
    enrich: Callable[[dict], object]
    cost: float = 1.0
    domain_min: Optional[float] = None
    domain_max: Optional[float] = None
    domain_values: Optional[tuple] = None
    nullable: bool = False
    version: Optional[str] = None

    @property
    def flag(self) -> str:
        """Name of the companion materialization-flag column."""
        return f"{self.name}__m"


@dataclass(frozen=True)
class Relation:
    """A base relation: a primary key, real columns, and virtual attributes."""
    name: str
    primary_key: str
    real_columns: tuple[str, ...]
    virtual: tuple[VirtualAttribute, ...] = ()

    def virtual_names(self) -> set[str]:
        return {v.name for v in self.virtual}


@dataclass(frozen=True)
class Schema:
    relations: tuple[Relation, ...]

    def relation(self, name: str) -> Relation:
        for r in self.relations:
            if r.name == name:
                return r
        raise KeyError(name)

    def virtual_attribute(self, relation: str, attr: str) -> VirtualAttribute:
        for v in self.relation(relation).virtual:
            if v.name == attr:
                return v
        raise KeyError(f"{relation}.{attr}")


# --------------------------------------------------------------------------- #
# Predicates
# --------------------------------------------------------------------------- #

CmpOp = Literal["<", "<=", "=", "!=", ">", ">="]


@dataclass(frozen=True)
class Predicate:
    """A scalar comparison ``relation.column <op> value``.

    ``is_virtual`` marks whether ``column`` is a virtual attribute (so it
    constrains a not-yet-materialized cell) or a real column.
    """
    relation: str
    column: str
    op: CmpOp
    value: object
    is_virtual: bool


@dataclass(frozen=True)
class JoinEdge:
    """An equijoin edge ``left.left_key = right.right_key`` of the join tree."""
    left: str
    left_key: str
    right: str
    right_key: str


@dataclass(frozen=True)
class Aggregate:
    """A GROUP BY / HAVING clause: ``HAVING op(relation.column) <op> c``."""
    relation: str
    group_by: tuple[str, ...]
    func: Literal["MAX", "MIN", "SUM"]
    column: str          # the (virtual) aggregated column
    op: CmpOp
    c: float
    column_is_virtual: bool = True


@dataclass(frozen=True)
class TopK:
    """ORDER BY relation.column DESC LIMIT k.

    ``row_bound_expr`` is an optional per-row a-priori upper (descending) / lower
    (ascending) bound on the virtual value, written as a SQL expression over the
    row's REAL columns (e.g. ``"QUANTITY / 50.0"``). When present, a NULL row is
    necessary only if its own bound could outrank the k-th materialized value;
    this is strictly sharper than a uniform global domain bound, which can never
    prune. Soundness requires the enrichment to honor the bound on every row.
    """
    relation: str
    column: str
    k: int
    descending: bool = True
    column_is_virtual: bool = True
    row_bound_expr: Optional[str] = None


@dataclass(frozen=True)
class BinaryPredicate:
    """A binary virtual predicate ``name(left_rel, right_rel)`` evaluated by a
    model over a pair of rows (Section 4). Example: ``compatible(c CPU, m MB)``.

    ``evaluate`` is the deterministic mock for the binary model call; it takes the
    two rows' attribute dicts and returns a bool. Every call is counted under
    ``name`` so the direct-binary baseline's call count is comparable to the
    decomposed (unary) Farsight count.
    """
    name: str
    left: str
    right: str
    evaluate: Callable[[dict, dict], bool]


@dataclass(frozen=True)
class Decomposition:
    """A PROVIDED schema-design-time decomposition of a binary virtual predicate
    into unary virtual attributes plus a conjunction of relational conditions
    (Section 4). Supplied as data, as if the user accepted a one-shot LLM
    proposal; no API call is made.

    ``conjuncts`` are ``Predicate``-like comparisons between two unary virtual
    attributes, expressed as ``(left_attr, op, right_attr)`` where ``left_attr``
    lives on ``binary.left`` and ``right_attr`` on ``binary.right``. Equality
    conjuncts are handled by the unary probe machinery (as equijoin keys);
    non-equality conjuncts become residual predicates applied after enrichment.
    """
    binary: BinaryPredicate
    left_attrs: tuple[VirtualAttribute, ...]
    right_attrs: tuple[VirtualAttribute, ...]
    conjuncts: tuple[tuple[str, CmpOp, str], ...]


@dataclass
class Query:
    """The conjunctive-monotone-fragment query Farsight operates over."""
    name: str
    relations: tuple[str, ...]
    joins: tuple[JoinEdge, ...] = ()
    predicates: tuple[Predicate, ...] = ()
    distinct_key: Optional[tuple[str, str]] = None      # (relation, column)
    aggregate: Optional[Aggregate] = None
    topk: Optional[TopK] = None
    select: str = "*"                                   # rendered as-is in final Q

    # ----- convenience accessors used by synthesis ----- #

    def virtual_predicates(self) -> list[Predicate]:
        return [p for p in self.predicates if p.is_virtual]

    def real_predicates(self) -> list[Predicate]:
        return [p for p in self.predicates if not p.is_virtual]

    def referenced_virtual(self, schema: Schema) -> list[VirtualAttribute]:
        """Virtual attributes (relation, name) that Q references anywhere."""
        refs: list[tuple[str, str]] = []
        for p in self.virtual_predicates():
            refs.append((p.relation, p.column))
        if self.aggregate and self.aggregate.column_is_virtual:
            refs.append((self.aggregate.relation, self.aggregate.column))
        if self.topk and self.topk.column_is_virtual:
            refs.append((self.topk.relation, self.topk.column))
        if self.distinct_key is not None:
            # DISTINCT on a virtual key column also references it.
            rel, col = self.distinct_key
            if col in schema.relation(rel).virtual_names():
                refs.append((rel, col))
        # Join keys: a virtual attribute used as an equijoin key is read by the
        # join even when no predicate, witness, or projection names it; without
        # a probe it would stay missing and the join would drop every row.
        for e in self.joins:
            for rname, key in ((e.left, e.left_key), (e.right, e.right_key)):
                if key in schema.relation(rname).virtual_names():
                    refs.append((rname, key))
        # Emitted role: a virtual attribute in the SELECT list (or any virtual
        # attribute of a scanned relation under a bare *) is read by the final
        # query, so its surviving NULL cells are necessary (the emitted-cell
        # rule) and it must be probed and enriched like any other reference.
        for rname in self.relations:
            for v in schema.relation(rname).virtual:
                if _emitted(self.select, rname, v.name):
                    refs.append((rname, v.name))
        # de-dup, preserve order
        seen: set[tuple[str, str]] = set()
        out: list[VirtualAttribute] = []
        for rel, col in refs:
            if (rel, col) in seen:
                continue
            seen.add((rel, col))
            out.append(schema.virtual_attribute(rel, col))
        return out
