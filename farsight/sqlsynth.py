"""Probe-query synthesis (Section 4 of the paper).

For a virtual attribute ``A_i`` on relation ``R_i`` referenced by a query ``Q``,
``synthesize_probe`` builds a plain-SQL probe query whose answer is exactly the
NULL cells of ``A_i`` whose value can affect ``Q``:

    SELECT <primary key> FROM R_i
    WHERE  <A_i is not yet materialized (flag unset)>
      AND  <Phase I leaf-local witness checks>      (Section 4.2)
      AND  <lifted real-side filters across equijoins>  (Section 4.4)
      AND  EXISTS (<Phase II join-tree closure semi-join chain>)  (Section 4.3)

Output is a string the host engine plans and runs unmodified. We use sqlglot to
parse-and-pretty the generated SQL as a validation pass (proving the dependency
the paper cites); the SQL itself is portable across DuckDB and sqlite3.
"""

from __future__ import annotations

from typing import Optional

try:
    import sqlglot  # type: ignore
    _HAVE_SQLGLOT = True
except Exception:  # pragma: no cover
    _HAVE_SQLGLOT = False

from .schema import (
    Aggregate,
    JoinEdge,
    Predicate,
    Query,
    Relation,
    Schema,
    TopK,
    VirtualAttribute,
)


def _sql_literal(value: object) -> str:
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    return str(value)


def _real_pred_sql(p: Predicate, alias: str) -> str:
    return f"{alias}.{p.column} {p.op} {_sql_literal(p.value)}"


def _missing(alias: str, col: str) -> str:
    """The cell is not yet computed (materialization flag unset)."""
    return f"COALESCE({alias}.{col}__m, 0) = 0"


def _mat(alias: str, col: str) -> str:
    """The cell is computed; its value may still be a genuine SQL NULL."""
    return f"{alias}.{col}__m = 1"


def _copredicate_guards(
    query: Query, schema: Schema, attr: VirtualAttribute, alias: str
) -> list[str]:
    """Conjunctive cross-attribute pruning (the learned-filter rule).

    On the conjunctive monotone fragment a row leaves the answer the instant ANY
    virtual predicate on it is materialized and failing, and that decision is
    permanent: the cell's value never changes once written. So ``attr`` is
    necessary on a row only if every OTHER virtual predicate on the same relation
    is either not yet materialized (flag unset, might still pass) or materialized
    and passing. Re-running this guard each round IS the commitment: a sibling
    predicate that has failed can never un-fail, so the row drops out of every
    attribute's necessity filter and is never enriched again. Sound because a
    pruned cell sits on a row the final query also excludes."""
    guards: list[str] = []
    for p in query.virtual_predicates():
        if p.relation == attr.relation and p.column != attr.name:
            guards.append(
                f"({_missing(alias, p.column)} "
                f"OR {alias}.{p.column} {p.op} {_sql_literal(p.value)})"
            )
    return guards


# --------------------------------------------------------------------------- #
# Join-tree helpers
# --------------------------------------------------------------------------- #

def _neighbors(query: Query) -> dict[str, list[tuple[str, JoinEdge]]]:
    adj: dict[str, list[tuple[str, JoinEdge]]] = {r: [] for r in query.relations}
    for e in query.joins:
        adj[e.left].append((e.right, e))
        adj[e.right].append((e.left, e))
    return adj


def _join_cond(edge: JoinEdge, rel_a: str, alias_a: str, rel_b: str, alias_b: str) -> str:
    """Render the equijoin condition between aliases of relations rel_a, rel_b."""
    if edge.left == rel_a and edge.right == rel_b:
        return f"{alias_a}.{edge.left_key} = {alias_b}.{edge.right_key}"
    if edge.left == rel_b and edge.right == rel_a:
        return f"{alias_a}.{edge.right_key} = {alias_b}.{edge.left_key}"
    raise ValueError("edge does not connect rel_a and rel_b")


def _edge_join_columns(edge: JoinEdge, rel: str) -> str:
    return edge.left_key if edge.left == rel else edge.right_key


# --------------------------------------------------------------------------- #
# Phase I: leaf-local witness checks
# --------------------------------------------------------------------------- #

def _phase1_clauses(
    query: Query, schema: Schema, attr: VirtualAttribute, alias: str
) -> list[str]:
    rel = schema.relation(attr.relation)
    clauses: list[str] = []

    # ---- DISTINCT pruning ----
    if query.distinct_key is not None:
        d_rel, d_col = query.distinct_key
        if d_rel == attr.relation and d_col == attr.name:
            c = _distinct_witness_clause(query, schema, rel, attr, alias)
            if c:
                clauses.append(c)

    # ---- GROUP BY / HAVING witnesses ----
    agg = query.aggregate
    if agg and agg.relation == attr.relation and agg.column == attr.name and agg.column_is_virtual:
        # The witness may prune only when the SELECT list emits nothing beyond
        # the group-by keys. Anything else can observe a decided group's
        # internals: the tested aggregate or another aggregate over the same
        # column needs exact values, and even COUNT(*) or an aggregate over a
        # real column observes WHICH rows survive their own predicates, which
        # pruning changes. A whitelist cannot over-arm; it only costs pruning.
        if _select_is_group_keys_only(query.select, agg):
            clauses.append(_having_witness_clause(query, schema, agg, rel, attr, alias))

    # ---- TOP-K thresholding ----
    tk = query.topk
    if tk and tk.relation == attr.relation and tk.column == attr.name and tk.column_is_virtual:
        clauses.append(_topk_threshold_clause(query, schema, tk, rel, attr, alias))

    return [c for c in clauses if c]


def _select_is_group_keys_only(select: str, agg: Aggregate) -> bool:
    """True iff every item of the SELECT list is one of the GROUP BY keys
    (optionally relation-qualified), after stripping a leading DISTINCT.
    Case-insensitive, like SQL identifiers."""
    body = select.strip()
    if body.upper().startswith("DISTINCT "):
        body = body[len("DISTINCT "):]
    keys = {g.lower() for g in agg.group_by}
    for item in body.split(","):
        parts = item.strip().split(".")
        if parts[-1].lower() not in keys:
            return False
        # a qualified item must name the aggregate's own relation: a partner
        # column that merely shares the key's name is not a group key
        if len(parts) > 1 and parts[0].strip().lower() != agg.relation.lower():
            return False
    return True


def _witness_conds(query: Query, schema: Schema, attr: VirtualAttribute, walias: str):
    """Survival conditions (qualified by ``walias``) for the witness subqueries,
    so each witness measures the same row population the final query does.

    ``definite`` holds for rows that survive the full query under EVERY
    completion of the remaining NULL cells: the relation's real predicates,
    every virtual sibling materialized and passing, and a join-partner chain
    that is materialized and passing throughout. Only these rows may settle a
    group, witness a distinct value, or rank in the TOP-K threshold. It is
    ``None`` when survival cannot be decided from materialized data (a join
    edge blocked on a virtual key), and every witness then admits all NULL
    rows. ``maybe`` holds for rows that could still survive under SOME
    completion: the group-membership population. ``passc`` is the row-level
    definite-membership condition used inside the HAVING aggregates. With a
    single relation and no sibling, definite and maybe reduce to the real
    predicates and each witness to its original single-attribute form."""
    real = [_real_pred_sql(p, walias) for p in query.real_predicates()
            if p.relation == attr.relation]
    # ALL virtual predicates on the relation, including one on attr itself: a
    # materialized row failing its own predicate is out of the final query's
    # population and must not witness, settle, or rank. (The probe's outer
    # co-predicate guards still exclude the own column, where it is NULL.)
    sibs = [p for p in query.virtual_predicates() if p.relation == attr.relation]
    sib_pass = [f"({_mat(walias, p.column)} AND {walias}.{p.column} {p.op} {_sql_literal(p.value)})"
                for p in sibs]
    sib_maybe = [f"({_missing(walias, p.column)} OR {walias}.{p.column} {p.op} {_sql_literal(p.value)})"
                 for p in sibs]
    closure = _closure_relations(query, schema, attr)
    # Definite survival needs the closure to carry EVERY join condition, which
    # holds exactly when the join graph is a tree fully covered by the BFS. A
    # cycle or parallel edge leaves a condition out of the chain, making the
    # "definite" set a superset of the true survivors, so no witness may fire.
    complete = (len(closure) == len(query.relations) - 1
                and len(query.joins) == len(query.relations) - 1)
    pass_chain = _closure_exists_clause(query, schema, attr, walias, closure, "pass")
    maybe_chain = _closure_exists_clause(query, schema, attr, walias, closure, "maybe")
    passc = sib_pass + ([pass_chain] if pass_chain else [])
    definite = (real + passc) if complete else None
    maybe = real + sib_maybe + ([maybe_chain] if maybe_chain else [])
    return definite, maybe, (passc if complete else None)


def _distinct_witness_clause(
    query: Query, schema: Schema, rel: Relation, attr: VirtualAttribute, alias: str
) -> str:
    """DISTINCT in-witness rule (domain saturation). The query returns the
    distinct values of $A_i$ among surviving rows, so once the values
    materialized on rows that DEFINITELY survive the whole query already
    witness the whole declared domain, every remaining $\\NULL$ cell is
    redundant. A value seen only on a row that might fail a sibling or lose its
    join partner is not yet a witness, so it cannot prune. With no declared
    domain, or when survival is undecidable, we admit all $\\NULL$ rows
    (return "")."""
    if attr.domain_values is None:
        return ""
    if attr.nullable:
        # A missing cell could resolve to a genuine NULL, which the final
        # DISTINCT emits as its own value but domain saturation never counts.
        return ""
    definite, _, _ = _witness_conds(query, schema, attr, "w")
    if definite is None:
        return ""
    where = " AND ".join([_mat("w", attr.name)] + definite)
    n_dom = len(attr.domain_values)
    witnessed = f"(SELECT COUNT(DISTINCT w.{attr.name}) FROM {rel.name} w WHERE {where})"
    return f"{witnessed} < {n_dom}"


def _having_witness_clause(
    query: Query, schema: Schema, agg: Aggregate, rel: Relation,
    attr: VirtualAttribute, alias: str
) -> str:
    """A $\\NULL$ cell is in nf only while its group is undecided. The witness
    builds each group from the rows that could still belong to it (``maybe``),
    brackets the aggregate between a lower and an upper bound over every
    completion (settled rows contribute their value, NULL cells their declared
    domain bound, maybe rows whichever of their contribution or absence is
    extremal), and prunes once the HAVING predicate is decided either way. With
    a single relation, no sibling, and a non-negative domain this is the
    original one-sided witness. When survival is undecidable (a blocked join
    edge) no row is definitely settled, so we admit all $\\NULL$ rows."""
    gcols = ", ".join(agg.group_by)
    # NULL-safe group match: SQL groups NULL keys together, but a bare `=`
    # never matches NULL, which would silently settle the NULL-keyed group.
    group_match = " AND ".join(
        f"({alias}.{g} = g.{g} OR ({alias}.{g} IS NULL AND g.{g} IS NULL))"
        for g in agg.group_by)
    definite, maybe, passc_list = _witness_conds(query, schema, attr, rel.name)
    if passc_list is None:
        return ""
    pop = " AND ".join(maybe) or "1=1"        # rows that could be in the group
    passc = " AND ".join(passc_list) or "1=1"  # rows definitely in the group
    A = f"{rel.name}.{attr.name}"

    miss = _missing(rel.name, attr.name)
    matc = _mat(rel.name, attr.name)

    if agg.func == "SUM" and agg.op == ">":
        dmax = attr.domain_max
        dmin = attr.domain_min
        # The witness's verdict must be REPRODUCED by the final plain-SQL
        # query, where SQL SUM skips the cells we prune. On a non-negative
        # domain both decisions transfer: a settled materialized sum above c
        # only grows as cells fill in, and a fill-to-dmax bound below c only
        # shrinks. On a domain admitting negatives (or with no declared
        # bounds) neither transfer holds, so there is no witness and every
        # missing cell in an undecided group stays necessary. The final SUM
        # also ranges over the JOIN result, so join fan-out multiplies a
        # row's contribution past any per-row bound: no witness under joins.
        if dmax is None or dmin is None or dmin < 0 or query.joins:
            return ""
        # Decided true: SQL sum over settled members exceeds c. No ELSE arm:
        # a group with no settled member sums to SQL NULL and is never
        # decided true, exactly as the final query would see it. A computed
        # genuine NULL likewise contributes nothing, matching the final SUM.
        settled = f"SUM(CASE WHEN ({passc}) AND {matc} THEN {A} END)"
        # Decided false: even filling every missing cell to dmax cannot
        # reach c; a computed NULL contributes 0, as in the final SUM.
        maxposs = f"SUM(CASE WHEN {miss} THEN {dmax} ELSE COALESCE({A}, 0) END)"
        cond = f"({settled} IS NULL OR {settled} <= {agg.c}) AND {maxposs} > {agg.c}"
    elif agg.func == "MAX" and agg.op == ">":
        settled = f"MAX(CASE WHEN ({passc}) AND {matc} THEN {A} ELSE {_below(agg.c)} END)"
        cond = f"({settled} IS NULL OR {settled} <= {agg.c})"
        if attr.domain_max is not None:
            cond += f" AND MAX(CASE WHEN {miss} THEN {attr.domain_max} ELSE {A} END) > {agg.c}"
    elif agg.func == "MIN" and agg.op == "<":
        settled = f"MIN(CASE WHEN ({passc}) AND {matc} THEN {A} ELSE {_above(agg.c)} END)"
        cond = f"({settled} IS NULL OR {settled} >= {agg.c})"
        if attr.domain_min is not None:
            cond += f" AND MIN(CASE WHEN {miss} THEN {attr.domain_min} ELSE {A} END) < {agg.c}"
    else:
        return ""

    undecided = f"SELECT {gcols} FROM {rel.name} WHERE {pop} GROUP BY {gcols} HAVING {cond}"
    return f"EXISTS (SELECT 1 FROM ({undecided}) g WHERE {group_match})"


def _below(c: float) -> str:
    # a sentinel strictly < c so a group with no settled value stays undecided
    return str(c - 1)


def _above(c: float) -> str:
    return str(c + 1)


def _topk_threshold_clause(
    query: Query, schema: Schema, tk: TopK, rel: Relation,
    attr: VirtualAttribute, alias: str
) -> str:
    """A $\\NULL$ cell is in nf only if its bound could reach the k-th value
    among rows that definitely survive the whole query. The comparison is
    non-strict: a cell whose bound EQUALS the threshold could still tie into
    the top k under the deterministic tie-break, so it stays necessary. A
    per-row bound is sharper than the uniform domain bound; with no declared
    bound, or when survival is undecidable, we admit all $\\NULL$ rows."""
    if tk.row_bound_expr is not None:
        bound = f"({tk.row_bound_expr.replace(rel.name + '.', alias + '.')})"
    else:
        b = attr.domain_max if tk.descending else attr.domain_min
        if b is None:
            return ""
        bound = str(b)
    cmp = ">=" if tk.descending else "<="
    order = "DESC" if tk.descending else "ASC"
    definite, _, _ = _witness_conds(query, schema, attr, rel.name)
    if definite is None:
        return ""
    where = " AND ".join(
        [f"{_mat(rel.name, attr.name)} AND {rel.name}.{attr.name} IS NOT NULL"]
        + definite)
    theta = (f"(SELECT {rel.name}.{attr.name} FROM {rel.name} WHERE {where} "
             f"ORDER BY {rel.name}.{attr.name} {order} LIMIT 1 OFFSET {tk.k - 1})")
    return f"({theta} IS NULL OR {bound} {cmp} {theta})"


# --------------------------------------------------------------------------- #
# Filter lifting (Section 4.4)
# --------------------------------------------------------------------------- #

def _filter_lifting_clauses(
    query: Query, schema: Schema, attr: VirtualAttribute, alias: str,
    closure: set[str],
) -> list[str]:
    """Transfer a real-side selection across an equijoin onto the probe attribute.

    Section 4.4: when the closure rule *blocks* an edge because a join key is
    virtual (R.A = S.B with A or B still NULL), the equijoin itself cannot be
    evaluated at probe time, but the real selection P on S can still prune: if
    NO row of S satisfies P, then no pair can ever pass the join plus P under
    any completion, and every cell of R is unnecessary. So the lifted clause is
    EXISTS (SELECT 1 FROM S WHERE P) with no join-back on the virtual key; a
    join-back would compare against a NULL and admit nothing.

    We only lift across edges NOT already in the closure (closure edges already
    carry S's real predicates via the Yannakakis chain), so the two mechanisms
    are complementary rather than redundant.
    """
    clauses: list[str] = []
    real_preds = query.real_predicates()
    for e in query.joins:
        if e.left == attr.relation:
            other = e.right
        elif e.right == attr.relation:
            other = e.left
        else:
            continue
        if other in closure:
            continue  # closure already carries this edge's real predicates
        other_preds = [p for p in real_preds if p.relation == other]
        if not other_preds:
            continue
        sub_alias = f"s_{other}"
        conds = [_real_pred_sql(p, sub_alias) for p in other_preds]
        clauses.append(
            f"EXISTS (SELECT 1 FROM {other} {sub_alias} WHERE " + " AND ".join(conds) + ")"
        )
    return clauses


# --------------------------------------------------------------------------- #
# Phase II: join-tree closure (Yannakakis-style semi-join reduction)
# --------------------------------------------------------------------------- #

def _closure_relations(
    query: Query, schema: Schema, attr: VirtualAttribute
) -> list[str]:
    """BFS over the join tree from R_i, admitting an edge iff its join predicate
    references only real or already-materialized columns. Edges referencing the
    probe attribute itself, or another still-NULL virtual attribute, are blocked.
    Returns the ordered list of relations in the closure (excluding R_i)."""
    adj = _neighbors(query)
    start = attr.relation
    visited = {start}
    order: list[str] = []
    frontier = [start]
    while frontier:
        cur = frontier.pop(0)
        for nbr, edge in adj[cur]:
            if nbr in visited:
                continue
            if _edge_blocked(edge, query, schema, attr):
                continue
            visited.add(nbr)
            order.append(nbr)
            frontier.append(nbr)
    return order


def _edge_blocked(
    edge: JoinEdge, query: Query, schema: Schema, attr: VirtualAttribute
) -> bool:
    """An edge is blocked if either join key is a still-NULL virtual attribute
    (the probe attribute itself, or any other unmaterialized virtual attr)."""
    for rel, key in ((edge.left, edge.left_key), (edge.right, edge.right_key)):
        vnames = schema.relation(rel).virtual_names()
        if key in vnames:
            return True
    return False


def _closure_exists_clause(
    query: Query, schema: Schema, attr: VirtualAttribute, alias: str,
    closure: list[str], virtual_mode: str = "maybe",
) -> Optional[str]:
    """Build the EXISTS semi-join chain over the closure relations, carrying
    each closure relation's real predicates (the Yannakakis reduction) and its
    virtual predicates in three-valued form. ``maybe`` (IS NULL OR passing) is
    the cross-relation co-predicate rule used by the probe: a row whose every
    join partner already fails a materialized virtual predicate can never
    appear in the answer, so it leaves the necessity filter. ``pass`` (IS NOT
    NULL AND passing) restricts to definitely-surviving partners and is used
    for the witnesses' settled populations."""
    if not closure:
        return None

    adj = _neighbors(query)
    placed = {attr.relation: alias}
    from_parts: list[str] = []
    where_parts: list[str] = []

    for rel in closure:
        rel_alias = f"c_{rel}"
        placed[rel] = rel_alias
        # connect rel to an already-placed neighbour through an UNBLOCKED edge;
        # with a parallel edge or cycle the first adjacency hit can be an edge
        # keyed by a still-virtual attribute, which would compare against NULL
        # and silently empty the chain. BFS admission guarantees an unblocked
        # connecting edge exists.
        joined = False
        for nbr, edge in adj[rel]:
            if nbr in placed and not _edge_blocked(edge, query, schema, attr):
                where_parts.append(_join_cond(edge, nbr, placed[nbr], rel, rel_alias))
                joined = True
                break
        from_parts.append(f"{rel} {rel_alias}")
        if not joined:  # pragma: no cover - closure BFS guarantees connectivity
            raise RuntimeError("closure relation not connected")
        # carry the closure relation's real predicates
        for p in query.real_predicates():
            if p.relation == rel:
                where_parts.append(_real_pred_sql(p, rel_alias))
        # and its virtual predicates in pass / maybe form
        for p in query.virtual_predicates():
            if p.relation == rel:
                v = f"{rel_alias}.{p.column}"
                lit = _sql_literal(p.value)
                if virtual_mode == "pass":
                    where_parts.append(f"({_mat(rel_alias, p.column)} AND {v} {p.op} {lit})")
                else:
                    where_parts.append(f"({_missing(rel_alias, p.column)} OR {v} {p.op} {lit})")

    from_sql = ", ".join(from_parts)
    where_sql = " AND ".join(where_parts) if where_parts else "1=1"
    return f"EXISTS (SELECT 1 FROM {from_sql} WHERE {where_sql})"


# --------------------------------------------------------------------------- #
# Full probe-query assembly
# --------------------------------------------------------------------------- #

def synthesize_probe(query: Query, schema: Schema, attr: VirtualAttribute) -> str:
    """Assemble the full probe query for one virtual attribute (Section 4.5)."""
    rel = schema.relation(attr.relation)
    alias = attr.relation  # use relation name as its own alias in the outer scope
    pk = rel.primary_key

    # LIMIT 0 (or less) returns the empty answer regardless of any cell's value,
    # so no cell is necessary for any attribute.
    if query.topk is not None and query.topk.k <= 0:
        sql = f"SELECT {alias}.{pk}\nFROM {rel.name} {alias}\nWHERE 1=0"
        _validate_sql(sql)
        return sql

    clauses: list[str] = [_missing(alias, attr.name)]

    # Real predicates that live directly on R_i prune NULL rows immediately.
    for p in query.real_predicates():
        if p.relation == attr.relation:
            clauses.append(_real_pred_sql(p, alias))

    # Conjunctive cross-attribute pruning: a row already failing a sibling virtual
    # predicate on this relation is out for good, so it leaves this attribute's
    # necessity filter too (the learned-filter / commitment rule).
    clauses += _copredicate_guards(query, schema, attr, alias)

    clauses += _phase1_clauses(query, schema, attr, alias)

    # Phase II closure computed once; filter lifting handles only edges the
    # closure rule blocked (Section 4.4), so the two are complementary.
    closure = _closure_relations(query, schema, attr)
    clauses += _filter_lifting_clauses(query, schema, attr, alias, set(closure))

    closure_clause = _closure_exists_clause(query, schema, attr, alias, closure)
    if closure_clause:
        clauses.append(closure_clause)

    where = "\n  AND ".join(clauses)
    sql = f"SELECT {alias}.{pk}\nFROM {rel.name} {alias}\nWHERE {where}"
    _validate_sql(sql)
    return sql


def _validate_sql(sql: str) -> None:
    """Parse the synthesized probe with sqlglot to confirm it is well-formed SQL
    (the parser dependency the paper cites in Section 6.2). A no-op if sqlglot is
    unavailable; parse errors surface synthesis bugs early."""
    if _HAVE_SQLGLOT:
        sqlglot.parse_one(sql)


def render_final_query(query: Query, schema: Schema) -> str:
    """The user's query Q as plain SQL, run on the materialized state in Phase III."""
    aliases = {r: r for r in query.relations}
    from_parts = [f"{r} {aliases[r]}" for r in query.relations]
    where_parts: list[str] = []
    for e in query.joins:
        where_parts.append(_join_cond(e, e.left, aliases[e.left], e.right, aliases[e.right]))
    for p in query.predicates:
        where_parts.append(_real_pred_sql(p, p.relation))

    # DISTINCT on a virtual attribute: rows Farsight pruned stay unmaterialized
    # precisely because their value is already witnessed, so excluding them
    # preserves the distinct set. The guard reads the materialization flag, so
    # a computed genuine NULL stays in the answer as its own distinct value.
    # It is a no-op for fully-materialized strategies.
    if query.distinct_key is not None:
        d_rel, d_col = query.distinct_key
        if d_col in schema.relation(d_rel).virtual_names():
            where_parts.append(_mat(d_rel, d_col))

    # TOP-K on a virtual sort key: the same guard, for the same reason. A row
    # Farsight left unmaterialized cannot reach the top k (the threshold rule).
    if query.topk is not None and query.topk.column_is_virtual:
        where_parts.append(_mat(query.topk.relation, query.topk.column))

    sql = f"SELECT {query.select}\nFROM " + ", ".join(from_parts)
    if where_parts:
        sql += "\nWHERE " + " AND ".join(where_parts)

    if query.aggregate:
        a = query.aggregate
        sql += "\nGROUP BY " + ", ".join(f"{a.relation}.{g}" for g in a.group_by)
        sql += f"\nHAVING {a.func}({a.relation}.{a.column}) {a.op} {a.c}"
    if query.topk:
        t = query.topk
        order = "DESC" if t.descending else "ASC"
        # Deterministic tie-break on the primary key so ties at the threshold
        # resolve identically under every strategy and engine; NULLS LAST pins
        # where a computed genuine NULL sorts, for the same reason.
        tpk = schema.relation(t.relation).primary_key
        sql += (f"\nORDER BY {t.relation}.{t.column} {order} NULLS LAST, "
                f"{t.relation}.{tpk}\nLIMIT {t.k}")
    return sql
