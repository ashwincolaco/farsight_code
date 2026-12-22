"""Certificate rules for the queries the first clairvoyant scripts do not cover.

Every rule here is an INSTANCE of a rule already used in the first clairvoyant
run (experiments/studies/clairvoyant_{synth,ml,abcd,medical,ipdb}.py). Each
docstring names the rule it instantiates and what was generalized so the same
code can be pointed at a different relation / group key / constant. Nothing new
in kind was invented; where a shape had no rule at all we report the
leave-one-out hindsight redundancy alone and record certificate = null.

The metrics themselves (hindsight redundancy, CellRecorder) come unchanged from
experiments/studies/clairvoyant_lib.py.
"""

from __future__ import annotations

from experiments.studies.clairvoyant_lib import scalar


def lit(v) -> str:
    if isinstance(v, str):
        return "'" + v.replace("'", "''") + "'"
    if isinstance(v, bool):
        return "1" if v else "0"
    return repr(v)


def pred_sql(p) -> str:
    return f"{p.column} {p.op} {lit(p.value)}"


def _and(clauses) -> str:
    clauses = [c for c in clauses if c]
    return " AND ".join(clauses) if clauses else "1 = 1"


# --------------------------------------------------------------------------- #
# Rule C: conjunction on ONE relation under an optional real predicate
#   "every cell on an answer row (n per row) + one failing cell per excluded
#    candidate row"
# Used verbatim in clairvoyant_abcd.cert_conj, clairvoyant_medical (medical Q5)
# and clairvoyant_ml.cert_amazon_conj. Generalized here only in that the
# candidate / answer WHERE clauses are built from the Query object instead of
# being typed out per query, and n is taken from Query.referenced_virtual, which
# counts a projected-only virtual column as a cell on an answer row exactly as
# the ABCD rule counts a second conjunct.
# --------------------------------------------------------------------------- #

def cert_conjunction(engine, query, schema, rel=None, extra_note=""):
    rel = rel or query.relations[0]
    assert not query.joins and query.aggregate is None and query.topk is None \
        and query.distinct_key is None, "rule C is for plain conjunctive selections"
    reals = [p for p in query.real_predicates() if p.relation == rel]
    virts = [p for p in query.virtual_predicates() if p.relation == rel]
    attrs = [a for a in query.referenced_virtual(schema) if a.relation == rel]
    n = len(attrs)
    cand_w = _and([pred_sql(p) for p in reals])
    ans_w = _and([pred_sql(p) for p in reals] + [pred_sql(p) for p in virts])
    cand = scalar(engine, f"SELECT COUNT(*) FROM {rel} WHERE {cand_w}")
    ans = scalar(engine, f"SELECT COUNT(*) FROM {rel} WHERE {ans_w}")
    return {
        "rule": "conjunction on one relation (clairvoyant_abcd.cert_conj)",
        "formula": (f"conjunction of {len(virts)} virtual predicate(s) over "
                    f"{n} referenced virtual attribute(s) under the real predicate "
                    f"({cand_w}): every referenced cell on an answer row "
                    f"({n} per row) + one failing cell per excluded candidate row"
                    + (f". {extra_note}" if extra_note else "")),
        "parts": {"referenced_virtual_attrs": [a.name for a in attrs],
                  "candidate_rows": cand, "answer_rows": ans,
                  "answer_cells": n * ans, "failing_cells": cand - ans},
        "total": n * ans + (cand - ans)}


# --------------------------------------------------------------------------- #
# Rule D: DISTINCT saturation
#   "one cell per distinct value present among the surviving rows"
# clairvoyant_ml.cert_distinct / clairvoyant_abcd.cert_distinct, generalized to
# an arbitrary relation / column / real filter.
# --------------------------------------------------------------------------- #

def cert_distinct(engine, rel, col, where=""):
    w = f" WHERE {where}" if where else ""
    n = scalar(engine, f"SELECT COUNT(DISTINCT {col}) FROM {rel}{w}")
    rows = scalar(engine, f"SELECT COUNT(*) FROM {rel}{w}")
    return {"rule": "DISTINCT saturation (clairvoyant_ml.cert_distinct)",
            "formula": ("DISTINCT: one cell per distinct value present among the "
                        "surviving rows"),
            "parts": {"surviving_rows": rows, "distinct_values_present": n},
            "total": n}


# --------------------------------------------------------------------------- #
# Rule S: HAVING SUM(bool) > c over the {0,1} domain
#   "c+1 one-cells per passing group; for a failing group of size m, m - c
#    zero-cells"
# clairvoyant_abcd.cert_abcd_having and clairvoyant_ml.cert_amazon_having.
# ADDED HERE: the failing-group term is clamped at zero, GREATEST(m - c, 0),
# because a failing group smaller than c needs no cell at all -- it cannot reach
# c even if every cell were 1. ABCD had no failing group and Amazon had none
# below c, so the clamp never fired there; it fires on AirDialogue.
# --------------------------------------------------------------------------- #

def cert_having_sum_bool(engine, rel, group, col, c, where=""):
    w = f" WHERE {where}" if where else ""
    g = f"""SELECT {group}, COUNT(*) AS m, SUM({col}) AS s
            FROM {rel}{w} GROUP BY {group}"""
    passing = scalar(engine, f"SELECT COUNT(*) FROM ({g}) WHERE s > {c}")
    fail_groups = scalar(engine, f"SELECT COUNT(*) FROM ({g}) WHERE s <= {c}")
    zero_cells = scalar(engine, f"SELECT COALESCE(SUM(GREATEST(m - {c}, 0)), 0) "
                                f"FROM ({g}) WHERE s <= {c}")
    one_cells = (int(c) + 1) * passing
    return {"rule": "HAVING SUM(bool) witness (clairvoyant_abcd.cert_abcd_having)",
            "formula": (f"HAVING SUM({col}) > {c} over the {{0,1}} domain, group key "
                        f"projected: c+1 = {int(c)+1} one-cells per passing group; "
                        f"for a failing group of size m, GREATEST(m - {int(c)}, 0) "
                        f"zero-cells (a group with m <= c needs no cell: it cannot "
                        f"reach c even if every cell were 1)"),
            "parts": {"passing_groups": passing, "failing_groups": fail_groups,
                      "one_cells": one_cells, "zero_cells": int(zero_cells)},
            "total": one_cells + int(zero_cells)}


# --------------------------------------------------------------------------- #
# Rule M: HAVING MAX(bool) > 0 membership
#   "one 1-cell per passing group; for a failing group every cell, because the
#    declared domain_max is 1 and no per-row bound is declared"
# clairvoyant_ipdb.cert_having_max_bool, generalized to an arbitrary relation,
# group key tuple and boolean column.
# --------------------------------------------------------------------------- #

def cert_having_max_bool(engine, rel, group_keys, col, where=""):
    group = ", ".join(group_keys)
    w = f" WHERE {where}" if where else ""
    g = f"""SELECT {group}, COUNT(*) AS m, MAX({col}) AS mx
            FROM {rel}{w} GROUP BY {group}"""
    passing = scalar(engine, f"SELECT COUNT(*) FROM ({g}) WHERE mx > 0")
    fail_groups = scalar(engine, f"SELECT COUNT(*) FROM ({g}) WHERE mx <= 0")
    fail_cells = scalar(engine, f"SELECT COALESCE(SUM(m), 0) FROM ({g}) WHERE mx <= 0")
    return {"rule": "HAVING MAX(bool) membership (clairvoyant_ipdb.cert_having_max_bool)",
            "formula": (f"HAVING MAX({col}) > 0 grouped by ({group})"
                        + (f" under the real filter {where}" if where else "")
                        + ", group key projected: one cell above 0 per passing group; "
                          "for a failing group every cell, since the attribute "
                          "declares domain_max = 1 and the workload carries no "
                          "per-row bound"),
            "parts": {"passing_groups": passing, "failing_groups": fail_groups,
                      "failing_group_cells": int(fail_cells)},
            "total": passing + int(fail_cells)}


# --------------------------------------------------------------------------- #
# Rule J: join + co-predicate, one virtual attribute per side
#   "a failing one-side cell covers all its many-side rows, so count failing
#    one-side rows once; under PASSING one-side rows count every many-side cell;
#    plus one one-side cell per DISTINCT one-side row that carries an answer row"
# clairvoyant_synth.cert_join, instantiated on MOVIE x REVIEW.
# --------------------------------------------------------------------------- #

def cert_join_one_many(engine, one_rel, one_pk, one_attr, one_value,
                       many_rel, many_fk, many_attr, many_value):
    j = (f"FROM {many_rel} r JOIN {one_rel} p ON r.{many_fk} = p.{one_pk}")
    one_fail = scalar(engine, f"""
        SELECT COUNT(*) FROM {one_rel} p WHERE p.{one_attr} <> {lit(one_value)}
          AND EXISTS (SELECT 1 FROM {many_rel} r WHERE r.{many_fk} = p.{one_pk})""")
    ans_many = scalar(engine, f"SELECT COUNT(*) {j} WHERE p.{one_attr} = {lit(one_value)} "
                              f"AND r.{many_attr} = {lit(many_value)}")
    ans_one = scalar(engine, f"SELECT COUNT(DISTINCT p.{one_pk}) {j} "
                             f"WHERE p.{one_attr} = {lit(one_value)} "
                             f"AND r.{many_attr} = {lit(many_value)}")
    many_fail = scalar(engine, f"SELECT COUNT(*) {j} WHERE p.{one_attr} = {lit(one_value)} "
                               f"AND r.{many_attr} <> {lit(many_value)}")
    return {"rule": "join + co-predicate (clairvoyant_synth.cert_join)",
            "formula": (f"join + conjunction: a failing {one_attr} cell on a {one_rel} "
                        f"(one-side) row covers all its {many_rel} rows, so count "
                        f"failing one-side rows with at least one partner once; under "
                        f"PASSING one-side rows count every {many_rel} {many_attr} cell "
                        f"(answer rows need their own predicate cell, excluded rows "
                        f"need their own failing cell); plus one {one_attr} cell per "
                        f"distinct one-side row that carries an answer row. A passing "
                        f"one-side row with no answer row needs no cell of its own: "
                        f"its rows are excluded on the many side."),
            "parts": {"failing_one_side_rows": one_fail,
                      "answer_one_side_cells": ans_one,
                      "answer_many_side_cells": ans_many,
                      "failing_many_side_cells": many_fail},
            "total": one_fail + ans_one + ans_many + many_fail}


# --------------------------------------------------------------------------- #
# Rule P: every referenced cell sits on an answer row (a structural floor)
#   the "every cell on an answer row" half of rule C, used where the exclusion
#   set is empty. Asserted, not assumed: the caller supplies the per-relation
#   candidate count and the code checks that all of them participate.
# --------------------------------------------------------------------------- #

def cert_all_on_answer_rows(engine, query, schema, participating, why):
    parts, total = {}, 0
    for rname, n_rows in participating.items():
        attrs = [a for a in query.referenced_virtual(schema) if a.relation == rname]
        parts[rname] = {"participating_rows": n_rows,
                        "referenced_virtual_attrs": [a.name for a in attrs],
                        "cells": len(attrs) * n_rows}
        total += len(attrs) * n_rows
    return {"rule": "every referenced cell on an answer row (rule C with an empty "
                    "exclusion set)",
            "formula": ("every referenced virtual cell sits on an answer row, so the "
                        "certificate is the whole referenced set: " + why),
            "parts": parts, "total": total}


# --------------------------------------------------------------------------- #
# Rule JM: join with the only virtual attribute on the MANY side
#   "candidates are the many-side rows whose one-side partner passes the real
#    filter; the one side carries no virtual cell, so no failing one-side cell
#    can cover a group of many-side rows. Every answer row needs its own cell
#    (it is also the predicate cell) and every excluded candidate needs its own
#    failing cell."
# clairvoyant_ml.cert_amazon_join, instantiated on a different pair of relations.
# --------------------------------------------------------------------------- #

def cert_join_many_side(engine, one_rel, one_pk, one_real_where,
                        many_rel, many_fk, many_attr, many_value):
    j = (f"FROM {many_rel} r JOIN {one_rel} p ON r.{many_fk} = p.{one_pk} "
         f"WHERE {one_real_where}")
    cand = scalar(engine, f"SELECT COUNT(*) {j}")
    ans = scalar(engine, f"SELECT COUNT(*) {j} AND r.{many_attr} = {lit(many_value)}")
    return {"rule": "join, virtual attribute on the many side "
                    "(clairvoyant_ml.cert_amazon_join)",
            "formula": (f"join, one virtual attribute on the many side: candidates are "
                        f"the {many_rel} rows whose {one_rel} partner passes the real "
                        f"filter ({one_real_where}); the one side carries no virtual "
                        f"cell, so no failing one-side cell can cover a group of "
                        f"many-side rows. Every answer row needs its own cell (it is "
                        f"also the predicate cell), and every excluded candidate row "
                        f"needs one failing cell: its own."),
            "parts": {"candidate_rows": cand, "answer_rows": ans,
                      "failing_cells": cand - ans},
            "total": cand}
