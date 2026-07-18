"""Synthetic structural workload over a semantic e-commerce schema.

Two relations:
  PRODUCTS(PID, PRICE, BRAND, DEFECT_LEVEL*)
  REVIEWS(RID, PID, LENGTH, NEGATIVITY*)

NEGATIVITY (a model-rated [0,1] score read from the review text) and DEFECT_LEVEL
(a categorical defect grade read from the product image) are virtual. Enrichment
functions are deterministic mocks of the row's real attributes, so Offline / Naive
/ Farsight all agree on the same ground truth; this isolates the structural call
count from model quality. The five queries exercise the pruning paths:
  - selection on a virtual attribute (real-predicate push under the enrichment),
  - join (defect+complaint: join-tree closure + real-predicate push),
  - GROUP BY / HAVING on a virtual attribute (HAVING witness),
  - TOP-K on a virtual attribute (per-row domain-bound threshold),
  - DISTINCT on a virtual attribute (domain saturation).

The schema and mocks are a relabeling of an earlier TPC-H-style structural
microbenchmark; the data distribution, thresholds, and per-row bound are
unchanged, so every count is identical, only the names are semantic.
"""

from __future__ import annotations

import random

from farsight.enrichment import EnrichmentCounter
from farsight.schema import (
    Aggregate,
    JoinEdge,
    Predicate,
    Query,
    Relation,
    Schema,
    TopK,
    VirtualAttribute,
)

# Declared domains
NEGATIVITY_MAX = 1.0
DEFECT_VALUES = ("Low", "Medium", "High")


# --------------------------------------------------------------------------- #
# Deterministic enrichment mocks (pure functions of real attributes)
# --------------------------------------------------------------------------- #

# Per-row a-priori upper bound on NEGATIVITY, derived from the cheap real column
# LENGTH (LENGTH in 1..50, review length). The enrichment honors value <=
# LENGTH / 50, so a long review can read very negative but a short one provably
# cannot. The Top-K probe uses this exact expression to prune (see
# NEGATIVITY_ROW_BOUND_EXPR).
NEGATIVITY_ROW_BOUND_EXPR = "REVIEWS.LENGTH / 50.0"


def _negativity_value(row: dict) -> float:
    # Deterministic pseudo-score, scaled to honor value <= LENGTH / 50 so the
    # per-row Top-K bound is sound.
    h = (row["PID"] * 2654435761 + int(row["LENGTH"]) * 40503) % 1000
    frac = h / 1000.0
    bound = int(row["LENGTH"]) / 50.0
    return round(frac * bound, 4)


def _defect_value(row: dict) -> str:
    h = (row["PID"] * 2246822519 + int(row["PRICE"])) % 3
    return DEFECT_VALUES[h]


def make_schema(counter: EnrichmentCounter) -> Schema:
    def negativity_fn(row):
        counter.record("NEGATIVITY")
        return _negativity_value(row)

    def defect_fn(row):
        counter.record("DEFECT_LEVEL")
        return _defect_value(row)

    negativity = VirtualAttribute("NEGATIVITY", "REVIEWS", negativity_fn, cost=1.5,
                                  domain_min=0.0, domain_max=NEGATIVITY_MAX)
    defect = VirtualAttribute("DEFECT_LEVEL", "PRODUCTS", defect_fn, cost=1.0,
                              domain_values=DEFECT_VALUES)
    products = Relation("PRODUCTS", "PID",
                        ("PID", "PRICE", "BRAND"), (defect,))
    reviews = Relation("REVIEWS", "RID",
                       ("RID", "PID", "LENGTH"), (negativity,))
    return Schema((products, reviews))


# --------------------------------------------------------------------------- #
# Dataset generation
# --------------------------------------------------------------------------- #

def generate_data(n_products: int = 2000, reviews_per_product_max: int = 4, seed: int = 7):
    rng = random.Random(seed)
    products = []
    reviews = []
    rid = 1
    for pid in range(1, n_products + 1):
        price = rng.randint(500, 12000)
        brand = rng.randint(1, 200)
        products.append({"PID": pid, "PRICE": price, "BRAND": brand})
        n_reviews = rng.randint(1, reviews_per_product_max)
        for _ in range(n_reviews):
            reviews.append({
                "RID": rid,
                "PID": pid,
                "LENGTH": rng.randint(1, 50),
            })
            rid += 1
    return products, reviews


def generate_tpch_data(sf: float = 0.01, n_products: int | None = None,
                       seed: int = 7):
    """Scale the structural workload with TPC-H's data generator. We use TPC-H's
    ORDERS / LINEITEM purely as a standard, scalable source of join-structured
    volume, mapping it into the SAME PRODUCTS / REVIEWS schema shape the workload
    uses (single-column PK; the deterministic mocks key off PID / LENGTH / PRICE).
    LINEITEM's composite key is replaced by a surrogate single-column RID.

    Returns ``(products, reviews)`` in the same dict form as ``generate_data`` so
    every strategy, probe, and query runs unchanged. Raises if the extension
    cannot be loaded (the caller falls back to the synthetic generator).

    LENGTH is rescaled to 1..50 (matching the synthetic range) so the per-row
    Top-K bound (NEGATIVITY <= LENGTH / 50) stays valid on the scaled rows.
    """
    import duckdb
    con = duckdb.connect(":memory:")
    con.execute("INSTALL tpch")
    con.execute("LOAD tpch")
    con.execute(f"CALL dbgen(sf={sf})")
    limit = "" if n_products is None else f" LIMIT {n_products}"
    ords = con.execute(
        "SELECT o_orderkey, o_totalprice, o_custkey FROM orders "
        f"ORDER BY o_orderkey{limit}").fetchall()
    pids = {int(o[0]) for o in ords}
    products = [{"PID": int(k), "PRICE": float(tp), "BRAND": int(ck)}
                for (k, tp, ck) in ords]
    lines = con.execute(
        "SELECT l_orderkey, l_quantity FROM lineitem ORDER BY l_orderkey, "
        "l_linenumber").fetchall()
    con.close()
    reviews = []
    rid = 1
    for (pid, qty) in lines:
        if int(pid) not in pids:
            continue
        # rescale TPC-H quantity (1..50 already, but clamp to be safe)
        ln = max(1, min(50, int(round(float(qty)))))
        reviews.append({"RID": rid, "PID": int(pid), "LENGTH": ln})
        rid += 1
    return products, reviews


# --------------------------------------------------------------------------- #
# Workload queries
# --------------------------------------------------------------------------- #

def selection_query() -> Query:
    """Selection mixing a real and a virtual predicate: very negative long
    reviews. The real predicate LENGTH > 40 prunes most rows before any
    NEGATIVITY is computed, and Farsight pushes it under the enrichment. Naive
    ignores it and enriches every NEGATIVITY cell, so this query isolates the
    selection optimization (pushing a real predicate under the virtual one)."""
    return Query(
        name="selection_on_virtual",
        relations=("REVIEWS",),
        predicates=(
            Predicate("REVIEWS", "LENGTH", ">", 40, is_virtual=False),
            Predicate("REVIEWS", "NEGATIVITY", ">", 0.9, is_virtual=True),
        ),
        select="REVIEWS.RID, REVIEWS.PID, REVIEWS.NEGATIVITY",
    )


def join_query() -> Query:
    """Defect-and-complaint join on the generated dataset (join + real push):
    expensive, image-defective products with a very negative review."""
    return Query(
        name="defect_complaint_join",
        relations=("REVIEWS", "PRODUCTS"),
        joins=(JoinEdge("REVIEWS", "PID", "PRODUCTS", "PID"),),
        predicates=(
            Predicate("REVIEWS", "NEGATIVITY", ">", 0.8, is_virtual=True),
            Predicate("PRODUCTS", "DEFECT_LEVEL", "=", "High", is_virtual=True),
            Predicate("PRODUCTS", "PRICE", ">", 9000, is_virtual=False),
        ),
        select="REVIEWS.RID, REVIEWS.NEGATIVITY, PRODUCTS.PID, PRODUCTS.DEFECT_LEVEL",
    )


def having_query() -> Query:
    """GROUP BY / HAVING on a virtual attribute: products whose worst review is
    very negative (max review negativity > 0.95).

    The aggregate appears only in HAVING (a filter), not in SELECT. This is the
    scope of the HAVING-witness rule (Section 4.2): the necessity filter decides
    which *groups* survive, so we project the group key. Projecting
    MAX(NEGATIVITY) itself would make every potentially-maximal cell necessary
    for the output value, which the witness check does not (and should not) cover.
    """
    return Query(
        name="having_on_virtual",
        relations=("REVIEWS",),
        aggregate=Aggregate(
            relation="REVIEWS", group_by=("PID",),
            func="MAX", column="NEGATIVITY", op=">", c=0.95, column_is_virtual=True,
        ),
        select="DISTINCT REVIEWS.PID",
    )


def topk_query(k: int = 20) -> Query:
    """TOP-K on a virtual attribute: the k most negative reviews.

    Pruning uses a PER-ROW bound (``row_bound_expr``): each row's NEGATIVITY is
    known a priori to be <= LENGTH / 50 from the cheap real column LENGTH. A row
    is pruned iff that bound <= theta_k (the k-th largest materialized
    NEGATIVITY). A uniform global domain bound (NEGATIVITY <= 1.0, same for every
    row) could never prune; the per-row bound can.
    """
    return Query(
        name="topk_on_virtual",
        relations=("REVIEWS",),
        topk=TopK(relation="REVIEWS", column="NEGATIVITY", k=k, descending=True,
                  column_is_virtual=True, row_bound_expr=NEGATIVITY_ROW_BOUND_EXPR),
        select="REVIEWS.RID, REVIEWS.NEGATIVITY",
    )


def distinct_query() -> Query:
    """DISTINCT on a virtual attribute: the set of distinct DEFECT_LEVEL values
    among expensive products. The DISTINCT in-witness rule (Section 4.2) prunes a
    NULL cell once every value it could take is already witnessed by a
    materialized row, so its savings grow sharply as the cache warms."""
    return Query(
        name="distinct_on_virtual",
        relations=("PRODUCTS",),
        predicates=(
            Predicate("PRODUCTS", "PRICE", ">", 6000, is_virtual=False),
        ),
        distinct_key=("PRODUCTS", "DEFECT_LEVEL"),
        select="DISTINCT PRODUCTS.DEFECT_LEVEL",
    )


def all_queries() -> list[Query]:
    return [selection_query(), join_query(), having_query(), topk_query(),
            distinct_query()]
