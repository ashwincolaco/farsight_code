"""The canonical Crisis-Triage example (Sections 2.1 / 5.5).

Schema:  LINEITEM(ORDERKEY, QUANTITY, RISK*), ORDERS(ORDERKEY, TOTALPRICE, SLA_RISK*).
Query:   SELECT * FROM LINEITEM L JOIN ORDERS O ON L.ORDERKEY = O.ORDERKEY
         WHERE L.RISK > 0.8 AND O.SLA_RISK = 'High' AND O.TOTALPRICE > 5000

Farsight must enrich exactly 2 cells (L.RISK[1001], O.SLA_RISK[1001]).
"""

from __future__ import annotations

from .database import create_schema, load_rows
from .engine import Engine
from .enrichment import EnrichmentCounter, make_risk_fn, make_sla_fn
from .schema import (
    JoinEdge,
    Predicate,
    Query,
    Relation,
    Schema,
    VirtualAttribute,
)

LINEITEM_ROWS = [
    {"ORDERKEY": 1001, "QUANTITY": 24},
    {"ORDERKEY": 1002, "QUANTITY": 10},
    {"ORDERKEY": 1003, "QUANTITY": 30},
    {"ORDERKEY": 1004, "QUANTITY": 15},
]

ORDERS_ROWS = [
    {"ORDERKEY": 1001, "TOTALPRICE": 8000},
    {"ORDERKEY": 1002, "TOTALPRICE": 2000},
    {"ORDERKEY": 1005, "TOTALPRICE": 6000},
]


def build_schema(counter: EnrichmentCounter) -> Schema:
    risk = VirtualAttribute(
        name="RISK", relation="LINEITEM",
        enrich=make_risk_fn(counter), cost=1.5,
        domain_min=0.0, domain_max=1.0,
    )
    sla = VirtualAttribute(
        name="SLA_RISK", relation="ORDERS",
        enrich=make_sla_fn(counter), cost=1.0,
        domain_values=("Low", "Medium", "High"),
    )
    lineitem = Relation("LINEITEM", "ORDERKEY", ("ORDERKEY", "QUANTITY"), (risk,))
    orders = Relation("ORDERS", "ORDERKEY", ("ORDERKEY", "TOTALPRICE"), (sla,))
    return Schema((lineitem, orders))


def build_query() -> Query:
    return Query(
        name="crisis_triage",
        relations=("LINEITEM", "ORDERS"),
        joins=(JoinEdge("LINEITEM", "ORDERKEY", "ORDERS", "ORDERKEY"),),
        predicates=(
            Predicate("LINEITEM", "RISK", ">", 0.8, is_virtual=True),
            Predicate("ORDERS", "SLA_RISK", "=", "High", is_virtual=True),
            Predicate("ORDERS", "TOTALPRICE", ">", 5000, is_virtual=False),
        ),
        select="L.ORDERKEY, L.QUANTITY, L.RISK, O.TOTALPRICE, O.SLA_RISK".replace(
            "L.", "LINEITEM.").replace("O.", "ORDERS."),
    )


def load_canonical(engine: Engine, schema: Schema):
    create_schema(engine, schema, text_virtual={("ORDERS", "SLA_RISK")})
    load_rows(engine, schema.relation("LINEITEM"), LINEITEM_ROWS)
    load_rows(engine, schema.relation("ORDERS"), ORDERS_ROWS)
