"""Farsight: necessity-filter middleware over an unmodified SQL engine.

Public surface used by the experiments and tests.
"""

from .allocate import allocate_budget
from .canonical import build_query, build_schema, load_canonical
from .database import create_schema, fetch_row, load_rows, write_back
from .engine import Engine
from .enrichment import EnrichmentCounter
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
from .sqlsynth import render_final_query, synthesize_probe
from .strategies import (
    Result,
    run_farsight,
    run_naive,
    run_offline,
    run_operator_pipeline,
    run_static,
)

__all__ = [
    "allocate_budget",
    "build_query",
    "build_schema",
    "load_canonical",
    "create_schema",
    "fetch_row",
    "load_rows",
    "write_back",
    "Engine",
    "EnrichmentCounter",
    "Aggregate",
    "JoinEdge",
    "Predicate",
    "Query",
    "Relation",
    "Schema",
    "TopK",
    "VirtualAttribute",
    "render_final_query",
    "synthesize_probe",
    "Result",
    "run_farsight",
    "run_naive",
    "run_offline",
    "run_operator_pipeline",
    "run_static",
]
