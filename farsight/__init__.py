"""Farsight: necessity-filter middleware over an unmodified SQL engine.

Public surface used by the experiments and tests.
"""

from .allocate import (
    RateRankAllocator,
    RateRankPerCostAllocator,
    allocate_budget,
    allocate_round_robin,
)
from .canonical import build_query, build_schema, load_canonical
from .conformance import check_conformance
from .database import (
    create_schema,
    declare_attribute,
    fetch_row,
    load_rows,
    write_back,
    write_back_many,
)
from .engine import Engine
from .enrichment import EnrichmentCounter
from .invalidate import invalidate_attribute, invalidate_cells, sync_versions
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
    audit_sample,
    run_farsight,
    run_naive,
    run_offline,
    run_operator_pipeline,
    run_static,
)

__all__ = [
    "RateRankAllocator",
    "RateRankPerCostAllocator",
    "allocate_budget",
    "allocate_round_robin",
    "check_conformance",
    "invalidate_attribute",
    "invalidate_cells",
    "sync_versions",
    "build_query",
    "build_schema",
    "load_canonical",
    "create_schema",
    "declare_attribute",
    "fetch_row",
    "load_rows",
    "write_back",
    "write_back_many",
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
    "audit_sample",
    "run_farsight",
    "run_naive",
    "run_offline",
    "run_operator_pipeline",
    "run_static",
]
