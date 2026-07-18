"""Host SQL engine wrapper.

Farsight is middleware over an unmodified, DB-API-compatible SQL engine. We
target DuckDB, but fall back to Python's stdlib ``sqlite3`` if DuckDB is not
installed. Both are driven through the same thin interface, which directly
reinforces the paper's engine-independence claim (Section 6.5): the same probe
queries, UPDATEs, and final query run unchanged against either backend.
"""

from __future__ import annotations

from typing import Any, Optional

try:
    import duckdb  # type: ignore
    _HAVE_DUCKDB = True
except Exception:  # pragma: no cover - exercised only without duckdb
    _HAVE_DUCKDB = False

import sqlite3


class Engine:
    """A minimal DB-API wrapper over DuckDB or sqlite3."""

    def __init__(self, backend: Optional[str] = None):
        if backend is None:
            backend = "duckdb" if _HAVE_DUCKDB else "sqlite"
        if backend == "duckdb" and not _HAVE_DUCKDB:
            raise RuntimeError("duckdb backend requested but duckdb is not installed")
        self.backend = backend
        if backend == "duckdb":
            self._con = duckdb.connect(database=":memory:")
        elif backend == "sqlite":
            self._con = sqlite3.connect(":memory:")
        else:
            raise ValueError(f"unknown backend {backend!r}")

    # ----- standard SQL paths only ----- #

    def execute(self, sql: str, params: Optional[tuple] = None) -> None:
        cur = self._con.cursor()
        if params is None:
            cur.execute(sql)
        else:
            cur.execute(sql, params)

    def query(self, sql: str, params: Optional[tuple] = None) -> list[tuple]:
        cur = self._con.cursor()
        if params is None:
            cur.execute(sql)
        else:
            cur.execute(sql, params)
        return [tuple(r) for r in cur.fetchall()]

    def query_one_column(self, sql: str, params: Optional[tuple] = None) -> list[Any]:
        return [row[0] for row in self.query(sql, params)]

    def placeholder(self) -> str:
        return "?"

    def close(self) -> None:
        self._con.close()
