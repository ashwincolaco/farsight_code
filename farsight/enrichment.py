"""Deterministic, counted enrichment-function mocks.

Each ``f_{A_i}`` is a pure function of a tuple's other (real) attributes. Every
invocation is counted via a shared ``EnrichmentCounter`` so the experiments can
report the number of enrichment calls per strategy. An optional fixed per-call
cost (a sleep) simulates the dominant LM / ML / API latency.
"""

from __future__ import annotations

import time
from collections import Counter


class EnrichmentCounter:
    """Counts enrichment calls per attribute and (optionally) simulates latency."""

    def __init__(self, call_latency: float = 0.0):
        self.counts: Counter = Counter()
        self.call_latency = call_latency

    def record(self, attr: str) -> None:
        self.counts[attr] += 1
        if self.call_latency:
            time.sleep(self.call_latency)

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def reset(self) -> None:
        self.counts.clear()


# --------------------------------------------------------------------------- #
# Canonical Crisis-Triage mocks (Section 5.5 worked example).
# Deterministic on ORDERKEY. f_RISK(1001)=0.83, f_SLA_RISK(1001)='High'.
# --------------------------------------------------------------------------- #

_RISK_TABLE = {1001: 0.83, 1002: 0.40, 1003: 0.20, 1004: 0.90}
_SLA_TABLE = {1001: "High", 1002: "Low", 1005: "Medium"}


def make_risk_fn(counter: EnrichmentCounter, attr: str = "RISK"):
    def f(row: dict):
        counter.record(attr)
        return _RISK_TABLE[row["ORDERKEY"]]
    return f


def make_sla_fn(counter: EnrichmentCounter, attr: str = "SLA_RISK"):
    def f(row: dict):
        counter.record(attr)
        return _SLA_TABLE[row["ORDERKEY"]]
    return f
