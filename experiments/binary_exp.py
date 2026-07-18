"""Section 4 binary-predicate decomposition: decomposed vs direct-binary.

Sweeps the CPU / Motherboard table size and records model-call counts for the
DECOMPOSED strategy (unary probe machinery, O(|R|+|S|) unary calls) and the
DIRECT-BINARY cross-product baseline (O(|R|*|S|) binary calls). Confirms the two
return the identical compatible-pair set at every size (exactness).

Results -> results/binary.json; figure built by figures.py.
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from farsight import binary as B
from farsight.engine import Engine
from farsight.enrichment import EnrichmentCounter

RESULTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

SIZES = (20, 40, 60, 80, 120)


def run(backend=None, seed=11):
    rows = []
    for n in SIZES:
        counter = EnrichmentCounter()
        schema = B.make_schema(counter)
        binp = B.build_binary_predicate(counter)
        decomp = B.build_decomposition(schema, binp)
        cpus, mbs = B.generate_data(n_cpu=n, n_mb=n, seed=seed)

        e = Engine(backend); B.load_db(e, schema, cpus, mbs)
        dec = B.run_decomposed(e, decomp, schema, counter); e.close()
        e = Engine(backend); B.load_db(e, schema, cpus, mbs)
        dirb = B.run_direct_binary(e, decomp, schema, counter); e.close()
        assert dec.answer == dirb.answer, n  # exactness
        rows.append({
            "n": n,
            "in_stock_cpu": sum(c["IN_STOCK"] for c in cpus),
            "in_stock_mb": sum(m["IN_STOCK"] for m in mbs),
            "decomposed_calls": dec.enrich_count,
            "direct_binary_calls": dirb.enrich_count,
            "pairs": len(dec.answer),
        })
    backend_used = Engine(backend).backend
    return rows, backend_used


def main():
    rows, backend_used = run()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "binary.json")
    with open(path, "w") as f:
        json.dump({"backend": backend_used, "rows": rows}, f, indent=2)

    print(f"backend: {backend_used}")
    print(f"{'n':>5}{'decomposed':>12}{'direct_binary':>15}{'reduction':>11}{'pairs':>7}")
    for r in rows:
        red = r["direct_binary_calls"] / max(r["decomposed_calls"], 1)
        print(f"{r['n']:>5}{r['decomposed_calls']:>12}{r['direct_binary_calls']:>15}"
              f"{red:>10.1f}x{r['pairs']:>7}")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
