"""The join-selectivity sweep of Appendix B.6.

Runs experiments/scaling.py's ``run()`` unchanged (TPC-H via DuckDB dbgen,
1,000 orders, the defect+complaint join at six real-predicate selectivities,
Naive / OperatorPipeline / Farsight, every answer asserted equal to
run_offline on a fresh engine). run_farsight is called there with no allocator
argument, so Farsight uses the prototype's default, rate rank.

Run:  .venv/bin/python experiments/paper/scaling.py
Out:  results/paper/scaling.json (the format of results/scaling.json)
"""

from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from experiments.scaling import run  # noqa: E402

OUT = os.path.join(ROOT, "results", "paper", "scaling.json")


def main():
    rows, backend, dataset = run()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump({"backend": backend, "dataset": dataset,
                   "allocator": "run_farsight default (rate rank)",
                   "assertion": "every strategy's answer asserted equal to run_offline "
                                "on a fresh engine (experiments/scaling.py run())",
                   "rows": rows}, f, indent=2)
    for r in rows:
        print(f"sel={r['order_selectivity']:.3f} naive={r['naive']} "
              f"operator={r['operator']} farsight={r['farsight']} "
              f"savings={100 * r['savings_vs_naive']:.1f}%")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
