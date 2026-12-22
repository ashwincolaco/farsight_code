"""Merge the per-case adaptive_alloc JSON files into results/studies/adaptive_alloc.json.

adaptive_alloc.py writes one file per process, so concurrent cases never
read-modify-write a shared file.

Run: .venv/bin/python experiments/studies/merge_adaptive_alloc.py
"""

from __future__ import annotations

import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RDIR = os.path.join(ROOT, "results", "studies")
MAIN = os.path.join(RDIR, "adaptive_alloc.json")


def merge():
    doc = {"rows": {}}
    if os.path.exists(MAIN):
        with open(MAIN) as f:
            doc = json.load(f)
    for path in sorted(glob.glob(os.path.join(RDIR, "adaptive_alloc_*.json"))):
        with open(path) as f:
            part = json.load(f)
        for k, v in part.get("rows", {}).items():
            cur = doc.setdefault("rows", {}).get(k)
            if cur is None:
                doc["rows"][k] = v
                continue
            # merge: a process may have measured only some allocators for this row
            runs = dict(cur.get("runs", {}))
            runs.update(v.get("runs", {}))
            merged = dict(cur)
            merged.update({kk: vv for kk, vv in v.items() if kk != "runs"})
            merged["runs"] = runs
            doc["rows"][k] = merged
    with open(MAIN, "w") as f:
        json.dump(doc, f, indent=1)
    return doc


if __name__ == "__main__":
    merge()
    print("wrote", MAIN)
