"""Merge the two quality_and_tokens parts into results/studies/quality_and_tokens.json.

  part 1: experiments/studies/quality_and_tokens_ml.py   -> _qt_ml.json
  part 2: experiments/studies/quality_and_tokens_cost.py -> _qt_cost.json
"""

from __future__ import annotations

import json
import os

CODE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RDIR = os.path.join(CODE_DIR, "results", "studies")


def main():
    ml = json.load(open(os.path.join(RDIR, "_qt_ml.json")))
    cost = json.load(open(os.path.join(RDIR, "_qt_cost.json")))
    merged = {
        "experiment": "quality_and_tokens",
        "parts": {
            "1_classifier_accuracy": ml,
            "2_ecomm_q13_tokens_and_dollars": cost,
        },
        "wall_seconds": {"part1_ml": ml["wall_seconds"], "part2_cost": cost["wall_seconds"],
                         "total": round(ml["wall_seconds"] + cost["wall_seconds"], 1)},
        "scripts": [
            "experiments/studies/quality_and_tokens_ml.py",
            "experiments/studies/quality_and_tokens_cost.py",
            "experiments/studies/merge_quality_and_tokens.py (merge)",
        ],
    }
    jpath = os.path.join(RDIR, "quality_and_tokens.json")
    with open(jpath, "w") as f:
        json.dump(merged, f, indent=2)
    print("wrote", jpath)


if __name__ == "__main__":
    main()
