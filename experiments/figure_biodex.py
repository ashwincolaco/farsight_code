"""fig_exp_biodex.pdf: model calls on LOTUS's BioDEX semantic-join benchmark.

Reads results/biodex_lotus_results.json. Three real points on the same data and
model: the naive nested-loop join (|P|*|L|), LOTUS's optimized search-filter join
(|P|*K, measured), and Farsight's binary-predicate decomposition (|P|, measured).
Log scale, since they span two orders of magnitude.
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(CODE_DIR, "results")
FIG_DIR = os.path.abspath(
    os.path.join(CODE_DIR, "..", "paper", "content", "figures"))
if not os.path.isdir(FIG_DIR):
    FIG_DIR = os.path.join(CODE_DIR, "figures_out")
    os.makedirs(FIG_DIR, exist_ok=True)

NAIVE_C = "#9aa0a6"
LOTUS_C = "#6b8fb5"
FARSIGHT_C = "#1b9e8a"


def main():
    with open(os.path.join(RESULTS, "biodex_lotus_results.json")) as f:
        d = json.load(f)
    labels = ["Naive join\n" + r"$O(|P|\cdot|L|)$, exact",
              "LOTUS (optimized)\n" + r"$O(|P|\cdot K)$, approximate",
              "Farsight (decomposition)\n" + r"$O(|P|)$, exact"]
    calls = [d["naive_calls"], d["lotus_llm_calls"], d["farsight_calls"]]
    colors = [NAIVE_C, LOTUS_C, FARSIGHT_C]

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True,
                         "axes.axisbelow": True, "grid.color": "#e6e6e6"})
    fig, ax = plt.subplots(figsize=(6.4, 3.7))
    x = np.arange(3)
    bars = ax.bar(x, calls, 0.6, color=colors)
    ax.set_yscale("log")
    ax.set_ylim(bottom=80, top=calls[0] * 4)
    for b, c in zip(bars, calls):
        ax.text(b.get_x() + b.get_width() / 2, c * 1.15, f"{c}", ha="center",
                va="bottom", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Model calls  (log scale)")
    ax.set_title(f"BioDEX semantic join: {d['n_papers']} papers, "
                 f"{d['n_labels']} reaction labels, K={d['K']}\n"
                 f"Farsight's decomposition: one extraction per paper, exact join",
                 fontsize=10, pad=10)
    fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, "fig_exp_biodex.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
