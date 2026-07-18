"""Cross-query materialization-reuse figure (fig_exp_reuse.pdf).

Reads results/multiquery_reuse.json and renders the two-panel bar chart in
the same style as fig_exp_static_dynamic: each panel is one query, cold vs
run-after-the-other-query, scaled to its own cold run.
"""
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

COLD_C = "#8a93a0"      # slate grey, matches STATIC_C
WARM_C = "#FF4D2E"      # vermilion, matches DYNAMIC_C


def _setup():
    plt.rcParams.update({
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.8,
    })


def fig_reuse():
    with open(os.path.join(RESULTS, "multiquery_reuse.json")) as f:
        data = json.load(f)

    legs = {leg["order"]: leg for leg in data["legs"]}
    panels = [
        ("HAVING query", ["cold", "after join"],
         [legs["Q1_then_Q2"]["second_cold_farsight"]["calls"],
          legs["Q1_then_Q2"]["second_warm"]["calls"]]),
        ("Join query", ["cold", "after HAVING"],
         [legs["Q2_then_Q1"]["second_cold_farsight"]["calls"],
          legs["Q2_then_Q1"]["second_warm"]["calls"]]),
    ]

    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.3))
    for ax, (name, labels, values) in zip(axs, panels):
        x = np.arange(2)
        bars = ax.bar(x, values, 0.55, color=[COLD_C, WARM_C])
        ax.bar_label(bars, labels=[f"{v:,}" for v in values],
                     padding=2, fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_xlabel(name, fontsize=9)
        ax.margins(y=0.18)
    axs[0].set_ylabel("Enrichment calls")

    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig_exp_reuse.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


if __name__ == "__main__":
    _setup()
    print(fig_reuse())
