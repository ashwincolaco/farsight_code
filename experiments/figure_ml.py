"""Generate fig_exp_ml.pdf: real ML-enrichment results across datasets.

Reads results/ml_results.json (the ML harness) and results/ml_lotus_results.json
(real LOTUS, fair relational pushdown) and produces a matplotlib PDF into
paper/content/figures/:

  Left  : enrichment / model calls per (dataset, query) for Offline, Naive,
          LOTUS (real), and Farsight, on a log scale. One non-LLM ML model per
          attribute (sklearn classifier / regressor); boolean / numeric /
          categorical; three domains. LOTUS gets the fair pandas pushdown, so it
          ties Farsight on the join queries; Farsight wins on deciding-value
          pruning (HAVING over a virtual aggregate, DISTINCT over a virtual
          categorical), where the necessary set is not a relational predicate.
  Right : the Join query with a real DistilBERT-SST2 transformer oracle, cold-cache
          wall-clock Offline vs Farsight: the pruned calls are pruned seconds.

Farsight returns the Offline answer exactly in every group.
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

OFFLINE_C = "#9aa0a6"   # grey
NAIVE_C = "#d98c5f"     # muted orange
LOTUS_C = "#6b8fb5"     # muted blue (real semantic-operator competitor)
FARSIGHT_C = "#1b9e8a"  # teal accent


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


def main():
    # prefer the run under results/paper/, when present
    path = os.path.join(RESULTS, "paper", "ml_results.json")
    if not os.path.exists(path):
        path = os.path.join(RESULTS, "ml_results.json")
    with open(path) as f:
        data = json.load(f)
    lotus_by = {}
    lpath = os.path.join(RESULTS, "ml_lotus_results.json")
    if os.path.exists(lpath):
        with open(lpath) as f:
            for r in json.load(f)["rows"]:
                lotus_by[(r["dataset"], r["query"])] = r["lotus_calls"]

    # plot the core groups for which a real LOTUS number exists (drops the
    # near-duplicate "long docs" variants from the figure; they stay in the JSON)
    groups = [g for g in data["groups"] if (g["dataset"], g["query"]) in lotus_by]
    transformer = data.get("transformer")
    have_t = transformer is not None

    _setup()
    if have_t:
        fig, (ax, axt) = plt.subplots(
            1, 2, figsize=(13.0, 4.6), gridspec_kw={"width_ratios": [3.4, 1.0]})
    else:
        fig, ax = plt.subplots(figsize=(10.5, 4.6))

    x = np.arange(len(groups))
    w = 0.2
    offline = [g["calls"]["Offline"] for g in groups]
    naive = [g["calls"]["Naive"] for g in groups]
    lotus = [lotus_by[(g["dataset"], g["query"])] for g in groups]
    fars = [g["calls"]["Farsight"] for g in groups]

    ax.bar(x - 1.5 * w, offline, w, label="Offline (materialize all)", color=OFFLINE_C)
    ax.bar(x - 0.5 * w, naive, w, label="Naive On-the-Fly", color=NAIVE_C)
    ax.bar(x + 0.5 * w, lotus, w, label="LOTUS (real, fair pushdown)", color=LOTUS_C)
    bf = ax.bar(x + 1.5 * w, fars, w, label="Farsight", color=FARSIGHT_C)
    ax.set_yscale("log")
    ax.bar_label(bf, padding=2, fontsize=8, fmt="%d")

    ax.set_xticks(x)
    ax.set_xticklabels([g["query"] for g in groups], fontsize=8.5)
    ax.set_ylabel("Model (enrichment) calls  (log scale)")
    ax.set_ylim(top=max(offline) * 2.2)

    # dataset bands + attribute/lever sublabels
    bounds, cur = [], None
    for i, g in enumerate(groups):
        if g["dataset"] != cur:
            bounds.append(i)
            cur = g["dataset"]
    bounds.append(len(groups))
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        if b0 != 0:
            ax.axvline(b0 - 0.5, color="#d0d0d0", linewidth=1)
        ax.text((b0 + b1 - 1) / 2, max(offline) * 1.9, groups[b0]["dataset"],
                ha="center", va="top", fontsize=9, fontweight="bold", color="#333")
    for i, g in enumerate(groups):
        ax.text(i, 0.62, f"{g['attr']}\n{g['lever']}", ha="center", va="top",
                fontsize=6.8, color="#555", transform=ax.get_xaxis_transform())

    ax.legend(frameon=False, ncol=4, loc="lower center",
              bbox_to_anchor=(0.5, 1.02), fontsize=8.5, columnspacing=1.2,
              handletextpad=0.5)

    if have_t:
        walls = [transformer["wall_s"]["Offline"], transformer["wall_s"]["Farsight"]]
        calls = [transformer["calls"]["Offline"], transformer["calls"]["Farsight"]]
        bx = np.arange(2)
        axt.bar(bx, walls, 0.6, color=[OFFLINE_C, FARSIGHT_C])
        for i, (wv, cv) in enumerate(zip(walls, calls)):
            axt.text(i, wv, f"{wv:.1f}s\n{cv} calls", ha="center", va="bottom", fontsize=8)
        axt.set_xticks(bx)
        axt.set_xticklabels(["Offline", "Farsight"], fontsize=9)
        axt.set_ylabel("Wall-clock (s), cold cache")
        save = 100 * (1 - walls[1] / walls[0]) if walls[0] else 0
        axt.set_title(f"DistilBERT-SST2 oracle\nJoin query: {save:.0f}% time saved",
                      fontsize=9)
        axt.margins(y=0.22)

    fig.suptitle(
        "Real non-LLM ML enrichment: Farsight returns the Offline answer, "
        "with far fewer model calls\nTies LOTUS where pruning is relational (joins); "
        "wins on deciding-value pruning (HAVING, DISTINCT). Boolean / numeric / categorical, "
        "three domains.",
        fontsize=10, y=1.07)
    fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, "fig_exp_ml.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
