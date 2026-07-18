"""Generate fig_exp_real.pdf: enrichment / LM calls per query on the REAL dataset.

Reads results/real_results.json (Offline / Naive / Farsight, real LLM enrichment)
and, if present, results/lotus_results.json (real LOTUS LM calls). Produces a
clean grouped-bar matplotlib PDF directly into paper/content/figures/, teal accent
for Farsight, matching the style of the synthetic figures.

Only the queries that LOTUS expresses (selection, join) get a LOTUS bar; the
GROUP-BY/HAVING query is Offline/Naive/Farsight only (LOTUS has no native HAVING
operator over a virtual aggregate), which the legend/footnote makes explicit.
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
LOTUS_C = "#6b8fb5"     # muted blue
FARSIGHT_C = "#1b9e8a"  # teal accent

QUERY_LABELS = {
    "selection_low_rated_complaints": "Selection\n(low-rated)",
    "join_complaints_on_popular": "Join\n(popular products)",
    "having_products_2plus_complaints": "Group-By/Having\n(≥2 complaints)",
}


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
    with open(os.path.join(RESULTS, "real_results.json")) as f:
        real = json.load(f)
    lotus = None
    lpath = os.path.join(RESULTS, "lotus_results.json")
    if os.path.exists(lpath):
        with open(lpath) as f:
            lotus = json.load(f)

    by = {(r["strategy"], r["query"]): r["enrich_calls"] for r in real["rows"]}
    queries = []
    for r in real["rows"]:
        if r["query"] not in queries:
            queries.append(r["query"])

    lotus_calls = {}
    if lotus:
        for q, d in lotus["results"].items():
            lotus_calls[q] = d["lm_calls"]

    labels = [QUERY_LABELS.get(q, q) for q in queries]
    x = np.arange(len(queries))
    have_lotus = bool(lotus_calls)
    n_bars = 4 if have_lotus else 3
    w = 0.8 / n_bars

    offline = [by[("Offline", q)] for q in queries]
    naive = [by[("Naive", q)] for q in queries]
    fars = [by[("Farsight", q)] for q in queries]

    _setup()
    fig, ax = plt.subplots(figsize=(7.4, 3.9))

    if have_lotus:
        lot = [lotus_calls.get(q, np.nan) for q in queries]
        positions = [x - 1.5 * w, x - 0.5 * w, x + 0.5 * w, x + 1.5 * w]
        ax.bar(positions[0], offline, w, label="Offline", color=OFFLINE_C)
        ax.bar(positions[1], naive, w, label="Naive On-the-Fly", color=NAIVE_C)
        # LOTUS: only bars where it ran (NaN heights simply do not draw)
        ax.bar(positions[2], lot, w, label="LOTUS (real)", color=LOTUS_C)
        bf = ax.bar(positions[3], fars, w, label="Farsight", color=FARSIGHT_C)
    else:
        positions = [x - w, x, x + w]
        ax.bar(positions[0], offline, w, label="Offline", color=OFFLINE_C)
        ax.bar(positions[1], naive, w, label="Naive On-the-Fly", color=NAIVE_C)
        bf = ax.bar(positions[2], fars, w, label="Farsight", color=FARSIGHT_C)

    ax.bar_label(bf, padding=2, fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Model (enrichment) calls")
    title = (f"Real model calls per query  ({real['dataset']}, "
             f"n={real['n_reviews']} reviews)\n"
             f"model: {real['model']} @ temp 0  —  Farsight answer = Offline "
             f"answer (exact)")
    ax.set_title(title, fontsize=9.5, pad=46)
    ax.legend(frameon=False, ncol=n_bars, loc="lower center",
              bbox_to_anchor=(0.5, 1.005), fontsize=9, columnspacing=1.3,
              handletextpad=0.5)
    ax.margins(y=0.18)
    fig.tight_layout()

    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, "fig_exp_real.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
