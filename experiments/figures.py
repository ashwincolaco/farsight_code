"""Generate the synthetic-workload result figures.

Reads the JSON written by the experiment runners under results/ and produces
clean, legible matplotlib PDFs (teal accent for Farsight):

  fig_exp_enrichment.pdf : enrichment calls per query, grouped bars
                           (Offline / Naive / OperatorPipeline / Farsight).
  fig_exp_warmcache.pdf  : Farsight enrichment savings vs Naive as a function of
                           the pre-materialized fraction p, one line per query.
  fig_exp_scaling.pdf    : Farsight savings vs Naive as a function of join real-
                           predicate selectivity.
  fig_exp_binary.pdf     : Section 4 decomposed (unary) vs direct-binary (cross-
                           product) model calls as table size grows.
  fig_exp_allocation.pdf : anytime answer recovery, greedy vs round-robin.

The standalone runtime figure is dropped: with the mock enrichment, runtime is
just a linear function of call count, so it adds no information beyond the
enrichment figure.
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
OPERATOR_C = "#6b8fb5"  # muted blue (semantic-operator model)
FARSIGHT_C = "#1b9e8a"  # teal accent
DIRECT_C = "#c0504d"    # muted red (cross-product baseline)
STATIC_C = "#8a93a0"    # slate grey (one-shot probe ablation)
DYNAMIC_C = "#FF4D2E"   # vermilion accent (the iterative loop / Farsight)

QUERY_LABELS = {
    "selection_on_virtual": "Selection",
    "defect_complaint_join": "Join\n(Defect+Complaint)",
    "having_on_virtual": "Group-By\nHaving",
    "topk_on_virtual": "Top-K",
    "distinct_on_virtual": "Distinct",
}

# distinct line colors for the per-query-class line figures
CLASS_COLORS = {
    "Selection": "#1b9e8a",
    "Group-By/Having": "#d98c5f",
    "Top-K": "#6b8fb5",
    "Distinct": "#7b5ea7",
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


def _load(name):
    with open(os.path.join(RESULTS, name)) as f:
        return json.load(f)


def _save(fig, name):
    out = os.path.join(FIG_DIR, name)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
# Per-query enrichment (now including the OperatorPipeline baseline)
# --------------------------------------------------------------------------- #

def fig_enrichment():
    # prefer the run under results/paper/, when present
    rev = os.path.join("paper", "results.json")
    data = _load(rev if os.path.exists(os.path.join(RESULTS, rev)) else "results.json")
    backend = data["backend"]
    rows = data["rows"]
    queries = []
    for r in rows:
        if r["query"] not in queries:
            queries.append(r["query"])
    by = {(r["query"], r["strategy"]): r for r in rows}

    labels = [QUERY_LABELS.get(q, q) for q in queries]
    x = np.arange(len(queries))
    w = 0.2
    offline = [by[(q, "Offline")]["enrich_calls"] for q in queries]
    naive = [by[(q, "Naive")]["enrich_calls"] for q in queries]
    oper = [by[(q, "OperatorPipeline")]["enrich_calls"] for q in queries]
    fars = [by[(q, "Farsight")]["enrich_calls"] for q in queries]

    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    ax.bar(x - 1.5 * w, offline, w, label="Offline", color=OFFLINE_C)
    ax.bar(x - 0.5 * w, naive, w, label="Naive On-the-Fly", color=NAIVE_C)
    ax.bar(x + 0.5 * w, oper, w, label="OperatorPipeline (model)",
           color=OPERATOR_C)
    bars_f = ax.bar(x + 1.5 * w, fars, w, label="Farsight", color=FARSIGHT_C)
    ax.bar_label(bars_f, padding=2, fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Cells enriched")
    ax.set_title(f"Cells enriched per query  (backend: {backend})",
                 fontsize=11, pad=52)
    ax.legend(frameon=False, ncol=2, loc="lower center",
              bbox_to_anchor=(0.5, 1.005), fontsize=9, columnspacing=1.5,
              handletextpad=0.5)
    ax.margins(y=0.18)
    fig.tight_layout()
    return _save(fig, "fig_exp_enrichment.pdf")


# --------------------------------------------------------------------------- #
# Warm-cache: Farsight savings vs Naive as a function of p
# --------------------------------------------------------------------------- #

def fig_warmcache():
    data = _load("warmcache.json")
    backend = data["backend"]
    ps = data["p_values"]
    rows = data["rows"]
    queries = []
    for r in rows:
        if r["query"] not in queries:
            queries.append(r["query"])

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for q in queries:
        series = [r for r in rows if r["query"] == q]
        series.sort(key=lambda r: r["p"])
        ys = [100 * r["savings_vs_naive"] for r in series]
        ax.plot([r["p"] for r in series], ys, marker="o",
                color=CLASS_COLORS.get(q, "#444"), label=q, linewidth=2)

    ax.set_xlabel("Pre-materialized fraction  p")
    ax.set_ylabel("Farsight savings vs Naive (%)")
    ax.set_ylim(-5, 105)
    ax.set_title(f"Warm-cache: savings grow with pre-materialized cells\n"
                 f"(backend: {backend})", fontsize=10.5, pad=10)
    ax.legend(frameon=False, fontsize=9, loc="center left")
    fig.tight_layout()
    return _save(fig, "fig_exp_warmcache.pdf")


# --------------------------------------------------------------------------- #
# Join-selectivity scaling
# --------------------------------------------------------------------------- #

def fig_scaling():
    # prefer the run under results/paper/, when present
    rev = os.path.join("paper", "scaling.json")
    data = _load(rev if os.path.exists(os.path.join(RESULTS, rev)) else "scaling.json")
    backend, dataset = data["backend"], data["dataset"]
    rows = sorted(data["rows"], key=lambda r: r["order_selectivity"])
    sel = [r["order_selectivity"] for r in rows]

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(sel, [r["naive"] for r in rows], marker="s", color=NAIVE_C,
            label="Naive", linewidth=2)
    ax.plot(sel, [r["operator"] for r in rows], marker="^", color=OPERATOR_C,
            label="OperatorPipeline (model)", linewidth=2)
    ax.plot(sel, [r["farsight"] for r in rows], marker="o", color=FARSIGHT_C,
            label="Farsight", linewidth=2)

    ax.set_xlabel("Join real-predicate selectivity  (fraction of products kept)")
    ax.set_ylabel("Cells enriched")
    ax.set_title(f"Join-selectivity scaling  (dataset: {dataset}, "
                 f"backend: {backend})", fontsize=10.5, pad=10)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.margins(y=0.1)
    fig.tight_layout()
    return _save(fig, "fig_exp_scaling.pdf")


# --------------------------------------------------------------------------- #
# Section 4: binary decomposition (decomposed vs direct-binary)
# --------------------------------------------------------------------------- #

def fig_binary():
    data = _load("binary.json")
    backend = data["backend"]
    rows = sorted(data["rows"], key=lambda r: r["n"])
    ns = [r["n"] for r in rows]

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(ns, [r["direct_binary_calls"] for r in rows], marker="s",
            color=DIRECT_C, label="Direct-binary  (cross-product, $O(|R|\\,|S|)$)",
            linewidth=2)
    ax.plot(ns, [r["decomposed_calls"] for r in rows], marker="o",
            color=FARSIGHT_C, label="Decomposed  (unary, $O(|R|+|S|)$)",
            linewidth=2)

    ax.set_xlabel("Table size  |CPU| = |Motherboard|")
    ax.set_ylabel("Model calls")
    ax.set_title(f"Binary-predicate decomposition (Section 4)\n"
                 f"identical pair set, far fewer calls  (backend: {backend})",
                 fontsize=10.5, pad=10)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.margins(y=0.1)
    fig.tight_layout()
    return _save(fig, "fig_exp_binary.pdf")


# --------------------------------------------------------------------------- #
# Static vs Dynamic probing (the iterative loop's one-shot ablation)
# --------------------------------------------------------------------------- #

def fig_static_dynamic():
    data = _load("static_dynamic.json")
    backend = data["backend"]
    # one bar group per instance, in run order; designed instance last
    rows = list(data["rows"]) + [data["designed"]]
    labels = [_sd_label(r) for r in rows]
    static = [r["static"] for r in rows]
    dynamic = [r["dynamic"] for r in rows]

    x = np.arange(len(rows))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7.2, 2.3))
    bs = ax.bar(x - w / 2, static, w, label="Static (one-shot probe)",
                color=STATIC_C)
    bd = ax.bar(x + w / 2, dynamic, w, label="Dynamic (iterative, Farsight)",
                color=DYNAMIC_C)
    ax.bar_label(bs, padding=2, fontsize=8)
    ax.bar_label(bd, padding=2, fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Cells enriched")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.margins(y=0.16)
    fig.tight_layout()
    return _save(fig, "fig_exp_static_dynamic.pdf")


def _sd_label(r):
    base = {"HAVING": "Group-By/Having", "Top-K": "Top-K",
            "Designed HAVING": "Designed\nHaving"}.get(r["label"], r["label"])
    if r["label"] == "Designed HAVING":
        return base
    tag = "cold" if r["p"] == 0.0 else f"p={r['p']:g}"
    return f"{base}\n({tag})"


# --------------------------------------------------------------------------- #
# Budget allocation: anytime answer recovery (greedy vs round-robin)
# --------------------------------------------------------------------------- #

def fig_allocation():
    data = _load("allocation.json")
    anytime = data["anytime"]

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    styles = {"greedy": (FARSIGHT_C, "o", "Proportional (Eq. 1: |nf|/cost)"),
              "round_robin": (NAIVE_C, "s", "Round-robin (cost-blind)")}
    for label in ("greedy", "round_robin"):
        trace = anytime[label]
        color, marker, leg = styles[label]
        ax.plot([t["cost"] for t in trace], [t["answer_rows"] for t in trace],
                marker=marker, color=color, label=leg, linewidth=2)

    ax.set_xlabel("Cost spent  (sum of calls $\\times$ cost)")
    ax.set_ylabel("Answer rows recovered")
    ax.set_title("Budget allocation, anytime view (two-sided join):\n"
                 "the curves cross; both reach the same answer, at different totals",
                 fontsize=10.5, pad=10)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    return _save(fig, "fig_exp_allocation.pdf")


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    _setup()
    outs = []
    outs.append(fig_enrichment())
    for fn, name in [(fig_warmcache, "warmcache.json"),
                     (fig_scaling, "scaling.json"),
                     (fig_binary, "binary.json"),
                     (fig_static_dynamic, "static_dynamic.json"),
                     (fig_allocation, "allocation.json")]:
        if os.path.exists(os.path.join(RESULTS, name)):
            outs.append(fn())
    for o in outs:
        print("wrote", o)


if __name__ == "__main__":
    main()
