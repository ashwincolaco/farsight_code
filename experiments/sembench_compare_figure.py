"""Per-dataset, per-system comparison on SemBench (fig_exp_sembench.pdf).

One group per SemBench scenario, one bar per system, x = cells enriched
(log scale). Reads the results JSONs under results/; every bar is a measured
run, and a system appears only where its head-to-head query was run.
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

NAIVE_C = "#c2c7cf"
LOTUS_C = "#8a93a0"
PZ_C = "#6b8fb5"
FS_C = "#FF4D2E"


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


def _farsight_cells(part, key, fallback):
    """Farsight's cells on a head-to-head query as the paper reports them
    (results/paper/overhead_<part>.json, written by
    experiments/studies/overhead.py --out-dir results/paper); the
    base harness's value when that file is absent."""
    path = os.path.join(RESULTS, "paper", f"overhead_{part}.json")
    if not os.path.exists(path):
        return fallback
    with open(path) as f:
        return next(q["cells"] for q in json.load(f)["queries"] if q["key"] == key)


def _t(cells):
    """Sequential time at the measured 43.9 ms mean per call."""
    sec = cells * 0.0439
    if sec < 60:
        return f"{sec:.0f} s"
    if sec < 600:
        return f"{sec/60:.1f} min"
    return f"{sec/60:.0f} min"


def fig_sembench():
    med = _load("sembench_medical_results.json")
    ec = _load("sembench_ecomm_results.json")
    an = _load("sembench_animals_results.json")
    q13 = next(q for q in ec["queries"] if q.get("qid") == "Q13")
    hq = an["queries"]["Q7"]
    pzx = _load("sembench_pz_extra.json")["queries"]
    mov = _load("sembench_movie_results.json")
    lot = {q["scenario"]: q for q in _load("sembench_lotus_results.json")["queries"]
           if q.get("type") == "measured"}
    # Head-to-head query per scenario; every bar a measured run.
    datasets = [
        ("movie", {"Naive": mov["queries"]["Q6"]["calls"]["pipeline_semjoin_pairs"],
                   "LOTUS": lot["movie"]["lotus_calls"],
                   "Palimpzest": pzx["movie_semjoin"]["measured"]["stub_requests"],
                   "Farsight": _farsight_cells("movie", "Q6", 256)}),
        ("wildlife", {"Naive": hq["calls"]["naive"],
                      "LOTUS": lot["animals"]["lotus_calls"],
                      "Palimpzest": pzx["animals_q7"]["measured_calls_total"],
                      "Farsight": _farsight_cells("animals", "Q7", hq["calls"]["farsight"])}),
        ("e-commerce", {"Naive": q13["calls"]["naive"],
                        # fused dialect: one request per product carries all 8
                        # conjuncts, so cells = 8 per request
                        "LOTUS": 8 * lot["ecomm"]["lotus_calls"],
                        "Palimpzest": 6509,
                        "Farsight": _farsight_cells("ecomm", "Q13", q13["calls"]["farsight"])}),
        ("medical", {"Naive": med["naive"],
                     "Palimpzest": med["allocation_followup"]["palimpzest_measured"],
                     "Farsight": _farsight_cells("medical", "medical_Q5", med["farsight"])}),
    ]

    order = ["Naive", "LOTUS", "Palimpzest", "Farsight"]
    colors = {"Naive": NAIVE_C, "LOTUS": LOTUS_C,
              "Palimpzest": PZ_C, "Farsight": FS_C}

    fig, ax = plt.subplots(figsize=(3.5, 4.6))
    group_h = 0.8
    yticks, ylabels = [], []
    seen_labels = set()
    ypos = 0
    for gi, (name, bars) in enumerate(datasets):
        present = [t for t in order if t in bars]
        h = group_h / len(present)
        centre = ypos
        for si, t in enumerate(reversed(present)):
            y = centre + (si - (len(present) - 1) / 2) * h
            lbl = t if t not in seen_labels else None
            seen_labels.add(t)
            b = ax.barh(y, bars[t], h * 0.9, color=colors[t], label=lbl)
            ax.bar_label(b, labels=[f"{bars[t]:,}, {_t(bars[t])}"], padding=2, fontsize=6.5)
        yticks.append(centre)
        ylabels.append(name)
        ypos += 1
    handles, labels = ax.get_legend_handles_labels()
    hl = dict(zip(labels, handles))
    ax.legend([hl[t] for t in order if t in hl], [t for t in order if t in hl],
              frameon=False, fontsize=7.5, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, 1.10))
    ax.set_xscale("log")
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=9, rotation=90, va="center")
    ax.invert_yaxis()
    ax.set_xlabel("Cells enriched")
    ax.margins(x=0.42)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig_exp_sembench.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


if __name__ == "__main__":
    _setup()
    print(fig_sembench())
