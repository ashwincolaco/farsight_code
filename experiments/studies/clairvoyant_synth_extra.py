"""Addendum: the synthetic HAVING certificate recomputed under the bound the
probe actually uses (the declared domain_max = 1.0) instead of the workload's
per-row bound NEGATIVITY <= LENGTH/50, to separate bound sharpness from loop
overshoot. Writes into results/studies/clairvoyant_synth.json."""
from __future__ import annotations
import os
import json, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from farsight import Engine, EnrichmentCounter, run_offline
from farsight.database import create_schema, load_rows
from experiments.workload import generate_data, having_query, make_schema
from experiments.studies.clairvoyant_lib import scalar

OUT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "results", "studies", "clairvoyant_synth.json")
c = 0.95
counter = EnrichmentCounter()
schema = make_schema(counter)
products, reviews = generate_data(n_products=2000, seed=7)
e = Engine("duckdb")
create_schema(e, schema, text_virtual={("PRODUCTS", "DEFECT_LEVEL")})
load_rows(e, schema.relation("PRODUCTS"), products)
load_rows(e, schema.relation("REVIEWS"), reviews)
run_offline(e, having_query(), schema, counter)

passing = scalar(e, f"SELECT COUNT(*) FROM (SELECT PID FROM REVIEWS GROUP BY PID "
                    f"HAVING MAX(NEGATIVITY) > {c})")
fail_cells = scalar(e, f"""SELECT COUNT(*) FROM REVIEWS r WHERE r.PID IN
    (SELECT PID FROM REVIEWS GROUP BY PID HAVING MAX(NEGATIVITY) <= {c})""")
d = json.load(open(OUT))
d["queries"]["having_on_virtual"]["certificate_under_declared_domain_bound"] = {
    "formula": (f"same HAVING MAX > {c} formula, but a failing group's cells are "
                f"counted whenever the DECLARED domain_max (1.0) exceeds {c}, which "
                f"is the bound sqlsynth._having_witness_clause actually uses; this "
                f"isolates how much of the gap is bound sharpness rather than loop "
                f"overshoot"),
    "parts": {"passing_groups": passing, "failing_group_cells": fail_cells},
    "total": passing + fail_cells}
f = d["queries"]["having_on_virtual"]
f["gap_cells_under_declared_domain_bound"] = f["farsight_cells"] - (passing + fail_cells)
json.dump(d, open(OUT, "w"), indent=1)
print("passing", passing, "fail_cells", fail_cells, "cert", passing + fail_cells,
      "farsight", f["farsight_cells"], "gap", f["gap_cells_under_declared_domain_bound"])
