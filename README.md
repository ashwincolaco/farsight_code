# Farsight prototype

The implementation backing the experimental evaluation of the Farsight paper.
Farsight is middleware over an unmodified SQL engine that, for each virtual
attribute a query references, synthesizes a plain-SQL **probe query** returning
exactly the NULL cells whose value can affect the query's result, enriches only
those, and iterates until every probe returns empty (Algorithm 2 in the paper).

Project page and paper: https://ashwincolaco.github.io/farsight/

## What is implemented

- **Probe-query synthesis** (`farsight/sqlsynth.py`): Phase I leaf-local witness
  checks (DISTINCT not-in-witness; MAX>c / MIN<c / SUM>c HAVING witnesses;
  TOP-K domain-bound threshold), filter lifting across equijoins, and the
  Phase II Yannakakis-style join-tree closure (BFS, semi-join chain). Output is
  portable SQL, validated with `sqlglot`.
- **Iterative loop + budget allocation** (`farsight/strategies.py`,
  `farsight/allocate.py`): the probe-and-prune loop. The default allocator is
  rate rank (`RateRankAllocator`): each batch goes to the attribute whose past
  enrichments removed the most cells from the other probes, per cell enriched.
  The proportional split `B_i ∝ |probe_i| / cost(f_{A_i})` of Equation 1
  (`allocate_budget`), a cost-aware rate rank (`RateRankPerCostAllocator`) and a
  cost-blind `allocate_round_robin` are also provided. Values are written back
  with one batched `UPDATE` per batch, keyed by the **primary key**.
- **Declaration, staleness and domains** (`farsight/database.py`,
  `farsight/invalidate.py`): `declare_attribute` adds a virtual attribute to a
  populated database; `invalidate_cells` and `invalidate_attribute` reset cells
  after a base update or a function change; a `version` on an attribute makes
  `run_farsight` reset it when the version changes. A value outside the declared
  domain stops the query, and `run_farsight(audit_k=k)` audits `k` still-missing
  cells against the domain after the loop.
- **Conformance check** (`farsight/conformance.py`): samples pairs and reports
  where a decomposed binary predicate and the per-pair predicate disagree.
- **Binary-predicate decomposition** (`farsight/binary.py`, Section 4): a binary
  virtual predicate (`compatible(c CPU, m Motherboard)`) is decomposed at
  schema-design time into unary virtual attributes plus a conjunction of
  relational conditions (supplied as data). Decomposition runs the
  ordinary unary probe machinery (O(|R|+|S|) calls); evaluating the binary
  predicate directly costs one call per surviving pair (O(|R|*|S|)). Both
  return the identical pair set.
- **Warm-cache regime** (`farsight/database.py::seed_cache`): pre-materialize a
  fraction `p` of virtual cells before a query, so the Phase I witness checks
  have materialized witnesses to prune against.
- **Engine abstraction** (`farsight/engine.py`): DuckDB primary, stdlib
  `sqlite3` fallback. The same probe queries, UPDATEs, and final query run unchanged
  against either.

## Backend / parser

Primary backend is **DuckDB** with **sqlglot** for SQL validation. If DuckDB is
unavailable the engine falls back to Python's stdlib **sqlite3** (DB-API
compatible); if sqlglot is unavailable, synthesis still runs (validation becomes
a no-op) because queries are built from an explicit Python structure
(`farsight/schema.py`) rather than parsed from arbitrary SQL strings.

## Install

Everything (DuckDB, sqlglot, matplotlib, pandas, pytest) installs into a local
venv:

```sh
python3 -m venv .venv
.venv/bin/pip install duckdb sqlglot matplotlib pandas pytest
```

Below, `python` means `.venv/bin/python`.

## Run the tests

```sh
.venv/bin/python -m pytest
```

This asserts, for the canonical Crisis-Triage example **and** every workload
query, on every available backend, that Farsight returns exactly the answer of
enriching every cell up front while enriching at most as many cells. For the
canonical example it pins the counts: 2 of 7 cells enriched, identical answer.

## Reproduce the workload numbers and figures

```sh
# 1. per-query workload comparison -> results/results.{csv,json}
.venv/bin/python experiments/run.py --n-orders 2000

# 2. the other experiments -> results/*.json
.venv/bin/python experiments/warmcache.py       # warm-cache sweep over p
.venv/bin/python experiments/scaling.py         # join-selectivity scaling (TPC-H)
.venv/bin/python experiments/binary_exp.py      # Section 4 decomposition sweep
.venv/bin/python experiments/allocation.py      # proportional vs round-robin
.venv/bin/python experiments/static_dynamic.py  # static vs dynamic probing
.venv/bin/python experiments/multiquery_reuse.py  # cross-query reuse
.venv/bin/python experiments/distinct_variance.py # DISTINCT seeds and skew
.venv/bin/python experiments/win_boundary.py    # loss-boundary sweeps

# 3. render the figures from results/*.json
.venv/bin/python experiments/figures.py
.venv/bin/python experiments/reuse_figure.py
```

Figures are written to `figures_out/`.

## Real-data evaluation with a served LLM

The experiments above run against a deterministic oracle. The real-data
evaluation serves an LLM over a public dataset and runs a head-to-head against
LOTUS on the same model.

- **Model**: `Qwen/Qwen2.5-3B-Instruct` served locally by vLLM with an
  OpenAI-compatible endpoint at `http://localhost:8000/v1`, at temperature 0.
  Both Farsight's enrichment and LOTUS point at this same endpoint.
- **Dataset**: `McAuley-Lab/Amazon-Reviews-2023`, category `Magazine_Subscriptions`,
  built into two related relations
  `REVIEWS(review_id, product_id, rating_real, body_text, is_complaint*)` and
  `PRODUCTS(product_id, category_real, avg_rating_real, num_ratings_real)` joined
  on `product_id`. `is_complaint` is the virtual attribute the model computes from
  `body_text` (a yes/no "does this review describe a defect/failure/complaint?").
- **Backend** (`farsight/llm_enrichment.py`): `LLMEnrichment` prompts the served
  model, parses yes/no to 0.0/1.0, and caches by `(attr, review_id)` so a cell is
  computed at most once; one distinct model call is the cost unit.

```sh
# 0. serve the model (separate terminal; CUDA-12 torch, see the install note below)
CUDA_VISIBLE_DEVICES=0 .venv/bin/vllm serve Qwen/Qwen2.5-3B-Instruct \
    --port 8000 --max-model-len 4096 --gpu-memory-utilization 0.85

# 1. Farsight on the Amazon reviews; asserts the answer matches full enrichment
.venv/bin/python experiments/real_data.py --n-reviews 1500   # -> results/real_results.json

# 2. LOTUS head-to-head on the same data and model
.venv/bin/python experiments/lotus_baseline.py --n-reviews 1500  # -> results/lotus_results.json

# 3. the real-data figure
.venv/bin/python experiments/figure_real.py
```

`real_data.py` asserts Farsight's answer equals the enrich-everything
answer per query at temperature 0, and reports per-query model-call counts and
the measured per-call latency / wall-clock. `lotus_baseline.py` expresses the
selection and join queries as LOTUS `sem_filter` over the same data and counts
the prompts LOTUS sends, instrumented at its model client.

Install note: vLLM must be paired with a torch built for the host CUDA driver.
On a CUDA-12.6 driver, `pip install vllm==0.8.5` (torch 2.6.0+cu124) works; the
newest vLLM ships a cu13 torch that needs a newer driver. `lotus-ai`, `datasets`,
and `openai` install alongside. These are only needed for the real-data and
baseline runs; the tests and figures do not depend on them.

## SemBench scenarios and system baselines

The SemBench harnesses (`experiments/sembench_*.py`) expect the SemBench
repository cloned as a **sibling** of this repo:

```sh
git clone https://github.com/SemBench/SemBench ../sembench
```

Each harness reads a scenario's data and gold labels from
`../sembench/files/<scenario>/` and writes `results/sembench_*_results.json`.
The system baselines run the LOTUS (`lotus-ai`) and Palimpzest runtimes against
an embedded OpenAI-compatible server that answers from the scenario's gold
labels and counts requests; install each baseline into its own venv, as their
dependency pins conflict:

```sh
python3 -m venv .venv-lotus && .venv-lotus/bin/pip install lotus-ai
python3 -m venv .venv-pz    && .venv-pz/bin/pip install palimpzest
```

- `experiments/sembench_medical.py`, `sembench_ecomm.py`, `sembench_movie.py`,
  `sembench_animals.py`, `sembench_medical_full.py`, `sembench_ecomm_binary.py`:
  per-scenario query counts, answers asserted against the gold SQL.
- `experiments/sembench_lotus.py`: LOTUS runs per scenario (`--scenario`).
- `experiments/palimpzest_baseline.py`, `sembench_pz_extra.py`: Palimpzest runs
  against the same oracle server.
- `experiments/sembench_compare_figure.py`: the per-scenario, per-system
  comparison figure (reads the results JSONs the above write).

The iPDB comparison (`experiments/ipdb_semanticmovies.py`, `ipdb_measure.py`,
`ipdb_stub_server.py`) runs iPDB's own SemanticMovies benchmark. Build iPDB from
https://github.com/purduedb/iPDB and set `IPDB_BIN` / `IPDB_DB` (defaults expect
the build at `../ipdb_build/`); the benchmark CSVs are fetched by
`ipdb_semanticmovies.py`.

## Where each result in the paper comes from

Run everything from the repository root. Results are written under `results/`,
which is not tracked. Pass `--out-dir results/paper` where it is shown, because
the figure scripts look there first.

| Paper | Script (under `experiments/`) |
| --- | --- |
| Table 3, cells; Table 4, Farsight's own cost | `studies/overhead.py --part <part> --out-dir results/paper` (parts: `workload`, `medical`, `animals`, `movie`, `ecomm`, `abcd`, `air`, `ipdb`, `ipdb_fv1`) |
| Table 3, remaining rows | `paper/table3_extra.py --part ml\|movie\|fallback`, `biodex_exp.py`, `real_data.py` |
| Table 3, certificate column | `studies/clairvoyant_*.py` (run `clairvoyant_synth.py` before `clairvoyant_synth_extra.py`) |
| Figure 4 | `sembench_compare_figure.py` |
| Table 5, mixed modalities | `studies/costweights_imglat.py`, `studies/costweights.py`, then `paper/costweights.py` |
| Tables 6 and 10, allocation | `paper/allocation.py --group <group>`, `studies/allocators.py`, `studies/adaptive_alloc.py`, `studies/alloc_extra.py`, `studies/alloc_followup.py` |
| Section 7.2 and Appendix A.6, Palimpzest with sentinel sampling | `studies/pz_sentinel.py` (in the Palimpzest venv) |
| Section 7.3 and Table 7, requests, tokens and time | `studies/servedcost_vllm.py`; request-level Q13: `studies/quality_and_tokens_cost.py` |
| Table 8, conformance and BioDEX quality | `studies/conformance.py`, then `studies/lotus_biodex_quality.py` |
| Section 7.2 and Appendix B.3, reuse across queries | `studies/reuse.py --part sembench\|workload\|ipdb --out-dir results/paper` |
| Table 12, data size | `paper/tpch.py --config <n>` |
| Section 7.5 and Table 13, declaration and staleness | `studies/declare.py`, `studies/invalidation.py`, `paper/version_tag.py` |
| Table 14, domains | `studies/domain.py` |
| Section 7.5, model quality | `studies/quality_and_tokens_ml.py` |
| Appendix A.9, answer checks; storage | `studies/inventory.py` |
| Appendix B.6, join selectivity | `paper/scaling.py` |

Some studies read the merged output of others. Run the matching
`studies/merge_*.py` after `allocators.py`, `adaptive_alloc.py`, `overhead.py`
and the two `quality_and_tokens_*.py` parts, and before `alloc_extra.py`,
`alloc_followup.py` and `paper/costweights.py`. Scripts that call a served model
take `--base-url`.

## Datasets

| Dataset | Source | Used by |
| --- | --- | --- |
| SemBench scenarios | https://github.com/SemBench/SemBench (clone to `../sembench`) | `experiments/sembench_*.py` |
| AirDialogue | https://storage.googleapis.com/airdialogue/airdialogue_data.tar.gz (unpack under `data/`) | `experiments/uqe_labelhiding.py` |
| ABCD v1.1 | https://github.com/asappresearch/abcd (`abcd_v1.1.json.gz` under `data/`) | `experiments/uqe_labelhiding.py` |
| BioDEX | HuggingFace `BioDEX/BioDEX-Reactions` (auto-fetched) | `experiments/biodex_exp.py` |
| Amazon Reviews 2023 | HuggingFace `McAuley-Lab/Amazon-Reviews-2023` (auto-fetched) | `experiments/real_data.py` |
| AG News | HuggingFace `ag_news` (auto-fetched) | `experiments/ml_enrichment_exp.py` |
| 20 Newsgroups | scikit-learn `fetch_20newsgroups` (auto-fetched) | `experiments/ml_enrichment_exp.py` |
| iPDB SemanticMovies | https://github.com/purduedb/iPDB (auto-fetched CSVs) | `experiments/ipdb_semanticmovies.py` |
| TPC-H | DuckDB `tpch` extension (`INSTALL tpch`) | `experiments/scaling.py`, `experiments/paper/tpch.py` |
| ScienceQA (images for a latency measurement) | HuggingFace `derek-thomas/ScienceQA` (auto-fetched) | `experiments/studies/costweights_imglat.py` |

## Layout

```
farsight/        core package (schema, synthesis, loop, allocation, baselines)
  schema.py        explicit query/relation/virtual-attribute + binary-predicate
  sqlsynth.py      probe-query synthesis (Phase I, lifting, Phase II closure)
  allocate.py      rate rank (default), proportional (Eq. 1), round-robin
  strategies.py    the probe-and-prune execution loop and reference baselines
  binary.py        Section 4: binary-predicate decomposition + baselines
  engine.py        DuckDB | sqlite3 wrapper
  database.py      create / load / declare / fetch / UPDATE write-back / seed_cache
  invalidate.py    reset cells or attributes, version tags
  conformance.py   agreement check for a decomposed binary predicate
  enrichment.py    deterministic oracle with call counting
  llm_enrichment.py  served-LLM enrichment backend (OpenAI-compatible endpoint)
  canonical.py     the Crisis-Triage example
experiments/     dataset gen, run harnesses, baselines, figure gen
  studies/         harnesses for cost, allocation, certificates, reuse, domains
  paper/           drivers that rerun a study in the configuration the paper reports
tests/           pytest suite
data/            datasets download here (see the table above)
results/         generated CSV/JSON
figures_out/     generated figures
```

## Citation

```bibtex
@article{colaco2027farsight,
  author    = {Colaco, Ashwin Gerard and Pandey, Sarvesh and
               Chakraborty, Vishal and Mehrotra, Sharad},
  title     = {Farsight: A Database-Native Framework for
               {LLM}-Backed Query Processing},
  journal   = {Proceedings of the ACM on Management of Data},
  volume    = {5},
  number    = {1},
  articleno = {24},
  year      = {2027},
  month     = feb,
  doi       = {10.1145/3875376}
}
```

## License

MIT. See [LICENSE](LICENSE). The datasets and the systems compared against keep
their own licenses.
