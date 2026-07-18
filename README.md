# Farsight prototype

The implementation backing the experimental evaluation of the Farsight paper.
Farsight is middleware over an unmodified SQL engine that, for each virtual
attribute a query references, synthesizes a plain-SQL **probe query** returning
exactly the NULL cells whose value can affect the query's result, enriches only
those, and iterates until every probe returns empty (Algorithm 1).

## What is implemented

- **Probe-query synthesis** (`farsight/sqlsynth.py`): Phase I leaf-local witness
  checks (DISTINCT not-in-witness; MAX>c / MIN<c / SUM>c HAVING witnesses;
  TOP-K domain-bound threshold), filter lifting across equijoins, and the
  Phase II Yannakakis-style join-tree closure (BFS, semi-join chain). Output is
  portable SQL, validated with `sqlglot`.
- **Iterative loop + greedy budget allocation** (`farsight/strategies.py`,
  `farsight/allocate.py`): the probe-and-prune loop, with per-iteration budget
  split `B_i ∝ |probe_i| / cost(f_{A_i})` and largest-remainder rounding
  (Equation 2). A cost-blind `allocate_round_robin` is provided for comparison.
  Values are written back via `UPDATE` keyed by the **primary key**.
- **Four strategies**: Offline imputation, Naive On-the-Fly, OperatorPipeline,
  and Farsight. `OperatorPipeline` is an in-harness MODEL of a LOTUS-style
  semantic-operator execution (per-row `sem_filter` model calls, no structural
  pruning across joins); it is NOT the real LOTUS runtime, but reuses the same
  mock enrichment so call counts are directly comparable. The real LOTUS and
  Palimpzest systems are run separately (see the baselines section).
- **Binary-predicate decomposition** (`farsight/binary.py`, Section 4): a binary
  virtual predicate (`compatible(c CPU, m Motherboard)`) is decomposed at
  schema-design time into unary virtual attributes plus a conjunction of
  relational conditions (supplied as data). The `Decomposed` strategy runs the
  ordinary unary probe machinery (O(|R|+|S|) calls); the `DirectBinary` baseline
  calls the binary model once per surviving pair (O(|R|*|S|)). Both return the
  identical pair set.
- **Warm-cache regime** (`farsight/database.py::seed_cache`): pre-materialize a
  fraction `p` of virtual cells before a query, so the Phase I witness checks
  have materialized witnesses to prune against.
- **Engine abstraction** (`farsight/engine.py`): DuckDB primary, stdlib
  `sqlite3` fallback. The same probe queries / UPDATEs / final query run unchanged
  against either, reinforcing the paper's engine-independence claim.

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

If `pip` has no network, the prototype still runs on the system Python via the
sqlite3 fallback (you need `matplotlib`/`pandas`/`pytest` for the figures and
tests). Below, `python` means `.venv/bin/python`.

## Run the tests (exactness gate)

```sh
.venv/bin/python -m pytest
```

This asserts, for the canonical Crisis-Triage example **and** every workload
query, on every available backend:

1. Farsight's answer equals the Offline (full-materialization) ground truth;
2. `enrich(Farsight) <= enrich(Naive) <= enrich(Offline)`.

For the canonical example it pins the exact counts: Farsight **2**, Naive **7**,
Offline **7**, with identical answers.

## Reproduce the synthetic evaluation numbers and figures

```sh
# 1. per-query workload under all four strategies -> results/results.{csv,json}
.venv/bin/python experiments/run.py --n-orders 2000

# 2. the other experiments -> results/*.json
.venv/bin/python experiments/warmcache.py       # warm-cache sweep over p
.venv/bin/python experiments/scaling.py         # join-selectivity scaling (TPC-H)
.venv/bin/python experiments/binary_exp.py      # Section 4 decomposition sweep
.venv/bin/python experiments/allocation.py      # greedy vs round-robin
.venv/bin/python experiments/static_dynamic.py  # static vs dynamic probing
.venv/bin/python experiments/multiquery_reuse.py  # cross-query reuse
.venv/bin/python experiments/distinct_variance.py # DISTINCT seeds and skew
.venv/bin/python experiments/win_boundary.py    # loss-boundary sweeps

# 3. render the figures from results/*.json
.venv/bin/python experiments/figures.py
.venv/bin/python experiments/reuse_figure.py
```

Figures are written to `figures_out/`. Cost is reported as ENRICHMENT CALL
COUNTS only; no token or dollar figures are produced. `run.py --call-latency S`
adds a simulated per-call sleep of `S` seconds (label it as simulated; default 0
for pure counting).

## Real-data, real-model evaluation (no mocks, no API keys)

The synthetic experiments above use a deterministic mock enrichment. The
real-data evaluation replaces that with a REAL LLM serving a REAL public dataset,
and runs a head-to-head against the REAL LOTUS system on the same model.

- **Model**: `Qwen/Qwen2.5-3B-Instruct` (ungated, no HF token) served locally by
  **vLLM** with an OpenAI-compatible endpoint at `http://localhost:8000/v1`, at
  **temperature 0** (greedy, deterministic). Both Farsight's enrichment and LOTUS
  point at this same endpoint.
- **Dataset**: `McAuley-Lab/Amazon-Reviews-2023`, category `Magazine_Subscriptions`
  (ungated). Built into two related relations
  `REVIEWS(review_id, product_id, rating_real, body_text, is_complaint*)` and
  `PRODUCTS(product_id, category_real, avg_rating_real, num_ratings_real)` joined
  on `product_id`. `is_complaint` is the virtual attribute the model computes from
  `body_text` (a yes/no "does this review describe a defect/failure/complaint?").
- **Backend** (`farsight/llm_enrichment.py`): `LLMEnrichment` prompts the served
  model, parses yes/no to 0.0/1.0, and CACHES by `(attr, review_id)` so a cell is
  computed at most once; one distinct model call is the cost unit.

```sh
# 0. serve the model (separate terminal; needs a CUDA-12 torch — see Install note)
CUDA_VISIBLE_DEVICES=0 .venv/bin/vllm serve Qwen/Qwen2.5-3B-Instruct \
    --port 8000 --max-model-len 4096 --gpu-memory-utilization 0.85

# 1. Farsight vs Offline vs Naive on real data + real model (asserts exactness)
.venv/bin/python experiments/real_data.py --n-reviews 1500   # -> results/real_results.json

# 2. real LOTUS head-to-head on the same data/model (real LM-call counts)
.venv/bin/python experiments/lotus_baseline.py --n-reviews 1500  # -> results/lotus_results.json

# 3. the real-data figure
.venv/bin/python experiments/figure_real.py
```

`real_data.py` asserts Farsight's answer equals the Offline (materialize-all)
answer per query at temperature 0, and reports per-query model-call counts and
the measured per-call latency / wall-clock. `lotus_baseline.py` expresses the
selection and join queries as LOTUS `sem_filter` over the same data and counts
the real number of prompts LOTUS sends (by wrapping `LM._process_uncached_messages`).

Install note: vLLM must be paired with a torch built for the host CUDA driver.
On a CUDA-12.6 driver, `pip install vllm==0.8.5` (torch 2.6.0+cu124) works; the
newest vLLM ships a cu13 torch that needs a newer driver. `lotus-ai`, `datasets`,
and `openai` install alongside. These are only needed for the real-data and
baseline runs; the synthetic exactness gate and figures do not depend on them.

## SemBench scenarios and system baselines

The SemBench harnesses (`experiments/sembench_*.py`) expect the SemBench
repository cloned as a **sibling** of this repo:

```sh
git clone https://github.com/SemBench/SemBench ../sembench
```

Each harness reads a scenario's data and gold labels from
`../sembench/files/<scenario>/` and writes `results/sembench_*_results.json`.
The system baselines run the **real** LOTUS (`lotus-ai`) and **real** Palimpzest
runtimes against a deterministic gold-label oracle exposed through an embedded
OpenAI-compatible stub server (one request per prompt, counted); install each
baseline into its own venv, as their dependency pins conflict:

```sh
python3 -m venv .venv-lotus && .venv-lotus/bin/pip install lotus-ai
python3 -m venv .venv-pz    && .venv-pz/bin/pip install palimpzest
```

- `experiments/sembench_medical.py`, `sembench_ecomm.py`, `sembench_movie.py`,
  `sembench_animals.py`, `sembench_medical_full.py`, `sembench_ecomm_binary.py`:
  Farsight/Naive/pipeline counts per scenario query, answers asserted against
  the gold SQL.
- `experiments/sembench_lotus.py`: real LOTUS runs per scenario (`--scenario`).
- `experiments/palimpzest_baseline.py`, `sembench_pz_extra.py`: real Palimpzest
  runs against the counting stub.
- `experiments/sembench_compare_figure.py`: the per-scenario, per-system
  comparison figure (reads the results JSONs the above write).

The iPDB comparison (`experiments/ipdb_semanticmovies.py`, `ipdb_measure.py`,
`ipdb_stub_server.py`) runs iPDB's own SemanticMovies benchmark. Build iPDB from
https://github.com/purduedb/iPDB and set `IPDB_BIN` / `IPDB_DB` (defaults expect
the build at `../ipdb_build/`); the benchmark CSVs are fetched by
`ipdb_semanticmovies.py`.

## Datasets (linked, not shipped)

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
| TPC-H | DuckDB `tpch` extension (`INSTALL tpch`) | `experiments/scaling.py` |

## Layout

```
farsight/        core package (schema, synthesis, loop, allocation, baselines)
  schema.py        explicit query/relation/virtual-attribute + binary-predicate
  sqlsynth.py      probe-query synthesis (Phase I, lifting, Phase II closure)
  allocate.py      greedy (Eq. 2) and round-robin budget allocation
  strategies.py    Offline / Naive / OperatorPipeline / Farsight execution
  binary.py        Section 4: binary-predicate decomposition + baselines
  engine.py        DuckDB | sqlite3 wrapper
  database.py      table create / load / fetch / UPDATE write-back / seed_cache
  enrichment.py    deterministic counted enrichment mocks
  llm_enrichment.py  served-LLM enrichment backend (OpenAI-compatible endpoint)
  canonical.py     the Crisis-Triage example
experiments/     dataset gen, run harnesses, baselines, figure gen
tests/           pytest exactness gate + unit tests
data/            datasets land here (linked above; not shipped)
results/         generated CSV/JSON (not shipped; regenerated by the harnesses)
figures_out/     generated figures
```
