"""UQE-style label-hiding at scale: AirDialogue (361,822 dialogues) and ABCD
(10,042 conversations).

Methodology (the UQE label-hiding protocol, same as our AG-News setup): each
dataset ships a gold per-dialogue label (AirDialogue: the agent action status;
ABCD: the flow / subflow the conversation follows). We HIDE that column and
re-derive it as a virtual categorical attribute whose enrichment oracle is a
deterministic dict lookup into the gold labels, recorded by an
EnrichmentCounter (the sembench_medical pattern). Call counts are therefore
purely structural: they measure which cells each strategy asks for, not any
model's quality. Real columns are the cheap metadata that needs no model:
dialogue length, airline route fields (AirDialogue), customer member level
(ABCD).

Data (cached under data/, gitignored):
  - AirDialogue: the official GCS tarball
    (https://storage.googleapis.com/airdialogue/airdialogue_data.tar.gz)
    returns HTTP 403, so we use the HuggingFace mirror google/air_dialogue
    (parquet revision dbdbe7bc): train (321,459) + validation (40,363)
    = 361,822 dialogues of the 402,038 total (the test split is not in the
    mirror). Gold label: action.status in {book, cancel, change, no_flight,
    no_reservation}.
  - ABCD v1.1: abcd_v1.1.json.gz from github.com/asappresearch/abcd,
    train+dev+test = 10,042 conversations. Gold labels: scenario.flow
    (10 values) and scenario.subflow (96 values).

Queries hit the structural levers on the supported fragment:
  (a) conjunctive selection: cheap real predicate AND virtual outcome;
      on ABCD also a two-virtual co-predicate variant (flow AND subflow).
  (b) GROUP BY a real key HAVING SUM(is_<outcome>) > c with the witness armed
      (SELECT emits the group key alone).
  (c) DISTINCT outcome with the declared domain: saturation at ~|domain|
      calls vs N rows. At 361,822 rows this is the headline ratio.
  (d) TOP-K: skipped. Both label sets are categorical; the only numeric
      virtual would be a model-derived score, not a gold label, which would
      break the deterministic-oracle isolation.

Every Farsight answer is asserted equal to run_offline's; every offline answer
is additionally checked against the gold SQL executed in DuckDB over the
fully-labeled table.

The full run takes over an hour (the Offline/Naive baselines enrich all
361,822 cells, three full passes per query), so the results json is written
after EVERY query and a rerun skips queries already in it. Delete
results/uqe_labelhiding.json to start fresh.

Run:
    .venv/bin/python experiments/uqe_labelhiding.py [--air-rows N] [--only air|abcd]
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import duckdb

from farsight import Engine, EnrichmentCounter, run_farsight, run_naive, run_offline
from farsight.database import create_schema, load_rows
from farsight.schema import Aggregate, Predicate, Query, Relation, Schema, VirtualAttribute
from farsight.sqlsynth import render_final_query
from farsight.strategies import run_operator_pipeline

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(CODE_DIR, "data")
RESULTS_DIR = os.path.join(CODE_DIR, "results")
ABCD_GZ = os.path.join(DATA_DIR, "abcd_v1.1.json.gz")
AIR_PARQUETS = [os.path.join(DATA_DIR, f"airdialogue_{s}.parquet")
                for s in ("train", "validation")]
AIR_NORM = os.path.join(DATA_DIR, "airdialogue_norm.parquet")

BATCH_SIZE = 64
SEED = 7


# --------------------------------------------------------------------------- #
# Data preparation
# --------------------------------------------------------------------------- #

def prepare_airdialogue() -> None:
    """Flatten the HF-mirror parquet splits once into a cached normalized
    parquet: one row per dialogue with a sequential pk, the cheap real
    metadata, and the gold status. Everything downstream (oracle dict, engine
    load, gold-SQL check) reads this single file, so pk <-> label consistency
    is guaranteed."""
    for p in AIR_PARQUETS:
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"{p} missing: download the google/air_dialogue parquet splits first")
    if os.path.exists(AIR_NORM):
        return
    files = "[" + ", ".join(f"'{p}'" for p in AIR_PARQUETS) + "]"
    con = duckdb.connect()
    con.execute(f"""
        COPY (
          SELECT row_number() OVER ()    AS did,
                 len(dialogue)           AS n_turns,
                 intent.goal             AS goal,
                 intent.departure_airport AS dep_airport,
                 intent.return_airport   AS ret_airport,
                 intent.max_price        AS max_price,
                 action.status           AS status
          FROM read_parquet({files})
        ) TO '{AIR_NORM}' (FORMAT PARQUET)""")
    con.close()


def air_gold(limit: int) -> dict[int, str]:
    con = duckdb.connect()
    where = f"WHERE did <= {limit}" if limit else ""
    pairs = con.execute(
        f"SELECT did, status FROM read_parquet('{AIR_NORM}') {where}").fetchall()
    con.close()
    gold = {int(d): s for d, s in pairs}
    assert all(s is not None for s in gold.values())
    return gold


def load_abcd():
    with gzip.open(ABCD_GZ) as f:
        data = json.load(f)
    rows, gold_flow, gold_subflow = [], {}, {}
    for split in ("train", "dev", "test"):
        for c in data[split]:
            cid = int(c["convo_id"])
            assert cid not in gold_flow, "duplicate convo_id across splits"
            rows.append({"convo_id": cid,
                         "member_level": c["scenario"]["personal"]["member_level"],
                         "n_turns": float(len(c["original"]))})
            gold_flow[cid] = c["scenario"]["flow"]
            gold_subflow[cid] = c["scenario"]["subflow"]
    return rows, gold_flow, gold_subflow


# --------------------------------------------------------------------------- #
# Gold-label oracles (deterministic, counted: the medical pattern)
# --------------------------------------------------------------------------- #

def cat_oracle(counter, attr, gold, pk_col):
    def f(row):
        counter.record(attr)
        return gold[row[pk_col]]
    return f


def flag_oracle(counter, attr, gold, pk_col, positive):
    def f(row):
        counter.record(attr)
        return 1.0 if gold[row[pk_col]] == positive else 0.0
    return f


def domain_of(gold: dict) -> tuple:
    return tuple(sorted(set(gold.values())))


# --------------------------------------------------------------------------- #
# Schemas and engines
# --------------------------------------------------------------------------- #

AIR_REAL = ("did", "n_turns", "goal", "dep_airport", "ret_airport", "max_price")
AIR_TEXT_REAL = {("DIALOGUES", "goal"), ("DIALOGUES", "dep_airport"),
                 ("DIALOGUES", "ret_airport")}
ABCD_REAL = ("convo_id", "member_level", "n_turns")
ABCD_TEXT_REAL = {("CONVOS", "member_level")}


def air_schema(virtual) -> Schema:
    return Schema((Relation("DIALOGUES", "did", AIR_REAL, tuple(virtual)),))


def abcd_schema(virtual) -> Schema:
    return Schema((Relation("CONVOS", "convo_id", ABCD_REAL, tuple(virtual)),))


def make_air_engine(schema: Schema, limit: int) -> Engine:
    e = Engine()
    assert e.backend == "duckdb", "this experiment requires the DuckDB backend"
    create_schema(e, schema, text_real=AIR_TEXT_REAL)
    cols = ", ".join(AIR_REAL)
    where = f"WHERE did <= {limit}" if limit else ""
    # bulk load (361,822 single INSERTs would dominate the runtime); the
    # resulting state is identical to load_rows: real columns set, virtual
    # NULL, materialization flags at their DEFAULT 0
    e.execute(f"INSERT INTO DIALOGUES ({cols}) "
              f"SELECT {cols} FROM read_parquet('{AIR_NORM}') {where}")
    # pk index so the per-cell fetch/write-back path is not a full scan per row
    e.execute("CREATE INDEX dialogues_pk ON DIALOGUES (did)")
    return e


def make_abcd_engine(schema: Schema, rows) -> Engine:
    e = Engine()
    assert e.backend == "duckdb"
    create_schema(e, schema, text_real=ABCD_TEXT_REAL)
    load_rows(e, schema.relation("CONVOS"), rows)
    e.execute("CREATE INDEX convos_pk ON CONVOS (convo_id)")
    return e


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #

def canon(rows):
    return sorted((tuple(r) for r in rows), key=lambda r: tuple(str(x) for x in r))


def run_query(qid, dataset, make_engine, schema, q, counter, gold_con, gold_sql,
              lever, note=""):
    print(f"\n[{qid}]  lever: {lever}", flush=True)
    res = {}
    for name, fn, kw in (("offline", run_offline, {}),
                         ("naive", run_naive, {}),
                         ("operator", run_operator_pipeline, {}),
                         ("farsight", run_farsight,
                          {"batch_size": BATCH_SIZE, "seed": SEED})):
        e = make_engine()
        counter.reset()
        t0 = time.perf_counter()
        r = fn(e, q, schema, counter, **kw)
        e.close()
        res[name] = r
        print(f"  {name:9s} calls={r.enrich_count:7d}  answer_rows={len(r.answer):6d}"
              f"  ({time.perf_counter() - t0:.1f}s)", flush=True)

    off, far = res["offline"], res["farsight"]
    exact = far.answer == off.answer
    assert exact, f"{qid}: Farsight answer differs from Offline"
    assert res["naive"].answer == off.answer, f"{qid}: Naive answer differs"
    assert res["operator"].answer == off.answer, f"{qid}: OperatorPipeline answer differs"
    gold_ans = canon(gold_con.execute(gold_sql).fetchall())
    gold_ok = gold_ans == canon(off.answer)
    assert gold_ok, f"{qid}: offline answer does not match the gold SQL"
    print(f"  exact={exact}  gold_sql_ok={gold_ok}  "
          f"farsight_per_attr={dict(far.counts)}  iterations={far.iterations}",
          flush=True)

    return {"id": qid, "dataset": dataset, "lever": lever, "note": note,
            "in_fragment": True,
            "final_sql": render_final_query(q, schema).replace("\n", " "),
            "gold_sql": gold_sql,
            "counts": {n: r.enrich_count for n, r in res.items()},
            "farsight_per_attr": dict(far.counts),
            "farsight_iterations": far.iterations,
            "answer_rows": len(off.answer),
            "exact": exact, "gold_sql_ok": gold_ok,
            "wall_seconds": {n: round(r.total_time, 2) for n, r in res.items()}}


# --------------------------------------------------------------------------- #
# AirDialogue queries
# --------------------------------------------------------------------------- #

def run_airdialogue(counter, limit: int, runner):
    prepare_airdialogue()
    gold = air_gold(limit)
    dom = domain_of(gold)
    n = len(gold)
    label_counts = {v: sum(1 for s in gold.values() if s == v) for v in dom}
    print(f"\n=== AirDialogue: {n} dialogues, status domain {dom} ===")
    print(f"    label counts: {label_counts}", flush=True)
    assert "book" in dom

    gold_con = duckdb.connect()
    where = f"WHERE did <= {limit}" if limit else ""
    gold_con.execute(f"CREATE VIEW g AS SELECT * FROM read_parquet('{AIR_NORM}') {where}")

    def status_attr():
        return VirtualAttribute("status", "DIALOGUES",
                                cat_oracle(counter, "status", gold, "did"),
                                cost=1.0, domain_values=dom)

    def is_book_attr():
        return VirtualAttribute("is_book", "DIALOGUES",
                                flag_oracle(counter, "is_book", gold, "did", "book"),
                                cost=1.0, domain_min=0.0, domain_max=1.0)

    # (a) conjunctive selection: real route predicate AND virtual outcome
    schema = air_schema([status_attr()])
    q = Query("air_a_conj", ("DIALOGUES",), predicates=(
        Predicate("DIALOGUES", "dep_airport", "=", "DFW", is_virtual=False),
        Predicate("DIALOGUES", "status", "=", "book", is_virtual=True)),
        select="DIALOGUES.did")
    runner(
        "air_a_conj", "airdialogue", lambda: make_air_engine(schema, limit),
        schema, q, counter, gold_con,
        "SELECT did FROM g WHERE dep_airport = 'DFW' AND status = 'book'",
        lever="conjunctive selection (real pushdown under a virtual filter)",
        note="every cell surviving the real predicate is provably necessary, so "
             "Farsight matches the OperatorPipeline pushdown floor; the gap is "
             "vs Naive (full-column enrichment)")

    # (b) GROUP BY real key HAVING SUM(is_book) > c, witness armed
    schema = air_schema([is_book_attr()])
    q = Query("air_b_having", ("DIALOGUES",),
              aggregate=Aggregate("DIALOGUES", ("dep_airport",), "SUM",
                                  "is_book", ">", 100.0, True),
              select="DIALOGUES.dep_airport")
    runner(
        "air_b_having", "airdialogue", lambda: make_air_engine(schema, limit),
        schema, q, counter, gold_con,
        "SELECT dep_airport FROM g GROUP BY dep_airport "
        "HAVING SUM(CASE WHEN status = 'book' THEN 1.0 ELSE 0.0 END) > 100.0",
        lever="HAVING SUM witness (group settles once its settled sum passes c)",
        note="every airport group truly exceeds c=100 booked dialogues, so all "
             "groups settle IN early; SELECT emits the group key alone, arming "
             "the witness")

    # (c) DISTINCT status with the declared 5-value domain: the headline
    schema = air_schema([status_attr()])
    q = Query("air_c_distinct", ("DIALOGUES",),
              distinct_key=("DIALOGUES", "status"),
              select="DISTINCT DIALOGUES.status")
    runner(
        "air_c_distinct", "airdialogue", lambda: make_air_engine(schema, limit),
        schema, q, counter, gold_con,
        "SELECT DISTINCT status FROM g",
        lever="DISTINCT domain saturation (~|domain| calls vs N rows)",
        note=f"5-value declared domain over {n} rows; saturation is gated by "
             f"the rarest status ('change': {label_counts.get('change', 0)} rows)")

    meta = {"rows": n, "status_counts": label_counts, "domain": list(dom),
            "source": "HuggingFace mirror google/air_dialogue (parquet, rev dbdbe7bc), "
                      "train+validation = 361,822 of 402,038 dialogues (test split "
                      "not mirrored; official GCS tarball returns HTTP 403)",
            "limited_to": limit or None}
    gold_con.close()
    return meta


# --------------------------------------------------------------------------- #
# ABCD queries
# --------------------------------------------------------------------------- #

def run_abcd(counter, runner):
    rows, gold_flow, gold_subflow = load_abcd()
    flow_dom, subflow_dom = domain_of(gold_flow), domain_of(gold_subflow)
    n = len(rows)
    flow_counts = {v: sum(1 for s in gold_flow.values() if s == v) for v in flow_dom}
    print(f"\n=== ABCD: {n} conversations, {len(flow_dom)} flows, "
          f"{len(subflow_dom)} subflows ===", flush=True)
    assert "product_defect" in flow_dom and "account_access" in flow_dom
    assert "return_size" in subflow_dom

    gold_con = duckdb.connect()
    gold_con.execute("CREATE TABLE g (convo_id BIGINT, member_level VARCHAR, "
                     "n_turns DOUBLE, flow VARCHAR, subflow VARCHAR)")
    gold_con.executemany(
        "INSERT INTO g VALUES (?, ?, ?, ?, ?)",
        [(r["convo_id"], r["member_level"], r["n_turns"],
          gold_flow[r["convo_id"]], gold_subflow[r["convo_id"]]) for r in rows])

    def flow_attr():
        return VirtualAttribute("flow", "CONVOS",
                                cat_oracle(counter, "flow", gold_flow, "convo_id"),
                                cost=1.0, domain_values=flow_dom)

    def subflow_attr():
        return VirtualAttribute("subflow", "CONVOS",
                                cat_oracle(counter, "subflow", gold_subflow, "convo_id"),
                                cost=1.0, domain_values=subflow_dom)

    def is_account_attr():
        return VirtualAttribute("is_account", "CONVOS",
                                flag_oracle(counter, "is_account", gold_flow,
                                            "convo_id", "account_access"),
                                cost=1.0, domain_min=0.0, domain_max=1.0)

    # (a) conjunctive selection: real member predicate AND virtual flow
    schema = abcd_schema([flow_attr()])
    q = Query("abcd_a_conj", ("CONVOS",), predicates=(
        Predicate("CONVOS", "member_level", "=", "guest", is_virtual=False),
        Predicate("CONVOS", "flow", "=", "product_defect", is_virtual=True)),
        select="CONVOS.convo_id")
    runner(
        "abcd_a_conj", "abcd", lambda: make_abcd_engine(schema, rows),
        schema, q, counter, gold_con,
        "SELECT convo_id FROM g WHERE member_level = 'guest' AND flow = 'product_defect'",
        lever="conjunctive selection (real pushdown under a virtual filter)",
        note="same floor situation as air_a_conj: Farsight == OperatorPipeline, "
             "both well under Naive")

    # (a2) two-virtual co-predicate: flow AND subflow under the real filter
    schema = abcd_schema([flow_attr(), subflow_attr()])
    q = Query("abcd_a2_copred", ("CONVOS",), predicates=(
        Predicate("CONVOS", "member_level", "=", "guest", is_virtual=False),
        Predicate("CONVOS", "flow", "=", "product_defect", is_virtual=True),
        Predicate("CONVOS", "subflow", "=", "return_size", is_virtual=True)),
        select="CONVOS.convo_id")
    runner(
        "abcd_a2_copred", "abcd", lambda: make_abcd_engine(schema, rows),
        schema, q, counter, gold_con,
        "SELECT convo_id FROM g WHERE member_level = 'guest' "
        "AND flow = 'product_defect' AND subflow = 'return_size'",
        lever="co-predicate pruning (two virtual conjuncts on one relation)",
        note="a row failing either materialized label leaves the other label's "
             "necessity filter, so Farsight beats the pipeline's 2x-per-row floor")

    # (b) GROUP BY member_level HAVING SUM(is_account) > c, witness armed
    schema = abcd_schema([is_account_attr()])
    q = Query("abcd_b_having", ("CONVOS",),
              aggregate=Aggregate("CONVOS", ("member_level",), "SUM",
                                  "is_account", ">", 25.0, True),
              select="CONVOS.member_level")
    runner(
        "abcd_b_having", "abcd", lambda: make_abcd_engine(schema, rows),
        schema, q, counter, gold_con,
        "SELECT member_level FROM g GROUP BY member_level "
        "HAVING SUM(CASE WHEN flow = 'account_access' THEN 1.0 ELSE 0.0 END) > 25.0",
        lever="HAVING SUM witness (group settles once its settled sum passes c)",
        note="all four member levels truly exceed c=25 account_access "
             "conversations, so every group settles IN early")

    # (c) DISTINCT flow with the declared 10-value domain
    schema = abcd_schema([flow_attr()])
    q = Query("abcd_c_distinct", ("CONVOS",),
              distinct_key=("CONVOS", "flow"), select="DISTINCT CONVOS.flow")
    runner(
        "abcd_c_distinct", "abcd", lambda: make_abcd_engine(schema, rows),
        schema, q, counter, gold_con,
        "SELECT DISTINCT flow FROM g",
        lever="DISTINCT domain saturation (~|domain| calls vs N rows)",
        note=f"10-value declared domain over {n} rows; rarest flow "
             f"'manage_account' has {flow_counts['manage_account']} rows")

    # (c2) DISTINCT subflow: the 96-value stress case for saturation
    schema = abcd_schema([subflow_attr()])
    q = Query("abcd_c2_distinct_subflow", ("CONVOS",),
              distinct_key=("CONVOS", "subflow"), select="DISTINCT CONVOS.subflow")
    runner(
        "abcd_c2_distinct_subflow", "abcd", lambda: make_abcd_engine(schema, rows),
        schema, q, counter, gold_con,
        "SELECT DISTINCT subflow FROM g",
        lever="DISTINCT domain saturation, large domain (96 values)",
        note="saturation must witness all 96 subflows, so the ratio shrinks as "
             "the domain grows and its rarest values thin out: the honest limit "
             "of the saturation lever")

    meta = {"rows": n, "flows": len(flow_dom), "subflows": len(subflow_dom),
            "flow_counts": flow_counts,
            "source": "abcd_v1.1.json.gz from github.com/asappresearch/abcd "
                      "(train+dev+test)"}
    gold_con.close()
    return meta


# --------------------------------------------------------------------------- #

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--air-rows", type=int, default=0,
                    help="limit AirDialogue to the first N dialogues "
                         "(0 = all; smoke-testing only)")
    ap.add_argument("--only", choices=("air", "abcd"), default=None)
    args = ap.parse_args(argv)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    fname = "uqe_labelhiding_smoke.json" if args.air_rows else "uqe_labelhiding.json"
    path = os.path.join(RESULTS_DIR, fname)

    out = {"params": {"batch_size": BATCH_SIZE, "seed": SEED, "backend": "duckdb"},
           "topk": "skipped: both gold label sets are categorical; a numeric "
                   "virtual would need a model-derived score, not a gold label",
           "datasets": {}, "queries": []}
    if os.path.exists(path):  # resume: full passes cost minutes each
        with open(path) as f:
            out = json.load(f)
        if out["queries"]:
            print(f"resuming from results/{fname}: "
                  f"{[q['id'] for q in out['queries']]} already done", flush=True)

    def save():
        with open(path, "w") as f:
            json.dump(out, f, indent=2)

    done = {q["id"] for q in out["queries"]}

    def runner(qid, *a, **kw):
        if qid in done:
            print(f"\n[{qid}]  already in checkpoint, skipping", flush=True)
            return
        out["queries"].append(run_query(qid, *a, **kw))
        save()

    counter = EnrichmentCounter()
    if args.only in (None, "abcd"):
        out["datasets"]["abcd"] = run_abcd(counter, runner)
        save()
    if args.only in (None, "air"):
        out["datasets"]["airdialogue"] = run_airdialogue(counter, args.air_rows, runner)
        save()

    air_c = next((r for r in out["queries"] if r["id"] == "air_c_distinct"), None)
    if air_c and "airdialogue" in out["datasets"]:
        ratio = air_c["counts"]["naive"] / max(1, air_c["counts"]["farsight"])
        out["headline"] = (f"DISTINCT saturation at {out['datasets']['airdialogue']['rows']} "
                           f"rows: {air_c['counts']['naive']} naive calls vs "
                           f"{air_c['counts']['farsight']} Farsight calls "
                           f"({ratio:.0f}x)")
        print(f"\nHEADLINE: {out['headline']}")
        save()

    print(f"wrote results/{fname}")
    return out


if __name__ == "__main__":
    main()
