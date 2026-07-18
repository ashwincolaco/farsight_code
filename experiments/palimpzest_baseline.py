"""Measured Palimpzest baseline on the Farsight query slice (gold-label stub).

Drives the ACTUAL Palimpzest package (pip `palimpzest`, mitdbg/palimpzest) in
its DEFAULT configuration (QueryProcessorConfig(): pareto optimizer, MaxQuality
policy, parallel execution, no validator so no sentinel sampling) against an
in-process counting stub that speaks the OpenAI chat-completions protocol via
litellm (OPENAI_API_BASE pointed at 127.0.0.1). The stub answers every semantic
filter / convert deterministically FROM THE DATASET'S OWN GOLD LABELS, keyed by
the primary key embedded in the prompt's CONTEXT block, and counts requests and
unique input records per operator. Counts are therefore MEASURED, not modeled
(the ipdb_measure.py / ipdb_stub_server.py pattern).

Each task is the idiomatic Palimpzest program a user would write: MemoryDataset
plus sem_filter / sem_map, cheap real predicates as non-LLM UDF filters, and
relational distinct / groupby operators. Palimpzest has no HAVING-style
aggregate, so the ABCD HAVING query computes a per record boolean with sem_map,
aggregates with the relational groupby operator, and applies the threshold as a
non-LLM filter (noted in the result).

VENV: Palimpzest's dependency tree clashes with the main .venv, so this harness
runs in its own venv:

    python3 -m venv .venv-pz
    .venv-pz/bin/pip install palimpzest duckdb

Run (from code/):
    .venv-pz/bin/python experiments/palimpzest_baseline.py [query ids...]

Writes results/palimpzest_baseline.json (per query, after each query).
"""

from __future__ import annotations

import csv
import gzip
import json
import os
import re
import sys
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STUB_PORT = 8941

# point litellm's OpenAI provider at the stub BEFORE importing palimpzest
os.environ["OPENAI_API_KEY"] = "sk-stub"
os.environ["OPENAI_API_BASE"] = f"http://127.0.0.1:{STUB_PORT}/v1"
os.environ["OPENAI_BASE_URL"] = f"http://127.0.0.1:{STUB_PORT}/v1"

import palimpzest as pz  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
OUT = os.path.join(RESULTS_DIR, "palimpzest_baseline.json")

MED_CSV = os.path.abspath(os.path.join(
    ROOT, "..", "sembench", "files", "medical", "data",
    "patient_data_with_labels.csv"))
ECOMM_PARQUET = os.path.abspath(os.path.join(
    ROOT, "..", "sembench", "files", "ecomm", "data", "sf_4000",
    "styles_details.parquet"))
AGNEWS_CACHE = os.path.join(RESULTS_DIR, "ml_data_agnews.json")
AGNEWS_GOLD = os.path.join(ROOT, "data", "agnews_test_gold.json")
ABCD_GZ = os.path.join(ROOT, "data", "abcd_v1.1.json.gz")

AUDIO_NORMAL = {"none", "normal"}      # same as experiments/sembench_medical.py
XRAY_NORMAL = {"none", "00_normal"}

# --------------------------------------------------------------------------- #
# Counting stub (OpenAI chat-completions shape, answered from gold labels)
# --------------------------------------------------------------------------- #

LOCK = threading.Lock()
STATS: dict = {}
# ACTIVE describes the running query: how to find the record pk in the prompt,
# how to answer each filter condition, and how to fill each convert field.
ACTIVE: dict = {"pk_field": None, "filters": (), "fields": {}}


def reset_stats():
    with LOCK:
        STATS.clear()
        STATS.update({"requests": 0, "unknown_requests": 0,
                      "by_op": {}, "models": Counter()})


reset_stats()


def _record(key: str, pk, model: str):
    with LOCK:
        STATS["requests"] += 1
        STATS["models"][model] += 1
        op = STATS["by_op"].setdefault(key, {"requests": 0, "records": set()})
        op["requests"] += 1
        op["records"].add(pk)


class StubHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):  # quiet
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(n))
        texts = []
        for m in req.get("messages", []):
            c = m.get("content")
            if isinstance(c, str):
                texts.append(c)
            elif isinstance(c, list):
                texts.extend(b.get("text", "") for b in c if isinstance(b, dict))
        user = "\n".join(texts)
        model = req.get("model", "?")

        # the actual record context is the LAST "CONTEXT:" block (the system
        # prompt contains a worked example with its own CONTEXT block)
        ctx = user.rsplit("CONTEXT:", 1)[-1]
        m = re.search(r'"%s":\s*(\d+)' % re.escape(ACTIVE["pk_field"] or "?"), ctx)
        pk = int(m.group(1)) if m else None

        if "FILTER CONDITION:" in user and pk is not None:
            cond = re.findall(r"FILTER CONDITION:\s*(.+)", user)[-1].strip()
            fn = next((f for marker, f in ACTIVE["filters"] if marker in cond), None)
            if fn is None:
                with LOCK:
                    STATS["unknown_requests"] += 1
                content = "no gold rule for this condition.\n\nANSWER: FALSE\n---"
            else:
                _record(f"filter: {cond}", pk, model)
                content = f"gold-label lookup.\n\nANSWER: {'TRUE' if fn(pk) else 'FALSE'}\n---"
        elif "OUTPUT FIELDS:" in user and pk is not None:
            block = user.rsplit("OUTPUT FIELDS:", 1)[-1].split("CONTEXT:", 1)[0]
            names = re.findall(r"^- (\w+):", block, re.M)
            known = [f for f in names if f in ACTIVE["fields"]]
            if not known:
                with LOCK:
                    STATS["unknown_requests"] += 1
                content = "no gold rule for these fields.\n\nANSWER:\n{}\n---"
            else:
                _record(f"convert: {','.join(sorted(known))}", pk, model)
                ans = {f: ACTIVE["fields"][f](pk) for f in known}
                content = f"gold-label lookup.\n\nANSWER:\n{json.dumps(ans)}\n---"
        else:
            with LOCK:
                STATS["unknown_requests"] += 1
            content = "unrecognized request shape.\n\nANSWER: FALSE\n---"

        body = json.dumps({
            "id": "stub", "object": "chat.completion", "created": int(time.time()),
            "model": model,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": max(1, len(user) // 4),
                      "completion_tokens": max(1, len(content) // 4),
                      "total_tokens": max(2, (len(user) + len(content)) // 4)},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def start_stub():
    srv = ThreadingHTTPServer(("127.0.0.1", STUB_PORT), StubHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


# --------------------------------------------------------------------------- #
# Shared runner
# --------------------------------------------------------------------------- #

def run_program(dataset: pz.Dataset):
    """Run a Palimpzest program in the DEFAULT configuration and collect both
    stub-side (ground truth) and Palimpzest-side stats."""
    t0 = time.time()
    out = dataset.run(pz.QueryProcessorConfig(progress=False))
    wall = time.time() - t0
    df = out.to_df()

    stats = out.execution_stats
    pz_ops = []
    for ps in stats.plan_stats.values():
        for op in ps.operator_stats.values():
            llm_calls = sum(getattr(r, "total_llm_calls", 0) or 0
                            for r in op.record_op_stats_lst)
            pz_ops.append({"op_name": op.op_name,
                           "records_processed": len(op.record_op_stats_lst),
                           "pz_reported_llm_calls": llm_calls})
    plan = "\n".join(stats.plan_strs.values())

    with LOCK:
        by_op = {k: {"requests": v["requests"], "unique_records": len(v["records"])}
                 for k, v in STATS["by_op"].items()}
        measured = {"stub_requests": STATS["requests"],
                    "unknown_requests": STATS["unknown_requests"],
                    "by_operator": by_op,
                    "models": dict(STATS["models"])}
    return df, {"measured": measured,
                "pz_stats": {"physical_plan": plan, "operators": pz_ops,
                             "pz_total_execution_cost_usd": stats.total_execution_cost},
                "wall_seconds": round(wall, 1)}


def load_ref(path: str):
    p = os.path.join(RESULTS_DIR, path)
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return None


# --------------------------------------------------------------------------- #
# Queries
# --------------------------------------------------------------------------- #

def q_medical_q5():
    """SemBench medical Q5: never-smokers with abnormal lung audio AND abnormal
    chest X-ray (conjunction class)."""
    rows, gold_audio, gold_xray = [], {}, {}
    with open(MED_CSV) as f:
        for r in csv.DictReader(f):
            pid = int(r["patient_id"])
            rows.append({"patient_id": pid, "age": float(r["age"]),
                         "gender": r["gender"],
                         "smoking_history": r["smoking_history"],
                         "did_family_have_cancer": float(r["did_family_have_cancer"])})
            gold_audio[pid] = r["audio_diagnosis"]
            gold_xray[pid] = r["x_ray_diagnosis"]

    ACTIVE.update({
        "pk_field": "patient_id",
        "filters": (
            ("lung sound", lambda pid: gold_audio[pid] not in AUDIO_NORMAL),
            ("chest X-ray", lambda pid: gold_xray[pid] not in XRAY_NORMAL),
        ),
        "fields": {}})

    ds = pz.MemoryDataset(
        id="sembench-medical", vals=rows,
        schema=[{"name": "patient_id", "type": int, "desc": "patient id"},
                {"name": "age", "type": float, "desc": "patient age"},
                {"name": "gender", "type": str, "desc": "patient gender"},
                {"name": "smoking_history", "type": str,
                 "desc": "smoking history (Never / Former / Current)"},
                {"name": "did_family_have_cancer", "type": float,
                 "desc": "1.0 if family cancer history"}])
    ds = ds.filter(lambda r: r["smoking_history"] == "Never")
    ds = ds.sem_filter("The patient's lung sound recording is abnormal (shows "
                       "crackles, wheezes, or another abnormality).")
    ds = ds.sem_filter("The patient's chest X-ray is abnormal (shows a finding "
                       "other than normal).")
    df, info = run_program(ds)

    gold_ids = sorted(pid for pid in gold_audio
                      if next(r for r in rows if r["patient_id"] == pid)
                      ["smoking_history"] == "Never"
                      and gold_audio[pid] not in AUDIO_NORMAL
                      and gold_xray[pid] not in XRAY_NORMAL)
    got_ids = sorted(int(x) for x in df["patient_id"].tolist()) if len(df) else []
    ref = load_ref("sembench_medical_results.json") or {}
    return {
        "id": "sembench_medical_q5", "class": "conjunction",
        "dataset": f"SemBench medical, {len(rows)} patients ({MED_CSV})",
        "program": "filter(smoking_history == 'Never') [non-LLM UDF] "
                   ">> sem_filter(lung audio abnormal) >> sem_filter(x-ray abnormal)",
        "rows_out": len(df), "answer_ids": got_ids, "gold_ids": gold_ids,
        "answer_match": got_ids == gold_ids,
        "reference_counts": {"farsight": ref.get("farsight"),
                             "pipeline_model": ref.get("operator"),
                             "naive": ref.get("naive"),
                             "offline": ref.get("offline")},
        **info}


def q_ecomm_q13():
    """SemBench e-commerce Q13: eight-conjunct semantic selection
    (conjunction class)."""
    import duckdb
    con = duckdb.connect()
    recs = con.execute(f"""
        SELECT id, price, productDisplayName AS name,
               gender, usage, articleType.typeName AS article_type,
               baseColour AS base_colour, season,
               COALESCE('Short Sleeves' IN articleAttributes['Sleeve Length'], false) AS sleeve_short,
               COALESCE('Round Neck' IN articleAttributes['Neck'], false) AS neck_round,
               COALESCE('Striped' IN articleAttributes['Pattern'], false) AS pattern_striped
        FROM read_parquet('{ECOMM_PARQUET}')""").fetchall()
    cols = ("id", "price", "name", "gender", "usage", "article_type",
            "base_colour", "season", "sleeve_short", "neck_round",
            "pattern_striped")
    gold = {int(r[0]): dict(zip(cols, r)) for r in recs}
    con.close()
    rows = [{"id": pid, "price": float(g["price"]), "name": g["name"] or ""}
            for pid, g in gold.items()]

    ACTIVE.update({
        "pk_field": "id",
        "filters": (
            ("for men", lambda i: gold[i]["gender"] == "Men"),
            ("sports", lambda i: gold[i]["usage"] == "Sports"),
            ("t-shirt", lambda i: gold[i]["article_type"] == "Tshirts"),
            ("blue or black", lambda i: gold[i]["base_colour"] in ("Blue", "Black")),
            ("short sleeves", lambda i: bool(gold[i]["sleeve_short"])),
            ("round neck", lambda i: bool(gold[i]["neck_round"])),
            ("striped", lambda i: bool(gold[i]["pattern_striped"])),
            ("winter", lambda i: gold[i]["season"] != "Winter"),
        ),
        "fields": {}})

    ds = pz.MemoryDataset(
        id="sembench-ecomm", vals=rows,
        schema=[{"name": "id", "type": int, "desc": "product id"},
                {"name": "price", "type": float, "desc": "product price"},
                {"name": "name", "type": str, "desc": "product display name"}])
    # gold Q13 condition order: gender, usage, articleType, colour, sleeve,
    # neck, pattern, season
    ds = ds.sem_filter("The product is for men.")
    ds = ds.sem_filter("The product is for sports usage.")
    ds = ds.sem_filter("The product is a t-shirt.")
    ds = ds.sem_filter("The product's base colour is blue or black.")
    ds = ds.sem_filter("The product has short sleeves.")
    ds = ds.sem_filter("The product has a round neck.")
    ds = ds.sem_filter("The product has a striped pattern.")
    ds = ds.sem_filter("The product is not for the winter season.")
    df, info = run_program(ds)

    gold_ids = sorted(i for i, g in gold.items()
                      if g["gender"] == "Men" and g["usage"] == "Sports"
                      and g["article_type"] == "Tshirts"
                      and g["base_colour"] in ("Blue", "Black")
                      and g["sleeve_short"] and g["neck_round"]
                      and g["pattern_striped"] and g["season"] != "Winter")
    got_ids = sorted(int(x) for x in df["id"].tolist()) if len(df) else []
    ecomm = load_ref("sembench_ecomm_results.json") or {}
    ref = next((q.get("calls", {}) for q in ecomm.get("queries", [])
                if q.get("qid") == "Q13"), {})
    return {
        "id": "sembench_ecomm_q13", "class": "conjunction",
        "dataset": f"SemBench ecomm sf_4000, {len(rows)} products ({ECOMM_PARQUET})",
        "program": "eight chained sem_filters (gold Q13 conjuncts; the colour "
                   "disjunction is one filter, as in the gold SQL)",
        "rows_out": len(df), "answer_ids": got_ids, "gold_ids": gold_ids,
        "answer_match": got_ids == gold_ids,
        "reference_counts": {"farsight": ref.get("farsight"),
                             "pipeline_model": ref.get("pipeline"),
                             "naive": ref.get("naive"),
                             "offline": ref.get("offline")},
        **info}


def q_agnews_distinct():
    """AG News DISTINCT topics over 4,000 articles (saturation class)."""
    with open(AGNEWS_CACHE) as f:
        ag = json.load(f)
    rows = [{"article_id": r["article_id"], "text": r["text"]}
            for r in ag["eval_rows"]]
    classes = ag["classes"]

    if not os.path.exists(AGNEWS_GOLD):
        from datasets import load_dataset
        te = load_dataset("ag_news")["test"]
        gold_map = {str(i + 1): classes[lab]
                    for i, lab in enumerate(te["label"][: len(rows)])}
        os.makedirs(os.path.dirname(AGNEWS_GOLD), exist_ok=True)
        with open(AGNEWS_GOLD, "w") as f:
            json.dump(gold_map, f)
    with open(AGNEWS_GOLD) as f:
        gold = {int(k): v for k, v in json.load(f).items()}

    ACTIVE.update({
        "pk_field": "article_id",
        "filters": (),
        "fields": {"topic": lambda aid: gold[aid]}})

    ds = pz.MemoryDataset(
        id="agnews", vals=rows,
        schema=[{"name": "article_id", "type": int, "desc": "article id"},
                {"name": "text", "type": str, "desc": "the news article text"}])
    ds = ds.sem_map([{"name": "topic", "type": str,
                      "desc": "the topic of the article; exactly one of: "
                              "World, Sports, Business, Sci/Tech"}])
    ds = ds.distinct(["topic"])
    df, info = run_program(ds)

    gold_topics = sorted(set(gold[r["article_id"]] for r in rows))
    got_topics = sorted(set(df["topic"].tolist())) if len(df) else []
    ml = load_ref("ml_results.json") or {}
    ref = next((g.get("calls", {}) for g in ml.get("groups", [])
                if g.get("dataset") == "AG-News" and g.get("query") == "Distinct topics"), {})
    return {
        "id": "agnews_distinct", "class": "saturation",
        "dataset": f"AG News test split, first {len(rows)} articles "
                   "(results/ml_data_agnews.json; gold labels from HF ag_news)",
        "program": "sem_map(topic) >> distinct([topic]) (Palimpzest's "
                   "relational Distinct; no early stop)",
        "rows_out": len(df), "answer_topics": got_topics,
        "gold_topics": gold_topics, "answer_match": got_topics == gold_topics,
        "note": "the Farsight ml_results run used a trained classifier as its "
                "deterministic oracle; here the stub answers from the dataset's "
                "gold test labels. Counting is structural either way.",
        "reference_counts": {"farsight": ref.get("Farsight"),
                             "pipeline_model": ref.get("OperatorPipeline"),
                             "naive": ref.get("Naive"),
                             "offline": ref.get("Offline")},
        **info}


def load_abcd():
    with gzip.open(ABCD_GZ) as f:
        data = json.load(f)
    rows, gold_flow = [], {}
    for split in ("train", "dev", "test"):
        for c in data[split]:
            cid = int(c["convo_id"])
            rows.append({"convo_id": cid,
                         "member_level": c["scenario"]["personal"]["member_level"],
                         "n_turns": float(len(c["original"]))})
            gold_flow[cid] = c["scenario"]["flow"]
    return rows, gold_flow


def q_abcd_having():
    """ABCD: member levels with more than 25 account_access conversations
    (witness class; GROUP BY member_level HAVING SUM(is_account) > 25)."""
    rows, gold_flow = load_abcd()
    ACTIVE.update({
        "pk_field": "convo_id",
        "filters": (),
        "fields": {"is_account_access":
                   lambda cid: gold_flow[cid] == "account_access"}})

    ds = pz.MemoryDataset(
        id="abcd-having", vals=rows,
        schema=[{"name": "convo_id", "type": int, "desc": "conversation id"},
                {"name": "member_level", "type": str, "desc": "customer member level"},
                {"name": "n_turns", "type": float, "desc": "number of turns"}])
    ds = ds.sem_map([{"name": "is_account_access", "type": bool,
                      "desc": "true if the conversation follows the "
                              "account_access flow (customer trying to regain "
                              "account access), false otherwise"}])
    ds = ds.groupby(pz.GroupBySig(["member_level"], ["sum"], ["is_account_access"]))
    ds = ds.filter(lambda r: r["sum(is_account_access)"] > 25)
    df, info = run_program(ds)

    member_of = {r["convo_id"]: r["member_level"] for r in rows}
    sums = Counter(member_of[cid] for cid, fl in gold_flow.items()
                   if fl == "account_access")
    gold_levels = sorted(lv for lv, s in sums.items() if s > 25)
    got_levels = sorted(df["member_level"].tolist()) if len(df) else []
    uqe = load_ref("uqe_labelhiding.json") or {}
    ref = next((q.get("counts", {}) for q in uqe.get("queries", [])
                if q.get("id") == "abcd_b_having"), {})
    return {
        "id": "abcd_having", "class": "witness",
        "dataset": f"ABCD v1.1, {len(rows)} conversations ({ABCD_GZ})",
        "program": "sem_map(is_account_access) >> groupby(member_level, "
                   "sum(is_account_access)) >> filter(sum > 25) [non-LLM UDF]",
        "rows_out": len(df), "answer_levels": got_levels,
        "gold_levels": gold_levels, "answer_match": got_levels == gold_levels,
        "note": "Palimpzest has no HAVING-style aggregate operator, so the "
                "query is written the way a Palimpzest user would: an LLM "
                "convert per record, then the relational groupby operator and "
                "a non-LLM threshold filter. Every record must be converted.",
        "reference_counts": {"farsight": ref.get("farsight"),
                             "pipeline_model": ref.get("operator"),
                             "naive": ref.get("naive"),
                             "offline": ref.get("offline")},
        **info}


def q_abcd_conj():
    """ABCD: guests whose conversation follows the product_defect flow
    (tie class; real member_level pushdown under one virtual filter)."""
    rows, gold_flow = load_abcd()
    ACTIVE.update({
        "pk_field": "convo_id",
        "filters": (("product defect",
                     lambda cid: gold_flow[cid] == "product_defect"),),
        "fields": {}})

    ds = pz.MemoryDataset(
        id="abcd-conj", vals=rows,
        schema=[{"name": "convo_id", "type": int, "desc": "conversation id"},
                {"name": "member_level", "type": str, "desc": "customer member level"},
                {"name": "n_turns", "type": float, "desc": "number of turns"}])
    ds = ds.filter(lambda r: r["member_level"] == "guest")
    ds = ds.sem_filter("The conversation follows the product defect flow "
                       "(the customer reports a defective product).")
    df, info = run_program(ds)

    gold_ids = sorted(r["convo_id"] for r in rows
                      if r["member_level"] == "guest"
                      and gold_flow[r["convo_id"]] == "product_defect")
    got_ids = sorted(int(x) for x in df["convo_id"].tolist()) if len(df) else []
    uqe = load_ref("uqe_labelhiding.json") or {}
    ref = next((q.get("counts", {}) for q in uqe.get("queries", [])
                if q.get("id") == "abcd_a_conj"), {})
    return {
        "id": "abcd_conj", "class": "tie",
        "dataset": f"ABCD v1.1, {len(rows)} conversations ({ABCD_GZ})",
        "program": "filter(member_level == 'guest') [non-LLM UDF] "
                   ">> sem_filter(product_defect flow)",
        "rows_out": len(df), "answer_ids_n": len(got_ids),
        "answer_match": got_ids == gold_ids,
        "reference_counts": {"farsight": ref.get("farsight"),
                             "pipeline_model": ref.get("operator"),
                             "naive": ref.get("naive"),
                             "offline": ref.get("offline")},
        **info}


QUERIES = {
    "sembench_medical_q5": q_medical_q5,
    "sembench_ecomm_q13": q_ecomm_q13,
    "agnews_distinct": q_agnews_distinct,
    "abcd_having": q_abcd_having,
    "abcd_conj": q_abcd_conj,
}


def main():
    only = sys.argv[1:] or list(QUERIES)
    bad = [q for q in only if q not in QUERIES]
    if bad:
        raise SystemExit(f"unknown query ids {bad}; choose from {list(QUERIES)}")

    start_stub()
    os.makedirs(RESULTS_DIR, exist_ok=True)

    out = {"queries": {}}
    if os.path.exists(OUT):
        with open(OUT) as f:
            out = json.load(f)

    import importlib.metadata
    out["provenance"] = {
        "system": "Palimpzest (mitdbg/palimpzest, pip package)",
        "palimpzest_version": importlib.metadata.version("palimpzest"),
        "litellm_version": importlib.metadata.version("litellm"),
        "config": "QueryProcessorConfig() defaults: pareto optimizer, "
                  "MaxQuality policy, parallel execution, allow_* operator "
                  "defaults, no validator => no sentinel sampling "
                  "(progress=False for clean logs)",
        "models": "only OPENAI_API_KEY set, so Palimpzest's optimizer chooses "
                  "among OpenAI models; all calls routed to the local stub via "
                  "OPENAI_API_BASE",
        "oracle": "in-process counting stub answering every semantic filter / "
                  "convert from the dataset's own gold labels keyed by the pk "
                  "in the prompt CONTEXT (experiments/palimpzest_baseline.py)",
        "counting": "stub-side requests are ground truth; Palimpzest's own "
                    "per-operator record stats recorded alongside",
        "venv": ".venv-pz (separate from the main .venv)",
    }

    for qid in only:
        print(f"\n[{qid}] running...", flush=True)
        reset_stats()
        entry = QUERIES[qid]()
        out["queries"][qid] = entry
        with open(OUT, "w") as f:
            json.dump(out, f, indent=2, default=str)
        m = entry["measured"]
        print(f"[{qid}] stub_requests={m['stub_requests']} "
              f"unknown={m['unknown_requests']} rows_out={entry['rows_out']} "
              f"answer_match={entry['answer_match']} "
              f"wall={entry['wall_seconds']}s", flush=True)
        for op, c in m["by_operator"].items():
            print(f"    {op}: requests={c['requests']} "
                  f"unique_records={c['unique_records']}", flush=True)

    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
