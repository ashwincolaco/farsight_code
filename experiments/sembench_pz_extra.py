"""Measured Palimpzest counts for two extra Farsight head-to-heads
(gold-label counting stub), modeled on experiments/palimpzest_baseline.py.

Same methodology as palimpzest_baseline.py: the ACTUAL Palimpzest package
(v1.5.3) in its DEFAULT QueryProcessorConfig, driven against an in-process
counting stub that speaks the OpenAI chat-completions protocol and answers every
semantic filter / convert / JOIN deterministically FROM THE DATASET'S OWN GOLD
LABELS, keyed by the primary key embedded in the prompt CONTEXT. Counts are
MEASURED (the stub sees every request), with Palimpzest's own per-operator
record stats recorded alongside. The stub is extended here with a JOIN branch
(LEFT/RIGHT CONTEXT + JOIN CONDITION) so that Palimpzest's semantic join
(sem_join) can be answered from gold and its calls counted.

Queries:
  movie_semjoin      SemBench movie, same-sentiment pair query on the single
                     film with 256 reviews, expressed as Palimpzest's native
                     semantic self-join (sem_join). The LOTUS-equivalent.
  movie_decomposed   The SAME query expressed the idiomatic Palimpzest way a
                     user would after realizing sentiment is a per-row label:
                     sem_map(sentiment) once per review, then a relational
                     (non-LLM) equi-join on the materialized column. The
                     Farsight-equivalent unary decomposition.
  animals_q7         SemBench wildlife zebra-AND-impala cities: gold INTERSECT
                     of two GROUP BY city HAVING MAX(has_X) > 0 memberships,
                     each written the ABCD-HAVING way (sem_map per image +
                     relational groupby(max) + non-LLM threshold), city sets
                     intersected client-side.

Run (from code/):
    .venv-pz/bin/python experiments/sembench_pz_extra.py [ids...]
Writes results/sembench_pz_extra.json (per query, after each query).
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STUB_PORT = 8942

os.environ["OPENAI_API_KEY"] = "sk-stub"
os.environ["OPENAI_API_BASE"] = f"http://127.0.0.1:{STUB_PORT}/v1"
os.environ["OPENAI_BASE_URL"] = f"http://127.0.0.1:{STUB_PORT}/v1"

import palimpzest as pz  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
OUT = os.path.join(RESULTS_DIR, "sembench_pz_extra.json")

MOVIE_DIR = os.path.abspath(os.path.join(
    ROOT, "..", "sembench", "files", "movie"))
REVIEWS_CSV = os.path.join(MOVIE_DIR, "data", "sf_2000", "Reviews.csv")
ANIMALS_DIR = os.path.abspath(os.path.join(
    ROOT, "..", "sembench", "files", "animals"))
IMG_CSV = os.path.join(ANIMALS_DIR, "data", "sf_200", "image_data.csv")

ANT = "ant_man_and_the_wasp_quantumania"
SENTIMENTS = ("POSITIVE", "NEGATIVE")

# --------------------------------------------------------------------------- #
# Counting stub (OpenAI chat-completions shape, answered from gold labels).
# Extends palimpzest_baseline.py's stub with a JOIN branch.
# --------------------------------------------------------------------------- #

LOCK = threading.Lock()
STATS: dict = {}
# ACTIVE: how to find the record pk in the prompt, how to answer each filter
# condition, how to fill each convert field, and how to answer a join.
ACTIVE: dict = {"pk_field": None, "filters": (), "fields": {}, "join": None}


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


def _pk_in(text: str):
    m = re.search(r'"%s":\s*(\d+)' % re.escape(ACTIVE["pk_field"] or "?"), text)
    return int(m.group(1)) if m else None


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

        if "JOIN CONDITION:" in user and ACTIVE.get("join") is not None:
            # the real records are the LAST LEFT CONTEXT / RIGHT CONTEXT blocks
            # (the system prompt carries an example with its own such blocks)
            right_block = user.rsplit("RIGHT CONTEXT:", 1)[-1]
            left_block = (user.rsplit("RIGHT CONTEXT:", 1)[0]
                          .rsplit("LEFT CONTEXT:", 1)[-1])
            lpk, rpk = _pk_in(left_block), _pk_in(right_block)
            cond = re.findall(r"JOIN CONDITION:\s*(.+)", user)[-1].strip()
            if lpk is None or rpk is None:
                with LOCK:
                    STATS["unknown_requests"] += 1
                content = "no gold rule for this join.\n\nANSWER: FALSE\n---"
            else:
                _record(f"join: {cond}", (lpk, rpk), model)
                ok = ACTIVE["join"](lpk, rpk)
                content = f"gold-label lookup.\n\nANSWER: {'TRUE' if ok else 'FALSE'}\n---"
            return self._reply(model, user, content)

        ctx = user.rsplit("CONTEXT:", 1)[-1]
        pk = _pk_in(ctx)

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

        self._reply(model, user, content)

    def _reply(self, model, user, content):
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
# Shared runner (default config, both stub-side and Palimpzest-side stats)
# --------------------------------------------------------------------------- #

def run_program(dataset: pz.Dataset):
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


# --------------------------------------------------------------------------- #
# Data loaders
# --------------------------------------------------------------------------- #

def load_ant_reviews(limit=None):
    """All reviews with a global rid (1-indexed by file order, matching
    sembench_movie.py), gold sentiment by rid, restricted to the ANT film."""
    rows, gold = [], {}
    with open(REVIEWS_CSV) as f:
        for i, r in enumerate(csv.DictReader(f), 1):
            gold[i] = r["scoreSentiment"]
            if r["id"] == ANT:
                rows.append({"rid": i, "reviewId": int(r["reviewId"]),
                             "reviewText": r["reviewText"] or ""})
    if limit is not None:
        rows = rows[:limit]
    return rows, gold


def load_images():
    rows, gold_species = [], {}
    with open(IMG_CSV) as f:
        for i, r in enumerate(csv.DictReader(f), 1):
            rows.append({"image_id": i, "city": r["City"],
                         "station_id": r["StationID"]})
            gold_species[i] = r["Species"]
    return rows, gold_species


REVIEW_SCHEMA = [
    {"name": "rid", "type": int, "desc": "surrogate review id"},
    {"name": "reviewId", "type": int, "desc": "rotten tomatoes review id"},
    {"name": "reviewText", "type": str, "desc": "the text of the review"},
]


# --------------------------------------------------------------------------- #
# Q: movie semantic self-join (native sem_join) -- the LOTUS-equivalent
# --------------------------------------------------------------------------- #

def q_movie_semjoin(limit=None):
    rows, gold = load_ant_reviews(limit)
    n = len(rows)
    ACTIVE.update({
        "pk_field": "rid", "filters": (), "fields": {},
        "join": lambda l, r: gold[l] == gold[r]})

    reviews = pz.MemoryDataset(id="movie-semjoin", vals=rows, schema=REVIEW_SCHEMA)
    pairs = reviews.sem_join(
        reviews,
        "The two reviews express the same sentiment (both POSITIVE or both "
        "NEGATIVE about the film).")
    df, info = run_program(pairs)

    # gold same-sentiment pairs (exclude self-rid), for an exactness check
    gold_pairs = sum(1 for a in rows for b in rows
                     if a["rid"] != b["rid"] and gold[a["rid"]] == gold[b["rid"]])
    got_pairs = len(df)
    return {
        "id": "movie_semjoin", "class": "self-join (native semantic join)",
        "measured_or_computed": "measured",
        "dataset": f"SemBench movie sf_2000, film {ANT}, {n} reviews ({REVIEWS_CSV})",
        "program": "reviews(film).sem_join(reviews(film), 'same sentiment') "
                   "-- Palimpzest's native semantic join, one LLM call per "
                   "candidate pair (NestedLoopsJoin under MaxQuality)",
        "n_reviews": n, "pairs_out": got_pairs,
        "gold_same_sentiment_pairs_excl_self": gold_pairs,
        "reference_counts": {"lotus_semjoin": n * (n - 1), "naive_pair_join": n * (n - 1),
                             "farsight": n},
        "note": "Palimpzest's sem_join evaluates the pair predicate on the full "
                f"cross product ({n}x{n}={n*n}), including the {n} self-pairs it "
                "does not exclude; the paper's LOTUS/naive number n*(n-1)="
                f"{n*(n-1)} excludes the diagonal. Measured = stub join requests.",
        **info}


# --------------------------------------------------------------------------- #
# Q: movie decomposed (sem_map sentiment once + relational join) -- Farsight-eq
# --------------------------------------------------------------------------- #

def q_movie_decomposed(limit=None):
    rows, gold = load_ant_reviews(limit)
    n = len(rows)
    sentiment_col = [{"name": "sentiment", "type": str,
                      "desc": "the sentiment of the review; exactly one of: "
                              "POSITIVE, NEGATIVE"}]
    ACTIVE.update({
        "pk_field": "rid", "filters": (),
        "fields": {"sentiment": lambda rid: gold[rid]},
        "join": None})

    # (A) unary-decomposition floor: enrich each review's sentiment ONCE.
    reset_stats()
    reviews = pz.MemoryDataset(id="movie-decomp", vals=rows, schema=REVIEW_SCHEMA)
    enriched = reviews.sem_map(sentiment_col)
    df_enr, enr_info = run_program(enriched)
    enrich_once = enr_info["measured"]["stub_requests"]

    # (B) the same decomposition written as a single lazy expression:
    #     enriched.join(enriched, on='sentiment'). The join is relational
    #     (0 LLM); Palimpzest re-enriches BOTH inputs (no CSE) -> 2n converts.
    reset_stats()
    reviews2 = pz.MemoryDataset(id="movie-decomp2", vals=rows, schema=REVIEW_SCHEMA)
    enriched2 = reviews2.sem_map(sentiment_col)
    pairs = enriched2.join(enriched2, on="sentiment")   # relational, non-LLM
    df, lazy_info = run_program(pairs)
    lazy_total = lazy_info["measured"]["stub_requests"]
    join_llm = sum(o["pz_reported_llm_calls"] for o in lazy_info["pz_stats"]["operators"]
                   if o["op_name"] == "RelationalJoin")

    gold_pairs_excl_self = sum(1 for a in rows for b in rows
                               if a["rid"] != b["rid"]
                               and gold[a["rid"]] == gold[b["rid"]])
    return {
        "id": "movie_decomposed", "class": "self-join (unary decomposition)",
        "measured_or_computed": "measured",
        "dataset": f"SemBench movie sf_2000, film {ANT}, {n} reviews ({REVIEWS_CSV})",
        "program": "reviews(film).sem_map(sentiment) [one LLM convert per review] "
                   ">> join(self, on='sentiment') [relational, non-LLM]",
        "n_reviews": n,
        "enrich_once_llm_calls": enrich_once,
        "relational_join_llm_calls": join_llm,
        "lazy_join_llm_calls": lazy_total,
        "pairs_out": len(df),
        "gold_same_sentiment_pairs_excl_self": gold_pairs_excl_self,
        "reference_counts": {"lotus_semjoin": n * (n - 1), "farsight": n},
        "note": "The idiomatic Palimpzest program once the user realizes "
                "sentiment is a per-row attribute: enrich each review once "
                f"(sem_map, measured {enrich_once}) then join relationally on the "
                f"materialized column (RelationalJoin, measured {join_llm} LLM "
                "calls). This is exactly Farsight's unary decomposition (n calls), "
                "done by hand. CAVEAT: writing it as the single lazy expression "
                "enriched.join(enriched) makes Palimpzest re-enrich BOTH join "
                f"inputs (no common-subexpression sharing across join inputs) = "
                f"2n = {lazy_total} converts; the enrich-once floor {enrich_once} "
                "requires materializing the sem_map before the relational join.",
        "pz_stats_enrich_once": enr_info["pz_stats"],
        "pz_stats_lazy_join": lazy_info["pz_stats"],
        "wall_seconds": round(enr_info["wall_seconds"] + lazy_info["wall_seconds"], 1)}


# --------------------------------------------------------------------------- #
# Q: animals Q7 zebra-AND-impala cities (INTERSECT of two HAVING-MAX memberships)
# --------------------------------------------------------------------------- #

def _membership_cities(vals, gold_species, species):
    """One GROUP BY city HAVING MAX(has_X) > 0 membership, the ABCD-HAVING way:
    sem_map(has_X bool) per image + relational groupby(max) + non-LLM threshold."""
    attr = f"has_{species.lower()}"
    ACTIVE.update({
        "pk_field": "image_id", "filters": (), "join": None,
        "fields": {attr: lambda iid, sp=species: sp in gold_species[iid]}})
    ds = pz.MemoryDataset(
        id=f"animals-{attr}", vals=vals,
        schema=[{"name": "image_id", "type": int, "desc": "camera-trap image id"},
                {"name": "city", "type": str, "desc": "the city of the sighting"},
                {"name": "station_id", "type": str, "desc": "camera station id"}])
    ds = ds.sem_map([{"name": attr, "type": bool,
                      "desc": f"true if this camera-trap image contains "
                              f"a {species.lower()}, false otherwise"}])
    ds = ds.groupby(pz.GroupBySig(["city"], ["max"], [attr]))
    ds = ds.filter(lambda r, a=attr: r[f"max({a})"] > 0)
    df, info = run_program(ds)
    cities = sorted(df["city"].tolist()) if len(df) else []
    return cities, info


def q_animals_q7():
    vals, gold_species = load_images()

    reset_stats()
    zebra_cities, zinfo = _membership_cities(vals, gold_species, "ZEBRA")
    z_measured = zinfo["measured"]["stub_requests"]

    reset_stats()
    impala_cities, iinfo = _membership_cities(vals, gold_species, "IMPALA")
    i_measured = iinfo["measured"]["stub_requests"]

    answer = sorted(set(zebra_cities) & set(impala_cities))
    gold = sorted({r["city"] for r in vals
                   if "ZEBRA" in gold_species[r["image_id"]]}
                  & {r["city"] for r in vals
                     if "IMPALA" in gold_species[r["image_id"]]})
    total = z_measured + i_measured
    return {
        "id": "animals_q7", "class": "conjunction of two HAVING-MAX memberships",
        "measured_or_computed": "measured",
        "dataset": f"SemBench wildlife sf_200, {len(vals)} camera-trap images ({IMG_CSV})",
        "program": "(GROUP BY city HAVING MAX(has_zebra) > 0) INTERSECT "
                   "(GROUP BY city HAVING MAX(has_impala) > 0); each membership = "
                   "sem_map(has_X bool) per image >> groupby(city, max(has_X)) >> "
                   "filter(max > 0) [non-LLM]; city sets intersected client-side",
        "measured_calls_total": total,
        "measured_by_membership": {"has_zebra": z_measured, "has_impala": i_measured},
        "zebra_cities": zebra_cities, "impala_cities": impala_cities,
        "answer": answer, "gold_answer": gold, "answer_match": answer == gold,
        "reference_counts": {"naive": 400, "pipeline": 400, "farsight": 180,
                             "farsight_per_attr": {"has_zebra": 116, "has_impala": 64}},
        "note": "Palimpzest has no HAVING-style aggregate and one aggregate per "
                "query, so the gold INTERSECT is two memberships written the "
                "ABCD-HAVING way; every image is converted once per attribute "
                "(200 + 200), matching Naive = 400. A single sem_map producing "
                "both booleans would be 200, but that fuses two questions into "
                "one call and departs from the paper's one-call-per-image-per-"
                "attribute convention.",
        "membership_pz_stats": {"has_zebra": zinfo, "has_impala": iinfo}}


QUERIES = {
    "movie_semjoin": q_movie_semjoin,
    "movie_decomposed": q_movie_decomposed,
    "animals_q7": q_animals_q7,
}


def main():
    argv = sys.argv[1:]
    limit = None
    ids = []
    for a in argv:
        if a.startswith("--limit="):
            limit = int(a.split("=", 1)[1])
        else:
            ids.append(a)
    only = ids or list(QUERIES)
    bad = [q for q in only if q not in QUERIES]
    if bad:
        raise SystemExit(f"unknown ids {bad}; choose from {list(QUERIES)}")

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
        "config": "QueryProcessorConfig() defaults: pareto optimizer, MaxQuality "
                  "policy, parallel execution, no validator => no sentinel "
                  "sampling (progress=False for clean logs)",
        "models": "only OPENAI_API_KEY set; Palimpzest's optimizer chooses among "
                  "OpenAI models; all calls routed to the local stub via "
                  "OPENAI_API_BASE",
        "oracle": "in-process counting stub answering every semantic filter / "
                  "convert / join from the dataset's own gold labels keyed by the "
                  "pk in the prompt CONTEXT (experiments/sembench_pz_extra.py; "
                  "extends experiments/palimpzest_baseline.py with a JOIN branch)",
        "counting": "stub-side requests are ground truth; Palimpzest's own "
                    "per-operator record stats recorded alongside",
        "venv": ".venv-pz",
    }

    for qid in only:
        print(f"\n[{qid}] running...", flush=True)
        reset_stats()
        fn = QUERIES[qid]
        entry = fn(limit=limit) if qid.startswith("movie") else fn()
        out["queries"][qid] = entry
        with open(OUT, "w") as f:
            json.dump(out, f, indent=2, default=str)
        m = entry.get("measured")
        if m:
            print(f"[{qid}] stub_requests={m['stub_requests']} "
                  f"unknown={m['unknown_requests']} "
                  f"wall={entry.get('wall_seconds')}s", flush=True)
            for op, c in m["by_operator"].items():
                print(f"    {op}: requests={c['requests']} "
                      f"unique={c['unique_records']}", flush=True)
        else:
            print(f"[{qid}] total={entry.get('measured_calls_total')} "
                  f"by_membership={entry.get('measured_by_membership')} "
                  f"answer_match={entry.get('answer_match')}", flush=True)

    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
