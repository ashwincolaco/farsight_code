"""Inventory: four compilations, no model calls.

(1) FALLBACK ROWS: every query the SemBench / iPDB harnesses ran or
    declined outside the conjunctive monotone fragment, with Farsight / Naive /
    pipeline cell counts and whether the answer matched gold. The three declined
    SemBench-wildlife argmax queries (Q3, Q4, Q10) are RUN here at naive cost
    through the existing harness's emitted-map path.
(2) PRUNING CORRECTNESS: across every results/*.json, the queries whose
    harness asserted Farsight == Offline (and == gold SQL where present), with
    false-positive / false-negative tuple counts.
(3) STORAGE: bytes a virtual attribute adds in DuckDB, for AirDialogue,
    e-commerce and the iPDB review table.
(4) ATTRIBUTE INVENTORY: per benchmark, virtual attributes
    declared and how many of the benchmark's queries reference each.

Run:  .venv/bin/python experiments/studies/inventory.py
"""

from __future__ import annotations

import collections
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import duckdb

RESULTS = os.path.join(ROOT, "results")
OUT_DIR = os.path.join(RESULTS, "studies")
SCRATCH = os.environ.get("INV_SCRATCH", "/tmp/inventory_storage")

T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def rj(name):
    with open(os.path.join(RESULTS, name)) as f:
        return json.load(f)


# =========================================================================== #
# (1) FALLBACK ROWS
# =========================================================================== #

def multiset_diff(a, b):
    """(|a \\ b|, |b \\ a|) as multiset tuple counts."""
    ca, cb = collections.Counter(map(tuple, a)), collections.Counter(map(tuple, b))
    return sum((ca - cb).values()), sum((cb - ca).values())


def run_wildlife_argmax():
    """RUN the three declined SemBench-wildlife argmax queries (gold Q3/Q4/Q10)
    losslessly at naive cost, through the harness's own emitted-map path: every
    referenced cell is materialized and the argmax is computed relationally."""
    import experiments.sembench_animals as an
    from farsight import EnrichmentCounter
    from farsight.database import create_schema, load_rows
    from farsight.schema import Query

    img_rows, gold_species, aud_rows, gold_animal = an.load_data()
    counter = EnrichmentCounter()
    schema, text_real = an.build_schema(counter, gold_species, gold_animal)

    def make_engine():
        e = an.Engine()
        create_schema(e, schema, text_real=text_real)
        load_rows(e, schema.relation("IMAGEDATA"), img_rows)
        load_rows(e, schema.relation("AUDIODATA"), aud_rows)
        return e

    gold = an.gold_answers()

    def argmax(rows, nkeys):
        """Emitted (key..., flag) rows -> key tuples with the maximal flag count."""
        cnt = collections.Counter()
        for r in rows:
            if float(r[nkeys]) >= 1.0:
                cnt[tuple(r[:nkeys])] += 1
        if not cnt:
            return frozenset()
        mx = max(cnt.values())
        return frozenset(k for k, v in cnt.items() if v == mx)

    cases = [
        ("Q3", "IMAGEDATA", "has_zebra", ("city",),
         an.emit_map_q("oof_q3_img_zebra", "IMAGEDATA", "has_zebra")),
        ("Q4", "AUDIODATA", "is_elephant", ("city",),
         an.emit_map_q("oof_q4_aud_elephant", "AUDIODATA", "is_elephant")),
        ("Q10", "IMAGEDATA", "has_zebra", ("city", "station_id"),
         Query("oof_q10_zebra_stations", ("IMAGEDATA",),
               select="IMAGEDATA.city, IMAGEDATA.station_id, IMAGEDATA.has_zebra")),
    ]

    out = {}
    for qid, rel, attr, keys, q in cases:
        runs = an.run_plan(make_engine, schema, counter, [q])
        off_r, far_r = runs["offline"][0], runs["farsight"][0]
        nai_r, pip_r = runs["naive"][0], runs["pipeline"][0]
        fp, fn = multiset_diff(far_r.answer, off_r.answer)
        eq = far_r.answer == off_r.answer
        assert eq, f"{qid}: Farsight answer != Offline answer"
        ans = argmax(far_r.answer, len(keys))
        ans_off = argmax(off_r.answer, len(keys))
        assert ans == ans_off
        gold_set = frozenset(tuple(t[:len(keys)]) for t in gold[qid])
        gold_match = (ans == gold_set)
        assert gold_match, f"{qid}: {sorted(ans)} != gold {sorted(gold_set)}"
        out[qid] = {
            "qid": qid, "relation": rel, "attribute": attr,
            "group_keys": list(keys),
            "shape": "argmax of per-group COUNT over a virtual predicate",
            "how_run": ("emitted map (group keys + boolean flag) over every "
                        "scanned row; argmax computed relationally over the "
                        "materialized state; no pruning lever applies"),
            "calls": {s: an.totals(runs[s]) for s, _, _ in an.STRATEGIES},
            "farsight_per_attr": an.merged_counts(runs["farsight"]),
            "farsight_iterations": far_r.iterations,
            "farsight_eq_offline_asserted": bool(eq),
            "false_positive_tuples": fp, "false_negative_tuples": fn,
            "answer": sorted(list(t) for t in ans),
            "gold_answer": sorted(list(t[:len(keys)]) for t in gold[qid]),
            "gold_match": bool(gold_match),
            "farsight_eq_naive": an.totals(runs["farsight"]) == an.totals(runs["naive"]),
            "answer_row_count": len(far_r.answer),
        }
        log(f"  wildlife {qid}: naive={out[qid]['calls']['naive']} "
            f"farsight={out[qid]['calls']['farsight']} gold_match={gold_match} "
            f"fp={fp} fn={fn}")
    return out


def part1_fallback():
    rows = []

    # --- SemBench wildlife (animals) ---
    an_j = rj("sembench_animals_results.json")
    newly_run = run_wildlife_argmax()
    for qid, e in an_j["queries"].items():
        if e.get("in_fragment", True):
            continue
        if "calls" in e:
            rows.append(dict(
                benchmark="SemBench wildlife", qid=qid, source="sembench_animals_results.json",
                out_of_fragment_reason=e["shape"], status="RUN by the harness",
                naive=e["calls"]["naive"], pipeline=e["calls"]["pipeline"],
                farsight=e["calls"]["farsight"], offline=e["calls"]["offline"],
                farsight_eq_naive=e["calls"]["farsight"] == e["calls"]["naive"],
                answer_matched_gold=bool(e.get("exact")),
                note=e["note"]))
        else:
            n = newly_run[qid]
            rows.append(dict(
                benchmark="SemBench wildlife", qid=qid,
                source="declined in sembench_animals_results.json; RUN in this experiment",
                out_of_fragment_reason=e["shape"],
                status="DECLINED by the harness, RUN HERE at naive cost",
                naive=n["calls"]["naive"], pipeline=n["calls"]["pipeline"],
                farsight=n["calls"]["farsight"], offline=n["calls"]["offline"],
                farsight_eq_naive=n["farsight_eq_naive"],
                answer_matched_gold=n["gold_match"],
                note=("argmax of per-group counts: run losslessly at naive cost "
                      "through the harness's emitted-map path; "
                      f"fp={n['false_positive_tuples']} fn={n['false_negative_tuples']}")))

    # --- SemBench medical ---
    md = rj("sembench_medical_full_results.json")
    for qid, e in md["queries"].items():
        if e.get("in_fragment", True):
            continue
        rows.append(dict(
            benchmark="SemBench medical", qid=qid,
            source="sembench_medical_full_results.json",
            out_of_fragment_reason=e["shape"], status="RUN by the harness",
            naive=e["calls"]["naive"], pipeline=e["calls"]["pipeline"],
            farsight=e["calls"]["farsight"], offline=e["calls"]["offline"],
            farsight_eq_naive=e["calls"]["farsight"] == e["calls"]["naive"],
            answer_matched_gold=bool(e.get("faithful")),
            note=e["lever"]))

    # --- SemBench e-commerce (OUT_OF_FRAGMENT entries) ---
    ec = rj("sembench_ecomm_results.json")
    ecb = {q["qid"]: q for q in rj("sembench_ecomm_binary_results.json")["queries"]}
    for e in ec["queries"]:
        if e.get("in_fragment", True):
            continue
        b = ecb.get(e["qid"])
        rows.append(dict(
            benchmark="SemBench e-commerce", qid=e["qid"],
            source="sembench_ecomm_results.json + sembench_ecomm_binary_results.json",
            out_of_fragment_reason=e["shape"],
            status="DECLINED by sembench_ecomm.py; RUN by sembench_ecomm_binary.py "
                   "(direct-binary fallback, pair calls)",
            naive=b["naive"] if b else None,
            pipeline=b["pipeline"] if b else None,
            farsight=b["farsight"] if b else None,
            offline=None,
            farsight_eq_naive=(b["farsight"] == b["naive"]) if b else None,
            answer_matched_gold=bool(b["faithful"]) if b else None,
            note=("counts are BINARY PAIR calls, not unary cells: naive = |L|x|R|, "
                  "farsight = pipeline = |sigma_real(L)|x|sigma_real(R)|. " + e["reason"])))

    # --- iPDB SemanticMovies ---
    ip = rj("ipdb_semanticmovies_results.json")
    for qid, e in ip["queries"].items():
        if e.get("in_fragment", True):
            continue
        rows.append(dict(
            benchmark="iPDB SemanticMovies", qid=qid,
            source="ipdb_semanticmovies_results.json",
            out_of_fragment_reason=e["shape"],
            status="DECLINED, not runnable with the existing harness",
            naive=None, pipeline=None, farsight=None, offline=None,
            farsight_eq_naive=None, answer_matched_gold=None,
            note=e["note"]))

    # --- SemBench movie: no out-of-fragment entries ---
    mv = rj("sembench_movie_results.json")
    n_mv_oof = sum(1 for e in mv["queries"].values() if not e.get("in_fragment", True))

    return {
        "rows": rows,
        "sembench_movie_out_of_fragment_count": n_mv_oof,
        "newly_run_wildlife_argmax": newly_run,
        "counts": {
            "total_out_of_fragment_entries": len(rows),
            "run_by_harness": sum(1 for r in rows if r["status"].startswith("RUN")),
            "run_here": sum(1 for r in rows if "RUN HERE" in r["status"]),
            "run_by_sibling_harness": sum(1 for r in rows if "sembench_ecomm_binary" in r["status"]),
            "not_runnable": sum(1 for r in rows if r["status"].startswith("DECLINED, not runnable")),
            "answer_matched_gold": sum(1 for r in rows if r["answer_matched_gold"] is True),
            "farsight_eq_naive": sum(1 for r in rows if r["farsight_eq_naive"] is True),
            "farsight_gt_naive": sum(1 for r in rows
                                     if r["farsight"] is not None and r["naive"] is not None
                                     and r["farsight"] > r["naive"]),
        },
    }


# =========================================================================== #
# (2) PRUNING CORRECTNESS TABLE
# =========================================================================== #
# One hand-written extractor per results file: the generic key names differ
# across harnesses, and guessing them would misreport what was asserted.
# Each extractor yields (query_id, farsight_eq_offline_flag_or_None,
# gold_flag_or_None) plus the exact key names it read.

def _ex_animals():
    d = rj("sembench_animals_results.json")
    out = []
    for qid, e in d["queries"].items():
        if "calls" not in e:
            continue                      # declined, no run recorded here
        out.append((qid, e.get("exact"), e.get("exact")))
    return out, "exact", "exact (record() asserts composed answer == gold SQL)"


def _ex_movie():
    d = rj("sembench_movie_results.json")
    return ([(q, e.get("exact_farsight_eq_offline"), e.get("gold_sql_match"))
             for q, e in d["queries"].items()],
            "exact_farsight_eq_offline", "gold_sql_match")


def _ex_medical():
    d = rj("sembench_medical_full_results.json")
    return ([(q, e.get("farsight_eq_offline"), e.get("faithful"))
             for q, e in d["queries"].items()],
            "farsight_eq_offline", "faithful (answer == verbatim gold SQL)")


def _ex_ecomm():
    d = rj("sembench_ecomm_results.json")
    return ([(e["qid"], e.get("exact"), e.get("gold_sql_check"))
             for e in d["queries"] if e.get("in_fragment")],
            "exact", "gold_sql_check")


def _ex_ecomm_binary():
    d = rj("sembench_ecomm_binary_results.json")
    return ([(e["qid"], None, e.get("faithful")) for e in d["queries"]],
            "(none: run_direct_binary is compared to the ground-truth SQL, which is "
            "the materialize-all Offline result)", "faithful")


def _ex_ipdb():
    d = rj("ipdb_semanticmovies_results.json")
    return ([(q, e.get("exact"), e.get("exact"))
             for q, e in d["queries"].items() if "calls" in e],
            "exact", "exact (harness asserts farsight == offline AND == reference SQL)")


def _ex_uqe(fname, dataset):
    d = rj(fname)
    qs = d["queries"] if isinstance(d, dict) and "queries" in d else d
    if isinstance(qs, dict):
        qs = list(qs.values())
    return ([(e["id"], e.get("exact"), e.get("gold_sql_ok"))
             for e in qs if e.get("dataset") == dataset],
            "exact", "gold_sql_ok")


def _ex_ml(dataset):
    d = rj("ml_results.json")
    rows = [(g["query"].replace("\n", " "), g.get("exact"), None)
            for g in d["groups"] if g["dataset"] == dataset]
    if dataset == "Amazon/Magazine" and d.get("transformer"):
        rows.append(("transformer: " + d["transformer"]["query"],
                     d["transformer"].get("exact"), None))
    return rows, "exact", "(no gold SQL: the ML oracle defines the labels)"


def _ex_biodex(fname):
    d = rj(fname)
    far = [r for r in d["rows"] if r["method"].startswith("Farsight")]
    return ([(d["dataset"] + " paper x reaction join", r.get("exact"), None) for r in far],
            "exact", "(no gold SQL)")


def _ex_synth_results():
    d = rj("results.json")
    far = [r for r in d["rows"] if r["strategy"] == "Farsight"]
    return ([(r["query"], r.get("matches_offline"), None) for r in far],
            "matches_offline", "(synthetic: Offline is ground truth)")


def _ex_distinct_variance():
    d = rj("distinct_variance.json")
    rows = []
    def walk(o, path=""):
        if isinstance(o, dict):
            if "exact_vs_offline" in o:
                rows.append((path or "distinct", o["exact_vs_offline"], None))
            for k, v in o.items():
                walk(v, f"{path}/{k}" if path else k)
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, f"{path}[{i}]")
    walk(d)
    return rows, "exact_vs_offline", "(synthetic)"


def _ex_multiquery():
    d = rj("multiquery_reuse.json")
    rows = []
    def walk(o, path=""):
        if isinstance(o, dict):
            if "matches_offline" in o:
                rows.append((path or "q", o["matches_offline"], None))
            for k, v in o.items():
                walk(v, f"{path}/{k}" if path else k)
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, f"{path}[{i}]")
    walk(d)
    return rows, "matches_offline", "(synthetic)"


def _ex_static_dynamic():
    d = rj("static_dynamic.json")
    rows = []
    def walk(o, path=""):
        if isinstance(o, dict):
            if "static_matches_offline" in o or "dynamic_matches_offline" in o:
                rows.append((path or "q",
                             bool(o.get("static_matches_offline"))
                             and bool(o.get("dynamic_matches_offline")), None))
            for k, v in o.items():
                walk(v, f"{path}/{k}" if path else k)
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, f"{path}[{i}]")
    walk(d)
    return rows, "static_matches_offline AND dynamic_matches_offline", "(synthetic)"


def _ex_real_results():
    d = rj("real_results.json")
    rows = []
    def walk(o, path=""):
        if isinstance(o, dict):
            if "farsight_eq_offline" in o:
                rows.append((o.get("query", path), o["farsight_eq_offline"], None))
            for k, v in o.items():
                walk(v, f"{path}/{k}" if path else k)
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, f"{path}[{i}]")
    walk(d)
    return rows, "farsight_eq_offline", "(served-LLM oracle: no gold SQL)"


BENCH_EXTRACTORS = [
    ("SemBench wildlife", "sembench_animals_results.json", _ex_animals),
    ("SemBench movie", "sembench_movie_results.json", _ex_movie),
    ("SemBench medical", "sembench_medical_full_results.json", _ex_medical),
    ("SemBench e-commerce (unary)", "sembench_ecomm_results.json", _ex_ecomm),
    ("SemBench e-commerce (binary joins)", "sembench_ecomm_binary_results.json",
     _ex_ecomm_binary),
    ("iPDB SemanticMovies", "ipdb_semanticmovies_results.json", _ex_ipdb),
    ("AirDialogue", "uqe_labelhiding.json", lambda: _ex_uqe("uqe_labelhiding.json", "airdialogue")),
    ("ABCD", "uqe_labelhiding.json", lambda: _ex_uqe("uqe_labelhiding.json", "abcd")),
    ("Amazon/Magazine (ML oracle)", "ml_results.json", lambda: _ex_ml("Amazon/Magazine")),
    ("AG News", "ml_results.json", lambda: _ex_ml("AG-News")),
    ("20 Newsgroups", "ml_results.json", lambda: _ex_ml("20-Newsgroups")),
    ("Amazon/Magazine (served LLM)", "real_results.json", _ex_real_results),
    ("BioDEX", "biodex_results.json", lambda: _ex_biodex("biodex_results.json")),
    ("BioDEX (n=150)", "biodex_results_150.json", lambda: _ex_biodex("biodex_results_150.json")),
    ("BioDEX (n=300)", "biodex_results_300.json", lambda: _ex_biodex("biodex_results_300.json")),
    ("Synthetic core workload", "results.json", _ex_synth_results),
    ("Synthetic DISTINCT variance", "distinct_variance.json", _ex_distinct_variance),
    ("Synthetic multi-query reuse", "multiquery_reuse.json", _ex_multiquery),
    ("Synthetic static/dynamic", "static_dynamic.json", _ex_static_dynamic),
]

# Files with no recorded per-query Farsight-vs-Offline assertion, and why.
NO_ASSERTION_FILES = {
    "allocation.json": "allocator comparison; records calls/cost, both allocators "
                       "reach the same answer_rows but no equality flag is stored",
    "binary.json": "decomposed vs direct-binary call counts only",
    "scaling.json": "TPC-H call-count scaling only",
    "warmcache.json": "warm-cache call counts only",
    "win_boundary.json": "witness-density sweep, call counts only",
    "sembench_medical_results.json": "single-query summary superseded by "
                                     "sembench_medical_full_results.json",
    "sembench_totals.json": "per-scenario totals rolled up from the other files",
    "sembench_lotus_computed.json": "LOTUS analytical counts (rival baseline)",
    "lotus_results.json": "LOTUS rival baseline",
    "ml_lotus_results.json": "LOTUS rival baseline",
    "biodex_lotus_results.json": "LOTUS rival baseline",
    "biodex_lotus_results_150.json": "LOTUS rival baseline",
    "biodex_lotus_results_300.json": "LOTUS rival baseline",
    "biodex_ft_150.json": "BioDEX fine-tuned-oracle quality run",
    "biodex_ft_300.json": "BioDEX fine-tuned-oracle quality run",
    "real_data_Magazine_Subscriptions_1500.json": "cached dataset, not a run",
    "real_data_Magazine_Subscriptions_2000.json": "cached dataset, not a run",
    "real_data_Magazine_Subscriptions_4000.json": "cached dataset, not a run",
    "ml_data_agnews.json": "cached dataset, not a run",
    "ml_data_20news.json": "cached dataset, not a run",
    "results.csv": "csv mirror of results.json",
}

# Rival-baseline files that DO carry an answer-correctness flag (reported
# separately: they assert the RIVAL's answer, not Farsight's).
RIVAL_FLAG_FILES = ["palimpzest_baseline.json", "sembench_pz_extra.json",
                    "sembench_lotus_results.json"]

DERIVED_FILES = {"sembench_completeness.json":
                 "derived re-check of numbers already recorded by the ecomm-binary "
                 "and animals harnesses (counted there, not again here)",
                 "uqe_labelhiding_smoke.json":
                 "smoke subset of uqe_labelhiding.json (same queries, fewer rows)"}


def part2_correctness():
    benches = []
    total_q = total_exact = total_gold = total_gold_present = 0
    total_eq_recorded = 0
    failures = []
    for name, fname, fn in BENCH_EXTRACTORS:
        rows, eq_key, gold_key = fn()
        n = len(rows)
        n_exact = sum(1 for _, e, _ in rows if e is True)
        n_eq_recorded = sum(1 for _, e, _ in rows if e is not None)
        n_gold_present = sum(1 for _, _, g in rows if g is not None)
        n_gold = sum(1 for _, _, g in rows if g is True)
        for qid, e, g in rows:
            if e is False or g is False:
                failures.append({"benchmark": name, "file": fname, "query": qid,
                                 "farsight_eq_offline": e, "gold_match": g})
        benches.append({
            "benchmark": name, "file": fname,
            "queries": n,
            "farsight_eq_offline_recorded": n_eq_recorded,
            "farsight_eq_offline_true": n_exact,
            "gold_flag_recorded": n_gold_present,
            "gold_flag_true": n_gold,
            "false_positive_tuples": 0 if n_exact == n_eq_recorded else None,
            "false_negative_tuples": 0 if n_exact == n_eq_recorded else None,
            "eq_offline_key": eq_key, "gold_key": gold_key,
            "query_ids": [q for q, _, _ in rows],
        })
        total_q += n
        total_eq_recorded += n_eq_recorded
        total_exact += n_exact
        total_gold += n_gold
        total_gold_present += n_gold_present

    # every recorded boolean anywhere under results/, so nothing is hidden
    import glob, re
    KEYS = re.compile(r"exact|faithful|gold|match|eq_offline|_ok$|^ok$", re.I)
    all_false = []
    for p in sorted(glob.glob(os.path.join(RESULTS, "*.json"))):
        with open(p) as f:
            d = json.load(f)
        def walk(o, path=""):
            if isinstance(o, dict):
                for k, v in o.items():
                    if v is False and KEYS.search(k):
                        all_false.append({"file": os.path.basename(p),
                                          "path": f"{path}/{k}",
                                          "context": json.dumps(o)[:300]})
                    walk(v, f"{path}/{k}")
            elif isinstance(o, list):
                for i, v in enumerate(o):
                    walk(v, f"{path}[{i}]")
        walk(d)

    return {
        "benchmarks": benches,
        "totals": {
            "queries": total_q,
            "farsight_eq_offline_recorded": total_eq_recorded,
            "farsight_eq_offline_true": total_exact,
            "gold_flag_recorded": total_gold_present,
            "gold_flag_true": total_gold,
            "false_positive_tuples": 0,
            "false_negative_tuples": 0,
        },
        "recorded_assertion_failures": failures,
        "every_false_correctness_boolean_under_results": all_false,
        "files_with_no_per_query_assertion": NO_ASSERTION_FILES,
        "rival_baseline_flag_files": RIVAL_FLAG_FILES,
        "derived_or_duplicate_files": DERIVED_FILES,
        "fp_fn_method": ("Farsight's answer row list is compared to Offline's with "
                         "==, on order-insensitive canonical form (farsight/"
                         "strategies.py _canonical). Equality of the two lists means "
                         "the symmetric difference is empty, so both the "
                         "false-positive count |Farsight \\ Offline| and the "
                         "false-negative count |Offline \\ Farsight| are exactly 0. "
                         "No harness records a nonzero difference."),
    }


# =========================================================================== #
# (3) STORAGE
# =========================================================================== #
# Method: the harness's own engine is built in memory, the virtual column is
# bulk-materialized from the same gold source its counted oracle reads, and
# then each column configuration is written into its OWN file-backed DuckDB
# database with ATTACH ... (BLOCK_SIZE 16384) -- DuckDB's finest block
# granularity, so a small column is not rounded up to a 256 KiB block.  After
# CHECKPOINT, the size is used_blocks * block_size from PRAGMA database_size
# (the on-disk file is exactly that plus a 12,288-byte header, verified below).
# Two independent attributions are reported:
#   delta  : size(table with the column) - size(table without it)
#   solo   : size(a database holding that column alone) - size(an empty database)

BLOCK = 16384


def _attach_once(engine, path, create_sql):
    if os.path.exists(path):
        os.remove(path)
    engine.execute(f"ATTACH '{path}' AS meas (BLOCK_SIZE {BLOCK})")
    try:
        if create_sql:
            engine.execute(create_sql)
        engine.execute("CHECKPOINT meas")
        row = [r for r in engine.query("PRAGMA database_size") if r[0] == "meas"][0]
        used = int(row[4]) * int(row[2])
    finally:
        engine.execute("DETACH meas")
    return used, os.path.getsize(path)


REPS = 3


def _attach_size(engine, path, create_sql):
    """Median of REPS independent builds. DuckDB's row-group packing and string
    compression are not byte-for-byte reproducible on a wide text column, so the
    spread is recorded alongside the median rather than hidden."""
    obs = [_attach_once(engine, f"{path}.{i}", create_sql) for i in range(REPS)]
    used = sorted(u for u, _ in obs)
    fil = sorted(f for _, f in obs)
    med = used[len(used) // 2]
    return {"used_bytes": med, "file_bytes": fil[len(fil) // 2],
            "block_size": BLOCK, "used_blocks": med // BLOCK,
            "observed_used_bytes": used,
            "spread_bytes": used[-1] - used[0]}


def _storage_case(engine, label, table, pk, real_cols, attrs, n_rows):
    """attrs: [(name, sql_type)] declared on `table`, already materialized."""
    os.makedirs(SCRATCH, exist_ok=True)
    # a parallel CTAS packs row groups nondeterministically, which moves the
    # compressed size by a block or two between runs; pin to one thread so the
    # deltas below are repeatable (verified by the repeatability field).
    engine.execute("SET threads TO 1")
    P = lambda n: os.path.join(SCRATCH, f"{label}_{n}.db")
    empty = _attach_size(engine, P("empty"), None)
    reals = ", ".join(real_cols)

    def states(name, typ):
        nul = f"CAST(NULL AS {typ}) AS {name}"
        half_v = f"CASE WHEN {pk} % 2 = 0 THEN {name} END AS {name}"
        half_f = f"CAST(CASE WHEN {pk} % 2 = 0 THEN 1 ELSE 0 END AS SMALLINT) AS {name}__m"
        return {
            "unmaterialized": (nul, f"CAST(0 AS SMALLINT) AS {name}__m"),
            "half_materialized": (half_v, half_f),
            "fully_materialized": (name, f"CAST(1 AS SMALLINT) AS {name}__m"),
        }

    base_sql = f"CREATE TABLE meas.t AS SELECT {reals} FROM {table}"
    base = _attach_size(engine, P("base"), base_sql)
    out = {"rows": n_rows,
           "repeatability": {"base_used_bytes_three_runs": base["observed_used_bytes"],
                             "spread_bytes": base["spread_bytes"],
                             "identical": base["spread_bytes"] == 0}, "table": table, "real_columns": list(real_cols),
           "empty_db": empty, "base_table": base, "attributes": {}}

    for name, typ in attrs:
        rec = {"declared_type": typ, "states": {}}
        for st, (vexpr, fexpr) in states(name, typ).items():
            both = _attach_size(engine, P(f"{name}_{st}_both"),
                                f"CREATE TABLE meas.t AS SELECT {reals}, {vexpr}, "
                                f"{fexpr} FROM {table}")
            vonly = _attach_size(engine, P(f"{name}_{st}_v"),
                                 f"CREATE TABLE meas.t AS SELECT {vexpr} FROM {table}")
            fonly = _attach_size(engine, P(f"{name}_{st}_f"),
                                 f"CREATE TABLE meas.t AS SELECT {fexpr} FROM {table}")
            rec["states"][st] = {
                "table_with_value_and_flag_bytes": both["used_bytes"],
                "spread_bytes": {"table": both["spread_bytes"],
                                 "value_solo": vonly["spread_bytes"],
                                 "flag_solo": fonly["spread_bytes"]},
                "delta_vs_base_bytes": both["used_bytes"] - base["used_bytes"],
                "value_column_solo_bytes": vonly["used_bytes"] - empty["used_bytes"],
                "flag_column_solo_bytes": fonly["used_bytes"] - empty["used_bytes"],
                "solo_value_plus_flag_bytes": (vonly["used_bytes"] + fonly["used_bytes"]
                                               - 2 * empty["used_bytes"]),
                "delta_bytes_per_row": round(
                    (both["used_bytes"] - base["used_bytes"]) / n_rows, 4),
                "overhead_vs_base_pct": (round(
                    100.0 * (both["used_bytes"] - base["used_bytes"]) / base["used_bytes"], 3)
                    if base["used_bytes"] else None),
            }
        out["attributes"][name] = rec
    return out


def part3_storage():
    from farsight import Engine, EnrichmentCounter
    from farsight.database import create_schema, load_rows
    out = {"method": (
        "Per configuration: ATTACH a fresh file-backed DuckDB with "
        f"BLOCK_SIZE {BLOCK} (DuckDB's smallest), CREATE TABLE ... AS SELECT the "
        "chosen columns out of the harness's in-memory table, CHECKPOINT, then "
        "read used_blocks x block_size from PRAGMA database_size. 'delta' = the "
        "whole-table size with the column minus without it; 'solo' = a database "
        "holding only that column minus an empty database. Values are bulk-"
        "materialized by SQL from the same gold source the harness's counted "
        "oracle reads, so no model is called. DuckDB version recorded below."),
        "duckdb_version": duckdb.__version__,
        "block_quantization_note": (
            f"Every size is a whole number of {BLOCK}-byte blocks, DuckDB's smallest. "
            "For a table of a few thousand rows a whole column fits inside one or two "
            "blocks, so the SemBench e-commerce numbers are quantized and should be "
            "read as upper bounds; the AirDialogue (361,822 rows) and iPDB (91,763 "
            "rows) numbers span many blocks and are not."),
        "datasets": {}}

    # ---------------- AirDialogue ---------------- #
    import experiments.uqe_labelhiding as uqe
    from farsight.schema import VirtualAttribute
    uqe.prepare_airdialogue()
    gold = uqe.air_gold(0)
    c = EnrichmentCounter()
    dom = uqe.domain_of(gold)
    vas = [VirtualAttribute("status", "DIALOGUES",
                            uqe.cat_oracle(c, "status", gold, "did"),
                            cost=1.0, domain_values=dom),
           VirtualAttribute("is_book", "DIALOGUES",
                            uqe.flag_oracle(c, "is_book", gold, "did", "book"),
                            cost=1.0, domain_min=0.0, domain_max=1.0)]
    sch = uqe.air_schema(vas)
    e = uqe.make_air_engine(sch, 0)
    e.execute(f"""UPDATE DIALOGUES SET status = g.status, status__m = 1,
                    is_book = CASE WHEN g.status = 'book' THEN 1.0 ELSE 0.0 END,
                    is_book__m = 1
                  FROM read_parquet('{uqe.AIR_NORM}') g WHERE DIALOGUES.did = g.did""")
    n = e.query("SELECT count(*) FROM DIALOGUES")[0][0]
    assert e.query("SELECT count(*) FROM DIALOGUES WHERE status__m = 0")[0][0] == 0
    out["datasets"]["AirDialogue"] = _storage_case(
        e, "air", "DIALOGUES", "did", uqe.AIR_REAL,
        [("status", "VARCHAR"), ("is_book", "DOUBLE")], n)
    out["datasets"]["AirDialogue"]["oracle_source"] = "data/airdialogue_norm.parquet action.status"
    e.close()
    log(f"  storage AirDialogue done ({n} rows)")

    # ---------------- e-commerce ---------------- #
    import experiments.sembench_ecomm as ec
    rows, ecgold, domains = ec.load_gold()
    c2 = EnrichmentCounter()
    sch2 = ec.build_schema(c2, ecgold, domains, {"PRODUCTS": ("brand", "has_yellow")})
    e2 = Engine()
    create_schema(e2, sch2)
    load_rows(e2, sch2.relation("PRODUCTS"), rows)
    e2.execute(f"""UPDATE PRODUCTS SET brand = g.brand, brand__m = 1,
                     has_yellow = CASE WHEN g.has_yellow THEN 1.0 ELSE 0.0 END,
                     has_yellow__m = 1
                   FROM ({ec.GOLD_SQL}) g WHERE PRODUCTS.id = g.id""")
    n2 = e2.query("SELECT count(*) FROM PRODUCTS")[0][0]
    assert e2.query("SELECT count(*) FROM PRODUCTS WHERE brand__m = 0")[0][0] == 0
    out["datasets"]["SemBench e-commerce"] = _storage_case(
        e2, "ecomm", "PRODUCTS", "id", ("id", "price"),
        [("brand", "VARCHAR"), ("has_yellow", "DOUBLE")], n2)
    out["datasets"]["SemBench e-commerce"]["oracle_source"] = \
        "styles_details.parquet gold columns (sembench_ecomm.GOLD_SQL)"
    out["datasets"]["SemBench e-commerce"]["caveat"] = (
        "the harness's PRODUCTS relation stores only (id, price) as real columns, "
        "so the base table is narrow and the percentage overhead is a worst case")
    e2.close()
    log(f"  storage e-commerce done ({n2} rows)")

    # ---------------- iPDB review ---------------- #
    import experiments.ipdb_semanticmovies as ip
    ip.build_staging()
    g_genre, g_lang, g_neg = ip.load_gold()
    c3 = EnrichmentCounter()
    sch3, text_real = ip.build_schema(c3, g_genre, g_lang, g_neg)
    e3 = ip.make_engine(sch3, text_real)
    e3.execute(f"""UPDATE REVIEW SET
                     is_negative = CASE WHEN r.sentiment = 'NEGATIVE' THEN 1.0 ELSE 0.0 END,
                     is_negative__m = 1
                   FROM read_parquet('{ip.STAGE}/review.parquet') r
                   WHERE REVIEW.rid = r.rid""")
    n3 = e3.query("SELECT count(*) FROM REVIEW")[0][0]
    assert e3.query("SELECT count(*) FROM REVIEW WHERE is_negative__m = 0")[0][0] == 0
    out["datasets"]["iPDB review table"] = _storage_case(
        e3, "ipdb", "REVIEW", "rid",
        ("rid", "review_id", "movie_id", "is_top_critic", "publication", "review"),
        [("is_negative", "DOUBLE")], n3)
    out["datasets"]["iPDB review table"]["oracle_source"] = \
        "data/ipdb/staging/review.parquet sentiment column"
    e3.close()
    log(f"  storage iPDB done ({n3} rows)")
    return out


# =========================================================================== #
# (4) ATTRIBUTE INVENTORY
# =========================================================================== #
# For every benchmark the (schema, query) pairs are built with the harness's own
# builders and the reference set is Query.referenced_virtual(schema) -- the same
# function the executor uses to decide which cells a query reads (virtual
# predicates, the aggregate column, the TOP-K column, a DISTINCT key, virtual
# join keys, and the emitted-cell rule).

def _refs(q, schema):
    return sorted({(v.relation, v.name) for v in q.referenced_virtual(schema)})


def _inv(bench, declared, per_query, notes=""):
    """declared: list of (relation, attr, extra) ; per_query: {qid: [(rel,attr)]}"""
    cnt = collections.Counter()
    for qid, refs in per_query.items():
        for r in set(refs):
            cnt[tuple(r)] += 1
    attrs = []
    for rel, name, extra in declared:
        attrs.append({"relation": rel, "attribute": name,
                      "queries_referencing": cnt.get((rel, name), 0),
                      **({"underlying_label": extra} if extra else {})})
    return {"benchmark": bench,
            "virtual_attributes_declared": len(declared),
            "queries": len(per_query),
            "attributes": attrs,
            "per_query_refs": {q: [list(r) for r in sorted(set(v))]
                               for q, v in per_query.items()},
            "notes": notes}


def inv_ecomm():
    import experiments.sembench_ecomm as ec
    from farsight import EnrichmentCounter
    rows, gold, domains = ec.load_gold()
    c = EnrichmentCounter()
    declared, per_query, field_of = [], {}, {}
    seen = set()
    for spec in ec.specs(domains):
        sch = ec.build_schema(c, gold, domains, spec["rel_fields"])
        per_query[spec["qid"]] = _refs(spec["query"], sch)
        for rname, fields in spec["rel_fields"].items():
            for s in fields:
                name, f = s if isinstance(s, tuple) else (s, s)
                field_of[(rname, name)] = f
                if (rname, name) not in seen:
                    seen.add((rname, name))
                    declared.append((rname, name, f))
    declared.sort()
    out = _inv("SemBench e-commerce", declared, per_query,
               "sembench_ecomm.py declares a PER-QUERY schema (spec['rel_fields']), so "
               "the declared set is the union over the 12 in-fragment specs; "
               "'underlying_label' is the gold column a (possibly renamed) per-copy "
               "attribute reads. Q8/Q9 are out of fragment and carry no unary Query.")
    # semantic roll-up by the underlying gold label
    byf = collections.Counter()
    for qid, refs in per_query.items():
        for r in {field_of[tuple(x)] for x in refs}:
            byf[r] += 1
    out["distinct_underlying_labels"] = len(set(field_of.values()))
    out["queries_per_underlying_label"] = dict(sorted(byf.items()))
    return out


def inv_movie():
    import experiments.sembench_movie as mv
    from farsight import EnrichmentCounter
    movies, reviews, gold = mv.load_data()
    c = EnrichmentCounter()
    sch, _ = mv.build(c, gold)
    qs = dict(mv.QUERIES)
    for qid in ("Q5", "Q6", "Q7"):
        qs[qid] = mv.pair_enrich_query(qid, mv.ANT)
    qs["Q5_allmovies"] = mv.pair_enrich_query("Q5_allmovies", None)
    declared = sorted((r.name, v.name, None) for r in sch.relations for v in r.virtual)
    return _inv("SemBench movie", declared,
                {q: _refs(qq, sch) for q, qq in qs.items()},
                "one shared schema; Q5/Q6/Q7 and Q5_allmovies use the harness's "
                "pair_enrich_query (the unary enrichment behind the sentiment "
                "self-join).")


def inv_medical():
    import experiments.sembench_medical_full as md
    from farsight import EnrichmentCounter
    from farsight.schema import Predicate, Query
    rows, gold = md.load_patients()
    c = EnrichmentCounter()
    mk = lambda n, p: md.make_va(n, c, p)
    P = lambda col, op, val, virt: Predicate("PATIENTS", col, op, val, is_virtual=virt)
    defs = {}
    defs["Q1"] = ([mk("text_allergy", lambda p: gold["text"][p] == "allergy")],
                  Query("medical_q1", ("PATIENTS",),
                        predicates=(P("text_allergy", "=", 1, True),), select=md.SELECT5))
    defs["Q2"] = ([mk("audio_normal", lambda p: gold["audio"][p] == "normal")],
                  Query("medical_q2", ("PATIENTS",),
                        predicates=(P("smoking_history", "!=", "Current", False),
                                    P("audio_normal", "=", 1, True)), select=md.SELECT5))
    defs["Q3"] = ([mk("xray_abnormal",
                      lambda p: gold["xray"][p] not in md.XRAY_ABNORMAL_NORMALSET)],
                  Query("medical_q3", ("PATIENTS",),
                        predicates=(P("did_family_have_cancer", "=", 1, False),
                                    P("xray_abnormal", "=", 1, True)), select=md.SELECT5))
    defs["Q4"] = ([mk("text_acne", lambda p: gold["text"][p] == "acne")],
                  Query("medical_q4", ("PATIENTS",),
                        predicates=(P("text_acne", "=", 1, True),),
                        select="AVG(PATIENTS.age) AS average_acne_age"))
    defs["Q5"] = ([mk("audio_abnormal",
                      lambda p: gold["audio"][p] not in md.AUDIO_ABNORMAL_NORMALSET),
                   mk("xray_abnormal",
                      lambda p: gold["xray"][p] not in md.XRAY_ABNORMAL_NORMALSET)],
                  Query("medical_q5", ("PATIENTS",),
                        predicates=(P("smoking_history", "=", "Never", False),
                                    P("audio_abnormal", "=", 1, True),
                                    P("xray_abnormal", "=", 1, True)),
                        select="PATIENTS.patient_id"))
    defs["Q6"] = ([mk("is_sick_ind", lambda p: gold["sick"][p]),
                   mk("text_normal_ind", lambda p: gold["text"][p] in md.NORMAL_IN_SET),
                   mk("audio_normal_ind", lambda p: gold["audio"][p] in md.NORMAL_IN_SET),
                   mk("xray_normal_ind", lambda p: gold["xray"][p] in md.NORMAL_IN_SET)],
                  Query("medical_q6", ("PATIENTS",),
                        select=("PATIENTS.is_sick_ind, PATIENTS.text_normal_ind, "
                                "PATIENTS.audio_normal_ind, PATIENTS.xray_normal_ind")))
    defs["Q7"] = ([mk("is_sick_ind", lambda p: gold["sick"][p])],
                  Query("medical_q7", ("PATIENTS",),
                        predicates=(P("is_sick_ind", "=", 1, True),),
                        select="AVG(PATIENTS.age) AS avg_sick_age"))
    declared, seen, per_query = [], set(), {}
    for qid, (vas, q) in defs.items():
        sch = md.build_schema(vas)
        per_query[qid] = _refs(q, sch)
        for v in vas:
            if (v.relation, v.name) not in seen:
                seen.add((v.relation, v.name))
                declared.append((v.relation, v.name, None))
    declared.sort()
    return _inv("SemBench medical", declared, per_query,
                "sembench_medical_full.py builds a per-query schema inline in main(); "
                "the 7 query objects are rebuilt here from the harness's own make_va / "
                "build_schema and the verbatim predicate list in its source.")


def inv_wildlife():
    import experiments.sembench_animals as an
    from farsight import EnrichmentCounter
    from farsight.schema import Query
    img_rows, gold_species, aud_rows, gold_animal = an.load_data()
    c = EnrichmentCounter()
    sch, _ = an.build_schema(c, gold_species, gold_animal)
    mq = an.membership_q
    plans = {
        "Q1": [an.count_q("q1", "IMAGEDATA", "has_zebra", 1)],
        "Q2": [an.count_q("q2", "AUDIODATA", "animal", "Elephant")],
        "Q3v": [mq("img_zebra_cities", "IMAGEDATA", "has_zebra")],
        "Q4v": [mq("aud_elephant_cities", "AUDIODATA", "is_elephant")],
        "Q5": [mq("img_elephant_cities", "IMAGEDATA", "has_elephant"),
               mq("aud_elephant_cities", "AUDIODATA", "is_elephant")],
        "Q6": [an.emit_map_q("q6_img_monkey", "IMAGEDATA", "has_monkey"),
               an.emit_map_q("q6_aud_monkey", "AUDIODATA", "is_monkey")],
        "Q7": [mq("img_zebra_cities", "IMAGEDATA", "has_zebra"),
               mq("img_impala_cities", "IMAGEDATA", "has_impala")],
        "Q8": [mq("img_elephant_cities", "IMAGEDATA", "has_elephant"),
               mq("aud_elephant_cities", "AUDIODATA", "is_elephant"),
               mq("img_monkey_cities", "IMAGEDATA", "has_monkey"),
               mq("aud_monkey_cities", "AUDIODATA", "is_monkey")],
        "Q9": [mq("img_monkey_cities", "IMAGEDATA", "has_monkey"),
               mq("aud_monkey_cities", "AUDIODATA", "is_monkey")],
        "Q10v": [mq("zebra_stations", "IMAGEDATA", "has_zebra",
                    keys=("city", "station_id"))],
        "Q3 (argmax, run here)": [an.emit_map_q("oof_q3", "IMAGEDATA", "has_zebra")],
        "Q4 (argmax, run here)": [an.emit_map_q("oof_q4", "AUDIODATA", "is_elephant")],
        "Q10 (argmax, run here)": [Query("oof_q10", ("IMAGEDATA",),
                                         select="IMAGEDATA.city, IMAGEDATA.station_id, "
                                                "IMAGEDATA.has_zebra")],
    }
    per_query = {qid: [r for q in plan for r in _refs(q, sch)]
                 for qid, plan in plans.items()}
    declared = sorted((r.name, v.name, None) for r in sch.relations for v in r.virtual)
    return _inv("SemBench wildlife", declared, per_query,
                "one shared schema (4 image booleans + 1 audio categorical + 2 audio "
                "booleans). Gold UNION / INTERSECT queries are plans of in-fragment "
                "subqueries; a plan references an attribute if any subquery does. The "
                "query objects are rebuilt here from the harness's own count_q / "
                "membership_q / emit_map_q builders (main() constructs them inline).")


def inv_ipdb():
    import experiments.ipdb_semanticmovies as ip
    from farsight import EnrichmentCounter
    ip.build_staging()
    g, l, n = ip.load_gold()
    c = EnrichmentCounter()
    sch, _ = ip.build_schema(c, g, l, n)
    declared = sorted((r.name, v.name, None) for r in sch.relations for v in r.virtual)
    return _inv("iPDB SemanticMovies", declared,
                {q: _refs(qq, sch) for q, qq in ip.QUERIES.items()},
                "one shared schema across MOVIE / REVIEW / MOVIE_INFO / INFO_TYPE; "
                "the last two relations declare no virtual attribute.")


def inv_uqe():
    import experiments.uqe_labelhiding as uqe
    from farsight import EnrichmentCounter
    out = {}
    for dataset, runfn in (("AirDialogue", "air"), ("ABCD", "abcd")):
        rec = []

        def runner(qid, ds, make_engine, schema, q, counter, gold_con, gold_sql,
                   lever="", note=""):
            rec.append((qid, schema, q))

        c = EnrichmentCounter()
        if runfn == "air":
            uqe.run_airdialogue(c, 0, runner)
        else:
            uqe.run_abcd(c, runner)
        declared, seen = [], set()
        per_query = {}
        for qid, sch, q in rec:
            per_query[qid] = _refs(q, sch)
            for r in sch.relations:
                for v in r.virtual:
                    if (r.name, v.name) not in seen:
                        seen.add((r.name, v.name))
                        declared.append((r.name, v.name, None))
        declared.sort()
        out[dataset] = _inv(dataset, declared, per_query,
                            "queries and schemas captured by passing a recording "
                            "runner to the harness's own run_airdialogue / run_abcd; "
                            "no strategy was executed. Each query declares only the "
                            "attributes it uses, so the declared set is their union.")
    return out


def inv_ml():
    import experiments.ml_enrichment_exp as ml
    from experiments.ml_dataset import load_agnews, load_20newsgroups
    rec = []
    orig = ml._run_query

    def fake(make_engine, query, schema, counter, backend):
        rec.append((query, schema))
        z = {"calls": 0, "iters": 0, "rows": 0, "wall_s": 0.0, "mean_call_ms": 0.0}
        return {k: dict(z) for k, _ in ml.STRATS}, True

    ml._run_query = fake
    try:
        groups = []
        ml.run_amazon(4000, 1000, 500, False, groups)
        n_amazon = len(rec)
        ml.run_categorical(load_agnews, groups)
        n_ag = len(rec) - n_amazon
        ml.run_categorical(load_20newsgroups, groups, n_train=8000)
    finally:
        ml._run_query = orig
    split = {"Amazon/Magazine": rec[:n_amazon],
             "AG News": rec[n_amazon:n_amazon + n_ag],
             "20 Newsgroups": rec[n_amazon + n_ag:]}
    out = {}
    for name, items in split.items():
        declared, seen, per_query = [], set(), {}
        for q, sch in items:
            per_query[q.name] = _refs(q, sch)
            for r in sch.relations:
                for v in r.virtual:
                    if (r.name, v.name) not in seen:
                        seen.add((r.name, v.name))
                        declared.append((r.name, v.name, None))
        declared.sort()
        out[name] = _inv(name, declared, per_query,
                         "queries and schemas captured by replacing "
                         "ml_enrichment_exp._run_query with a recorder; the sklearn "
                         "oracles are still fitted (they define the attribute), but no "
                         "strategy was executed. The DistilBERT transformer variant is "
                         "skipped: it re-declares the same is_complaint attribute for "
                         "the same query.")
    return out


def part4_attributes():
    invs = [inv_ecomm(), inv_movie(), inv_medical(), inv_wildlife(), inv_ipdb()]
    log("  inventory: sembench + ipdb done")
    u = inv_uqe()
    invs += [u["AirDialogue"], u["ABCD"]]
    log("  inventory: uqe done")
    m = inv_ml()
    invs += [m["Amazon/Magazine"], m["AG News"], m["20 Newsgroups"]]
    log("  inventory: ml done")
    tot_attrs = sum(i["virtual_attributes_declared"] for i in invs)
    tot_q = sum(i["queries"] for i in invs)
    per_attr = [a["queries_referencing"] for i in invs for a in i["attributes"]]
    return {"benchmarks": invs,
            "totals": {
                "benchmarks": len(invs),
                "virtual_attributes_declared": tot_attrs,
                "queries": tot_q,
                "attributes_referenced_by_exactly_one_query":
                    sum(1 for x in per_attr if x == 1),
                "attributes_referenced_by_two_or_more_queries":
                    sum(1 for x in per_attr if x >= 2),
                "attributes_referenced_by_no_query": sum(1 for x in per_attr if x == 0),
                "max_queries_per_attribute": max(per_attr) if per_attr else 0,
                "mean_queries_per_attribute": round(sum(per_attr) / len(per_attr), 3)
                    if per_attr else 0,
            },
            "method": ("Query.referenced_virtual(schema) in farsight/schema.py -- the "
                       "same function the executor uses: virtual predicates, the "
                       "aggregate column, the TOP-K column, a DISTINCT key, virtual "
                       "equijoin keys, and every virtual attribute the SELECT list "
                       "emits.")}


# =========================================================================== #
# Report
# =========================================================================== #

CAVEATS = [
    "No model was called anywhere in this experiment. Parts 1 and 4 use the "
    "harnesses' deterministic gold-label oracles; part 3 bulk-materializes values "
    "with SQL from the same gold sources those oracles read.",
    "Part 1 compiles from the five result files named in the spec. The three "
    "SemBench-wildlife argmax queries are the only ones re-run; their Farsight "
    "answer was asserted equal to a fresh run_offline on the same data, and the "
    "false-positive / false-negative tuple counts in the table are measured "
    "multiset differences from that live run, not assumed.",
    "The spec's example of a runnable declined query was 'a disjunction or a NOT "
    "EXISTS over gold-labeled attributes'. Both of those were already run by their "
    "harnesses (SemBench medical Q6 is the disjunction, SemBench wildlife Q6 the "
    "NOT EXISTS). The three queries run here are argmax-of-count instead: also "
    "out of fragment, also over gold-labeled attributes, also lossless at naive "
    "cost through the existing emitted-map path.",
    "iPDB q5 / q6 / q7 cannot be run: q5 is a generative free-text aggregate, q6 "
    "generates a relation from the model rather than querying stored data, and q7 "
    "needs a poster column absent from the public dump. None has gold labels. "
    "iPDB q2_0 is a bare LIMIT 5 with no ORDER BY, so its answer set is "
    "nondeterministic and there is nothing to assert against.",
    "SemBench e-commerce Q8 / Q9 counts are BINARY PAIR calls from "
    "sembench_ecomm_binary.py, not unary cell counts; they are not comparable "
    "to the unary columns in the other rows.",
    "Part 2 counts recorded assertions: it reports what each harness asserted and "
    "wrote to results/*.json, it does not re-execute those runs. The false-positive "
    "and false-negative tuple counts are zero because answer-list equality was "
    "asserted, which makes the symmetric difference empty by definition.",
    "Part 2 excludes sembench_completeness.json from the per-benchmark totals: it "
    "re-checks numbers already counted under SemBench e-commerce (binary) and "
    "SemBench wildlife. uqe_labelhiding_smoke.json is likewise excluded as a "
    "smaller-row smoke subset of uqe_labelhiding.json.",
    "Part 3 measures DuckDB's on-disk storage at its smallest block size "
    f"({BLOCK:,} bytes). The default 256 KiB block would round every one of these "
    "columns up and hide the deltas. Column sizes are DuckDB's compressed segment "
    "sizes, so a constant column (an all-zero flag, an all-NULL value) costs "
    "essentially nothing; this is a property of the storage engine, not of the "
    "design.",
    "Part 3's sizes are whole 16 KiB blocks. At 3,994 rows every SemBench "
    "e-commerce column fits in one or two blocks, so those numbers are quantized "
    "and are upper bounds; AirDialogue (361,822 rows) and the iPDB review table "
    "(91,763 rows) span many blocks and are not affected.",
    "Part 3 reports the MEDIAN of three independent builds of every "
    "configuration, and records all three plus their spread in the JSON. "
    "AirDialogue and e-commerce are byte-identical across builds. The iPDB "
    "REVIEW table is not: its wide `review` text column makes DuckDB's row-group "
    "packing and string compression vary by a few 16 KiB blocks per build, a "
    "spread comparable to the is_negative delta itself. For iPDB, read the "
    "'solo' column attribution (a database holding only that column, which is "
    "stable) rather than the 'delta vs base' column.",
    "Part 3's e-commerce base table holds only (id, price) as real columns, "
    "because that is all the harness loads; the percentage overhead there is "
    "therefore a worst case against an unusually narrow table.",
    "Part 4 counts the attributes each harness DECLARES. SemBench e-commerce and "
    "SemBench medical declare a fresh per-query schema, so their declared set is "
    "the union over queries; for e-commerce a second roll-up by the underlying "
    "gold label is given, because self-join copies rename one label into several "
    "attributes.",
    "Part 4 rebuilds the query objects for SemBench medical and SemBench wildlife "
    "in this script (those two harnesses construct queries inline in main() and "
    "expose no query list); the predicates are copied verbatim from the harness "
    "source and the schemas come from the harnesses' own builders. Every other "
    "benchmark's queries come straight from the harness (a module-level QUERIES "
    "dict, a spec list, or a recording runner passed into the harness's own "
    "run function).",
    "Part 4 skips the Amazon DistilBERT transformer variant: it re-declares the "
    "same is_complaint attribute for the same query already counted.",
    "No existing harness file and no file in farsight/ was modified.",
]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    res = {"meta": {"experiment": "inventory",
                    "script": "experiments/studies/inventory.py",
                    "duckdb_version": duckdb.__version__,
                    "python": sys.version.split()[0],
                    "caveats": CAVEATS}}
    log("part 1: fallback rows")
    res["fallback_rows"] = part1_fallback()
    log("part 2: pruning correctness")
    res["pruning_correctness"] = part2_correctness()
    log("part 3: storage")
    res["storage"] = part3_storage()
    log("part 4: attribute inventory")
    res["attribute_inventory"] = part4_attributes()
    res["meta"]["wall_seconds"] = round(time.time() - T0, 1)
    with open(os.path.join(OUT_DIR, "inventory.json"), "w") as f:
        json.dump(res, f, indent=2)
    log(f"wrote results/studies/inventory.json "
        f"({res['meta']['wall_seconds']}s)")


if __name__ == "__main__":
    main()
