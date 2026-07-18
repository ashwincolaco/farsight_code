"""Measure iPDB's model-invocation counts on SemanticMovies with a counting stub.

Drives the ACTUAL iPDB binary (purduedb/iPDB @ main, built from source with
ENABLE_PREDICT=1 ENABLE_LLM_API=1) against the gold-label counting stub
(experiments/ipdb_stub_server.py). Each query runs in a fresh ipdb process on a
prebuilt SemanticMovies database, with the stub counter reset in between, so the
reported requests (batched API calls) and tuples (post-dedup inputs actually
sent to the model) are MEASURED, not modeled. iPDB runs its paper configuration:
batch size 16, 16 threads, dedup cache and multi-row marshaling on (the
defaults baked into its ClientConfig).

The repo's q*.benchmark files use a stale `LLM model (PROMPT '...')` syntax the
current grammar rejects; queries below are the same workload in the grammar the
binary accepts (scalar `LLM model PROMPT '...'`, table-valued
`LLM model (PROMPT '...' ON t)`), with ambiguous `info` columns aliased.

Writes data/ipdb/ipdb_measured_counts.json.

Run:
    .venv/bin/python experiments/ipdb_measure.py
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IPDB_BIN = os.environ.get(
    "IPDB_BIN",
    os.path.join(ROOT, "..", "ipdb_build", "ipdb", "build", "release", "ipdb"))
DB = os.environ.get(
    "IPDB_DB", os.path.join(ROOT, "..", "ipdb_build", "sm.duckdb"))
STUB = "http://127.0.0.1:8917"
OUT = os.path.join(ROOT, "data", "ipdb", "ipdb_measured_counts.json")

PRELUDE = """
CREATE SECRET stubsec (TYPE http, BEARER_TOKEN 'stub-token');
CREATE OR REPLACE LLM MODEL stub PATH 'stub-model' ON PROMPT API 'http://127.0.0.1:8917/' SECRET stubsec OPTIONS {"req_per_min": 100000};
"""

PLOTS = ("(SELECT m.title AS title, mi.info AS plot FROM movie m "
         "JOIN movie_info mi ON m.id = mi.movie_id "
         "JOIN info_type it ON mi.info_type_id = it.id WHERE it.info = 'plot')")

QUERIES = {
    # ---- their workload (benchmark/semantic_benchmark/q*.benchmark) ----
    "q1": ("CREATE TEMP TABLE q_out AS SELECT title, genre, main_character "
           "FROM LLM stub (PROMPT 'extract the {genre VARCHAR} and "
           "{main_character VARCHAR} from the {{plot}}' ON " + PLOTS + " t);"),
    "q2": ("CREATE TEMP TABLE q_out AS SELECT title, "
           "LLM stub PROMPT 'extract the {genre VARCHAR} from the movie plot {{plot}}' "
           "FROM " + PLOTS + " t;"),
    "q2_0": ("CREATE TEMP TABLE q_out AS SELECT title, "
             "LLM stub PROMPT 'extract the {genre VARCHAR} from the movie plot {{plot}}' "
             "FROM " + PLOTS + " t LIMIT 5;"),
    "q3": ("CREATE TEMP TABLE q_out AS SELECT title, "
           "LLM stub PROMPT 'what is the  {language VARCHAR} of the movie {{title}}' "
           "FROM movie;"),
    "q4": ("CREATE TEMP TABLE q_out AS SELECT r.review FROM movie AS m "
           "JOIN review AS r ON m.id = r.movie_id "
           "WHERE (LLM stub PROMPT 'is the sentiment of the {{review}} {negative BOOL}?') "
           "AND m.title = 'Titanic';"),
    # paper-comparable variant: their reported Q3 processed 320 tuples; in the
    # public dump only 'Star Trek' (id 2310401) has exactly 320 reviews.
    "q4_startrek": ("CREATE TEMP TABLE q_out AS SELECT r.review FROM movie AS m "
                    "JOIN review AS r ON m.id = r.movie_id "
                    "WHERE (LLM stub PROMPT 'is the sentiment of the {{review}} {negative BOOL}?') "
                    "AND m.title = 'Star Trek';"),
    # ---- Farsight-native variants (OURS, not part of their benchmark) ----
    "FV1": ("CREATE TEMP TABLE q_out AS SELECT r.review FROM movie AS m "
            "JOIN review AS r ON m.id = r.movie_id "
            "WHERE (LLM stub PROMPT 'is the original language of the movie {{title}} Hindi {is_hindi BOOL}?') "
            "AND (LLM stub PROMPT 'is the sentiment of the {{review}} {negative BOOL}?');"),
    "FV2": ("CREATE TEMP TABLE q_out AS SELECT DISTINCT publication FROM review "
            "WHERE is_top_critic = true "
            "AND (LLM stub PROMPT 'is the sentiment of the {{review}} {negative BOOL}?');"),
    "FV3": ("CREATE TEMP TABLE q_out AS SELECT DISTINCT movie_id FROM review "
            "WHERE (LLM stub PROMPT 'is the sentiment of the {{review}} {negative BOOL}?');"),
}


def stub(path: str, post: bool = False):
    req = urllib.request.Request(STUB + path, data=b"{}" if post else None,
                                 method="POST" if post else "GET")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def run_query(qid: str, sql: str, timeout: int = 3600):
    stub("/reset", post=True)
    script = PRELUDE + "\n" + sql + "\nSELECT COUNT(*) AS n FROM q_out;\n"
    t0 = time.time()
    p = subprocess.run([IPDB_BIN, DB], input=script,
                       capture_output=True, text=True, timeout=timeout)
    wall = time.time() - t0
    stats = stub("/stats")
    tuples_seen = [int(m) for m in re.findall(r"No\. tuples: (\d+)", p.stdout)]
    nums = re.findall(r"│\s*(\d+)\s*│", p.stdout)
    rows_out = int(nums[-1]) if nums else None  # the final COUNT(*) box
    entry = {
        "sql": sql,
        "requests": stats["requests"],
        "tuples": stats["tuples"],
        "by_attrs": stats["by_attrs"],
        "unparsed_inputs": stats["unparsed_inputs"],
        "operator_input_tuples": tuples_seen,
        "rows_out": rows_out,
        "wall_seconds": round(wall, 1),
        "returncode": p.returncode,
        "stderr_tail": p.stderr[-500:] if p.returncode != 0 else "",
    }
    print(f"{qid:12s} requests={stats['requests']:6d} tuples={stats['tuples']:6d} "
          f"rows_out={rows_out} wall={wall:.1f}s rc={p.returncode}")
    return entry


def main():
    only = sys.argv[1:] or list(QUERIES)
    try:
        stub("/stats")
    except Exception:
        raise SystemExit("stub not running: .venv/bin/python experiments/ipdb_stub_server.py 8917 &")
    results = {}
    if os.path.exists(OUT):
        with open(OUT) as f:
            results = json.load(f).get("queries", {})
    for qid in only:
        results[qid] = run_query(qid, QUERIES[qid])
        with open(OUT, "w") as f:
            json.dump({
                "binary": IPDB_BIN,
                "source": "github.com/purduedb/iPDB @ main, built "
                          "ENABLE_PREDICT=1 ENABLE_LLM_API=1 (release)",
                "config": "defaults: ml_batch_size=16, llm_no_threads=16, "
                          "llm_use_batch=true, llm_use_cache=true (paper setup)",
                "oracle": "counting stub answering from gold labels "
                          "(movie.genre / movie.lang / review.sentiment)",
                "queries": results,
            }, f, indent=2)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
