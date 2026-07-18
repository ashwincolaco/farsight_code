"""iPDB SemanticMovies benchmark (arXiv:2601.16432, github.com/purduedb/iPDB):
Farsight vs offline / naive / operator-pipeline, with MEASURED iPDB counts.

iPDB's SemanticMovies is a JOB/IMDB-derived benchmark (7 relations, 842,594
tuples in the public dump at benchmark/semantic_benchmark/) whose semantic
tasks carry their own gold labels: movie.genre, movie.lang, review.sentiment.
As in sembench_*.py the call-count comparison is structural, so the enrichment
oracle is the gold label behind a deterministic dict lookup keyed by row id
that records a counted call. Strategies run on fresh engines; Farsight's answer
is asserted equal to Offline's per query, and both are cross-checked against
reference SQL executed in DuckDB over the fully-labeled tables.

Schema modeling (the Farsight pivot: semantic operators as schema):
  - genre and lang are virtual attributes of MOVIE (their own gold labels live
    on the movie row); is_negative is a boolean virtual attribute of REVIEW.
    iPDB/LOTUS re-derive these per dataflow row (per joined plot row, per
    review duplicate); schema attachment gives one cell per entity.
  - movie.id and review_id are NOT unique in the dump (5,000/4,999 and
    91,763/91,258), so engine rows are keyed by a surrogate rid; joins still
    use the original ids exactly as the benchmark's SQL does.
  - movie_info's plot text plays no relational role in any query (predicates
    sit on info_type.info), so the engine loads movie_info without the 32MB
    text column; the join structure is fully preserved.

Workload classification against the Farsight fragment:
  q1, q2   emitted virtual genre over the 3-way plot join: in fragment as a
           selection emitting a virtual attribute; every surviving cell is
           necessary, but the join still prunes (1 movie has no plot). q1 also
           extracts main_character, which has NO gold label in the benchmark;
           we run the genre arm and report that (one batched iPDB call extracts
           both fields, so per-row call structure is unchanged; a Farsight
           schema would pay a second per-movie attribute for main_character).
  q2_0     q2 LIMIT 5 without ORDER BY: OUT of fragment (bare LIMIT,
           nondeterministic answer set; TopK requires an ORDER BY column).
  q3       emitted virtual lang over all movies: in-fragment structural floor
           (naive == pipeline == farsight == 5,000).
  q4       negative reviews of one movie (join + real title predicate +
           virtual sentiment predicate): in fragment, the headline selection.
           The public dump's 'Titanic' has 12 reviews; the paper's reported
           Q3 processed 320 tuples, which matches 'Star Trek' (id 2310401)
           in this dump, so q4sf runs the same query on 'Star Trek'.
  q5       LLM AGG free-text summary per director: OUT of fragment (semantic
           aggregation, generative output, no gold labels).
  q6       semantic relation (table generated from the model, no base data):
           OUT of fragment.
  q7       semantic join over poster images: OUT of fragment (binary predicate
           over a poster column that does not exist in the dump; no gold).
  FV1-FV3  Farsight-native variants, OURS, not part of their benchmark:
           FV1 join + co-predicate (lang='Hindi' on MOVIE x is_negative on
           REVIEW); FV2 GROUP BY publication HAVING MAX(is_negative)>0 under
           a real is_top_critic filter; FV3 GROUP BY movie_id HAVING
           MAX(is_negative)>0 (the closest expressible form of "GROUP BY genre
           HAVING over sentiment booleans": genre itself is virtual here, and
           the fragment's group keys must be real columns of the aggregate's
           relation).

iPDB counts are MEASURED: the actual iPDB binary (built from their main
branch) ran each runnable query against a gold-label counting stub speaking
its OpenAI-compatible protocol, in its paper configuration (batch 16, 16
threads, dedup + multi-row marshaling); experiments/ipdb_measure.py wrote
data/ipdb/ipdb_measured_counts.json with batched API requests AND post-dedup
input tuples. Paper-reported counts (their Table 6, D2) are cited alongside
where a query matches. run_operator_pipeline remains the in-harness MODEL of
a LOTUS-style per-row pipeline, as in the other sembench harnesses.

Run:
    From the repo root: .venv/bin/python experiments/ipdb_semanticmovies.py [qids]
"""

from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from farsight import Engine, EnrichmentCounter, run_farsight, run_naive, run_offline
from farsight.strategies import run_operator_pipeline
from farsight.database import create_schema
from farsight.schema import (Aggregate, JoinEdge, Predicate, Query, Relation,
                             Schema, VirtualAttribute)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "ipdb", "semantic_benchmark", "data")
STAGE = os.path.join(ROOT, "data", "ipdb", "staging")
MEASURED = os.path.join(ROOT, "data", "ipdb", "ipdb_measured_counts.json")
RESULTS = os.path.join(ROOT, "results", "ipdb_semanticmovies_results.json")

BATCH_SIZE = 64
SEED = 7

CSV_OPTS = "header=true, quote='\"', escape='\"', delim=','"


# --------------------------------------------------------------------------- #
# Staging: surrogate-keyed parquet so every engine bulk-loads in milliseconds
# --------------------------------------------------------------------------- #

def build_staging():
    import duckdb
    os.makedirs(STAGE, exist_ok=True)
    if all(os.path.exists(os.path.join(STAGE, f + ".parquet"))
           for f in ("movie", "review", "movie_info", "info_type")):
        return
    con = duckdb.connect()
    con.execute(f"""
        CREATE TABLE m AS SELECT row_number() OVER () AS rid, id, title, genre, lang
        FROM read_csv('{DATA}/movie.csv', columns={{'id':'BIGINT','title':'VARCHAR',
            'runtime_mins':'DOUBLE','genre':'VARCHAR','lang':'VARCHAR',
            'director':'VARCHAR','writer':'VARCHAR'}}, {CSV_OPTS})""")
    con.execute(f"""
        CREATE TABLE r AS SELECT row_number() OVER () AS rid, review_id, movie_id,
            CAST(is_top_critic AS INT) AS is_top_critic, publication, review, sentiment
        FROM read_csv('{DATA}/review.csv', columns={{'id_tomato':'VARCHAR',
            'review_id':'BIGINT','created_on':'VARCHAR','critic_name':'VARCHAR',
            'is_top_critic':'BOOLEAN','score':'VARCHAR','state':'VARCHAR',
            'publication':'VARCHAR','review':'VARCHAR','sentiment':'VARCHAR',
            'url':'VARCHAR','movie_id':'BIGINT'}}, {CSV_OPTS})""")
    con.execute(f"""
        CREATE TABLE mi AS SELECT row_number() OVER () AS rid, movie_id, info_type_id
        FROM read_csv('{DATA}/movie_info.csv', columns={{'id':'BIGINT','movie_id':'BIGINT',
            'info_type_id':'BIGINT','info':'VARCHAR','note':'VARCHAR'}}, {CSV_OPTS})""")
    con.execute(f"""
        CREATE TABLE it AS SELECT id, info
        FROM read_csv('{DATA}/info_type.csv', columns={{'id':'BIGINT','info':'VARCHAR'}}, {CSV_OPTS})""")
    for t, f in (("m", "movie"), ("r", "review"), ("mi", "movie_info"), ("it", "info_type")):
        con.execute(f"COPY {t} TO '{os.path.join(STAGE, f + '.parquet')}' (FORMAT 'parquet')")
    con.close()


def load_gold():
    """rid-keyed gold dicts (the deterministic counted oracle's lookup tables)."""
    import duckdb
    con = duckdb.connect()
    genre, lang = {}, {}
    for rid, g, l in con.execute(
            f"SELECT rid, genre, lang FROM read_parquet('{STAGE}/movie.parquet')").fetchall():
        genre[rid], lang[rid] = g, l
    neg = {}
    for rid, s in con.execute(
            f"SELECT rid, sentiment FROM read_parquet('{STAGE}/review.parquet')").fetchall():
        neg[rid] = 1.0 if s == "NEGATIVE" else 0.0
    con.close()
    return genre, lang, neg


# --------------------------------------------------------------------------- #
# Schema with gold-label oracles
# --------------------------------------------------------------------------- #

def label_oracle(counter, attr, gold):
    def f(row):
        counter.record(attr)
        return gold[row["rid"]]
    return f


def build_schema(counter, gold_genre, gold_lang, gold_neg):
    genre_dom = tuple(sorted({g for g in gold_genre.values() if g is not None}))
    lang_dom = tuple(sorted({l for l in gold_lang.values() if l is not None}))
    movie = Relation("MOVIE", "rid", ("rid", "id", "title"), (
        VirtualAttribute("genre", "MOVIE", label_oracle(counter, "genre", gold_genre),
                         cost=1.0, domain_values=genre_dom, nullable=True),
        VirtualAttribute("lang", "MOVIE", label_oracle(counter, "lang", gold_lang),
                         cost=1.0, domain_values=lang_dom, nullable=True),
    ))
    review = Relation("REVIEW", "rid",
                      ("rid", "review_id", "movie_id", "is_top_critic", "publication", "review"), (
        VirtualAttribute("is_negative", "REVIEW", label_oracle(counter, "is_negative", gold_neg),
                         cost=1.0, domain_min=0.0, domain_max=1.0),
    ))
    movie_info = Relation("MOVIE_INFO", "rid", ("rid", "movie_id", "info_type_id"))
    info_type = Relation("INFO_TYPE", "id", ("id", "info"))
    text_real = {("MOVIE", "title"), ("REVIEW", "publication"), ("REVIEW", "review"),
                 ("INFO_TYPE", "info")}
    return Schema((movie, review, movie_info, info_type)), text_real


def make_engine(schema, text_real):
    e = Engine()
    create_schema(e, schema, text_real=text_real)
    e.execute(f"INSERT INTO MOVIE (rid, id, title) "
              f"SELECT rid, id, title FROM read_parquet('{STAGE}/movie.parquet')")
    e.execute(f"INSERT INTO REVIEW (rid, review_id, movie_id, is_top_critic, publication, review) "
              f"SELECT rid, review_id, movie_id, is_top_critic, publication, review "
              f"FROM read_parquet('{STAGE}/review.parquet')")
    e.execute(f"INSERT INTO MOVIE_INFO (rid, movie_id, info_type_id) "
              f"SELECT rid, movie_id, info_type_id FROM read_parquet('{STAGE}/movie_info.parquet')")
    e.execute(f"INSERT INTO INFO_TYPE (id, info) "
              f"SELECT id, info FROM read_parquet('{STAGE}/info_type.parquet')")
    # physical tuning only: ART indexes on the pks the per-cell read/write uses
    e.execute("CREATE INDEX movie_rid ON MOVIE(rid)")
    e.execute("CREATE INDEX review_rid ON REVIEW(rid)")
    return e


# --------------------------------------------------------------------------- #
# Queries
# --------------------------------------------------------------------------- #

PLOT_JOIN = dict(
    relations=("MOVIE", "MOVIE_INFO", "INFO_TYPE"),
    joins=(JoinEdge("MOVIE", "id", "MOVIE_INFO", "movie_id"),
           JoinEdge("MOVIE_INFO", "info_type_id", "INFO_TYPE", "id")),
    predicates=(Predicate("INFO_TYPE", "info", "=", "plot", is_virtual=False),),
)


def movie_review_select(name, title=None, lang=None):
    preds = []
    if title is not None:
        preds.append(Predicate("MOVIE", "title", "=", title, is_virtual=False))
    if lang is not None:
        preds.append(Predicate("MOVIE", "lang", "=", lang, is_virtual=True))
    preds.append(Predicate("REVIEW", "is_negative", "=", 1.0, is_virtual=True))
    return Query(name, ("MOVIE", "REVIEW"),
                 joins=(JoinEdge("MOVIE", "id", "REVIEW", "movie_id"),),
                 predicates=tuple(preds), select="REVIEW.review")


QUERIES = {
    "q1": Query("q1", select="MOVIE.title, MOVIE.genre", **PLOT_JOIN),
    "q2": Query("q2", select="MOVIE.title, MOVIE.genre", **PLOT_JOIN),
    "q3": Query("q3", ("MOVIE",), select="MOVIE.title, MOVIE.lang"),
    "q4": movie_review_select("q4", title="Titanic"),
    "q4sf": movie_review_select("q4sf", title="Star Trek"),
    "FV1": movie_review_select("FV1", lang="Hindi"),
    "FV2": Query("FV2", ("REVIEW",),
                 predicates=(Predicate("REVIEW", "is_top_critic", "=", 1.0, is_virtual=False),),
                 aggregate=Aggregate("REVIEW", ("publication",), "MAX", "is_negative", ">", 0.0, True),
                 select="DISTINCT REVIEW.publication"),
    "FV3": Query("FV3", ("REVIEW",),
                 aggregate=Aggregate("REVIEW", ("movie_id",), "MAX", "is_negative", ">", 0.0, True),
                 select="DISTINCT REVIEW.movie_id"),
}

REFERENCE_SQL = {
    "q1": ("SELECT m.title, m.genre FROM movie m JOIN movie_info mi ON m.id = mi.movie_id "
           "JOIN info_type it ON mi.info_type_id = it.id WHERE it.info = 'plot'"),
    "q3": "SELECT title, lang FROM movie",
    "q4": ("SELECT r.review FROM movie m JOIN review r ON m.id = r.movie_id "
           "WHERE m.title = 'Titanic' AND r.sentiment = 'NEGATIVE'"),
    "q4sf": ("SELECT r.review FROM movie m JOIN review r ON m.id = r.movie_id "
             "WHERE m.title = 'Star Trek' AND r.sentiment = 'NEGATIVE'"),
    "FV1": ("SELECT r.review FROM movie m JOIN review r ON m.id = r.movie_id "
            "WHERE m.lang = 'Hindi' AND r.sentiment = 'NEGATIVE'"),
    "FV2": ("SELECT DISTINCT publication FROM review "
            "WHERE is_top_critic = 1 AND sentiment = 'NEGATIVE'"),
    "FV3": "SELECT DISTINCT movie_id FROM review WHERE sentiment = 'NEGATIVE'",
}
REFERENCE_SQL["q2"] = REFERENCE_SQL["q1"]

SHAPES = {
    "q1": "emitted virtual genre over 3-way plot join (+ main_character: no gold label, see note)",
    "q2": "emitted virtual genre over 3-way plot join",
    "q3": "emitted virtual lang over full scan (structural floor)",
    "q4": "join + real title predicate + virtual sentiment predicate",
    "q4sf": "q4 on 'Star Trek' (320 reviews, the paper's reported Q3 cardinality)",
    "FV1": "join + co-predicate: virtual lang='Hindi' AND virtual is_negative (OURS)",
    "FV2": "GROUP BY publication HAVING MAX(is_negative)>0 under real is_top_critic filter (OURS)",
    "FV3": "GROUP BY movie_id HAVING MAX(is_negative)>0 (OURS)",
}

NOTES = {
    "q1": ("Genre arm of their q1 (paper Q1). main_character has no gold label in the "
           "benchmark, so it cannot run behind a gold-label oracle; iPDB extracts both "
           "fields in the same call, so its measured per-row counts cover both, while a "
           "Farsight schema would pay a second per-movie attribute. Every movie id turns "
           "out to have a plot row in this dump, so the join prunes nothing (naive == "
           "farsight == 5,000); the remaining contrast is schema attachment: one cell "
           "per movie (5,000) vs per-dataflow-row calls (6,719 joined rows for LOTUS, "
           "6,708 post-text-dedup tuples for iPDB)."),
    "q2": "Same structure as q1's genre arm; their q2 drops main_character.",
    "q3": "Structural floor: lang is emitted for every movie; naive == pipeline == farsight.",
    "q4": ("Headline selection. Farsight's probe carries the title filter across the join: "
           "only Titanic's 12 reviews are enriched. The pipeline model has no relation-local "
           "real predicate on REVIEW, so it labels all 91,763 (matches the paper's account "
           "of BigQuery processing ~91K tuples; their measured LOTUS was hand-ordered). "
           "iPDB's predicate pull-up measured 12 tuples / 1 batched call on this dump."),
    "q4sf": ("Paper-alignment variant (OURS in choice of title only): the public dump's "
             "Titanic has 12 reviews, but their Table 6 Q3 row processed 320 tuples = "
             "'Star Trek' here."),
    "FV1": ("OURS. Cross-relation co-predicate: lang enriched only for movies with >= 1 "
            "review; is_negative enriched only for reviews whose movie is still possibly "
            "Hindi (materialized failing movies prune their reviews permanently; 244 "
            "movies are reverse-pruned once all their reviews resolve non-negative). "
            "Measured caveat: Equation 2 allocates each batch proportionally to |nf|, so "
            "the 91,763-cell sentiment side draws ~62 of every 64 calls while the "
            "3,039-cell lang side resolves slowly; the probes would settle at ~3,028 "
            "cells if lang ran to completion first (iPDB's cost-ordered plan measured "
            "3,220 tuples). The pruning machinery is sound; the allocation policy is "
            "what leaves the gap."),
    "FV2": ("OURS. Witness pruning: a publication is settled by its first negative "
            "top-critic review; pipeline gets the real is_top_critic pushdown for free "
            "but labels every top-critic review."),
    "FV3": ("OURS. Closest expressible form of 'GROUP BY genre HAVING over sentiment "
            "booleans': genre itself is virtual, and fragment group keys must be real "
            "columns of the aggregate's relation, so the group is the movie."),
}

# Their Table 6 (D2 SemanticMovies, o4-mini row M1; calls are BATCHED API calls).
PAPER_COUNTS = {
    "q1": {"paper_query": "D2 Q1", "lotus_calls": 6700, "flock_calls": 420, "ipdb_calls": 514},
    "q3": {"paper_query": "D2 Q2", "lotus_calls": 5000, "flock_calls": 313, "ipdb_calls": 331},
    "q4sf": {"paper_query": "D2 Q3", "lotus_calls": 320, "flock_calls": None, "ipdb_calls": 20},
}

OUT_OF_FRAGMENT = {
    "q2_0": ("their q2 LIMIT 5 (no ORDER BY)",
             "Bare LIMIT without ORDER BY: nondeterministic answer set, not representable "
             "as a TopK (which needs an ORDER BY column). Measured iPDB sends exactly 5 "
             "tuples in 1 call (its LIMIT-propagation early stop)."),
    "q5": ("LLM AGG free-text summary per director (>3 movies)",
           "Semantic aggregation with generative text output; no gold labels exist and the "
           "fragment's aggregates are MAX/MIN/SUM over bounded virtual domains. Not run."),
    "q6": ("semantic relation: generate maturity-ratings table from the model",
           "Not a query over stored data at all (their paper Q4; iPDB: 1 call). Not run."),
    "q7": ("semantic join of movies x maturity ratings over poster images",
           "Binary predicate over a poster column that does not exist in the public dump; "
           "no gold labels. Farsight's Decomposition machinery is inapplicable without "
           "either. Not run."),
}


# --------------------------------------------------------------------------- #
# Reference answers over the fully-labeled tables (DuckDB)
# --------------------------------------------------------------------------- #

def reference_answers():
    import duckdb
    con = duckdb.connect()
    for t in ("movie", "review", "movie_info", "info_type"):
        con.execute(f"CREATE TABLE {t} AS SELECT * FROM read_parquet('{STAGE}/{t}.parquet')")
    out = {qid: con.execute(sql).fetchall() for qid, sql in REFERENCE_SQL.items()}
    con.close()
    return out


def norm(rows):
    """Order- and numeric-type-insensitive canonical answer form."""
    def nv(v):
        if isinstance(v, float) and v.is_integer():
            return str(int(v))
        return "\0NULL" if v is None else str(v)
    return sorted(tuple(nv(v) for v in r) for r in rows)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

STRATEGIES = (
    ("offline", run_offline, {}),
    ("naive", run_naive, {}),
    ("pipeline", run_operator_pipeline, {}),
    ("farsight", run_farsight, {"batch_size": BATCH_SIZE, "seed": SEED}),
)


def main():
    for f in ("movie.csv", "review.csv", "movie_info.csv", "info_type.csv"):
        if not os.path.exists(os.path.join(DATA, f)):
            raise SystemExit(f"BLOCKED: missing {os.path.join(DATA, f)}")
    build_staging()
    gold_genre, gold_lang, gold_neg = load_gold()
    counter = EnrichmentCounter()
    schema, text_real = build_schema(counter, gold_genre, gold_lang, gold_neg)
    ref = reference_answers()
    measured = {}
    if os.path.exists(MEASURED):
        with open(MEASURED) as f:
            measured = json.load(f)["queries"]

    n_cells = 2 * len(gold_genre) + len(gold_neg)
    print(f"movies={len(gold_genre)} reviews={len(gold_neg)} virtual cells={n_cells} "
          f"(gold-label oracle, batch={BATCH_SIZE}, seed={SEED})")
    print("NOTE: run_offline enriches every virtual cell of the declared schema, "
          "so its count is the full-DB constant for every query.\n")

    report = {}
    if os.path.exists(RESULTS):
        with open(RESULTS) as f:
            report = json.load(f)
    report.update({
        "dataset": "iPDB SemanticMovies (public dump, full)",
        "source": "github.com/purduedb/iPDB benchmark/semantic_benchmark/ @ main",
        "paper": "arXiv:2601.16432 (iPDB -- Optimizing Semantic SQL Queries)",
        "rows": {"movie": 5000, "review": 91763, "movie_info": 287333,
                 "info_type": 112, "cast_info": 279903, "name": 178472,
                 "role_type": 11, "total": 842594},
        "data_provenance": {
            "base_url": "https://raw.githubusercontent.com/purduedb/iPDB/main/benchmark/semantic_benchmark/",
            "files_bytes": {"movie.csv": 415106, "review.csv": 24257753,
                            "movie_info.csv": 32375566, "cast_info.csv": 12215748,
                            "name.csv": 13743624, "info_type.csv": 1925,
                            "role_type.csv": 160, "schema.sql": 898},
            "md5": {"movie.csv": "0a842ba5862a01b189b638516714bfb8",
                    "review.csv": "ecab4eda6ee7d47c0327bb37442068b7",
                    "movie_info.csv": "82d4076747cce2399493c7d78629e8e5",
                    "cast_info.csv": "3fab3b07e095f0149897fc2af354a874",
                    "name.csv": "49b6ad52aaa9f81347decd593e2fb424",
                    "info_type.csv": "6f2c8b314e5c78624acace7ef7499378",
                    "role_type.csv": "7de51a891246ba8aa4954238a33a7aaa"},
            "note": ("full public dump (no subsetting); cast_info/name/role_type are "
                     "join partners only for the out-of-fragment q5 and are not loaded "
                     "into the Farsight engine; paper reports 842,593 total tuples, the "
                     "dump holds 842,594 (one-off, likely a header-count difference)."),
        },
        "batch_size": BATCH_SIZE, "seed": SEED, "virtual_cells": n_cells,
        "gold_labels": "movie.genre, movie.lang, review.sentiment (in the dump itself)",
        "ipdb_counts_provenance": (
            "measured-by-running-iPDB: purduedb/iPDB built from source "
            "(ENABLE_PREDICT=1 ENABLE_LLM_API=1), each query run against a "
            "gold-label counting stub speaking its chat/completions protocol, "
            "default paper config batch=16/threads=16/dedup+marshal on; "
            "requests = batched API calls, tuples = post-dedup inputs sent. "
            "paper_counts rows are CITED from their Table 6 (D2, o4-mini)."),
    })
    queries = report.setdefault("queries", {})

    for qid, (shape, note) in OUT_OF_FRAGMENT.items():
        entry = {"in_fragment": False, "shape": shape, "note": note}
        if qid in measured:
            entry["ipdb_measured"] = {k: measured[qid][k] for k in
                                      ("requests", "tuples", "rows_out", "wall_seconds")}
        queries[qid] = entry
        print(f"{qid:5s} OUT-OF-FRAGMENT ({shape})")

    queue = sys.argv[1:] or list(QUERIES)
    for qid in queue:
        q = QUERIES[qid]
        runs = {}
        for sname, fn, kw in STRATEGIES:
            engine = make_engine(schema, text_real)
            counter.reset()
            t0 = time.time()
            runs[sname] = fn(engine, q, schema, counter, **kw)
            runs[sname].wall = time.time() - t0
            engine.close()
        off, far = runs["offline"], runs["farsight"]
        assert norm(far.answer) == norm(off.answer), \
            f"{qid}: farsight != offline\n{far.answer[:3]}\n{off.answer[:3]}"
        assert norm(far.answer) == norm(ref[qid]), \
            f"{qid}: farsight != reference SQL\n{norm(far.answer)[:3]}\n{norm(ref[qid])[:3]}"
        if qid == "q3":  # structural floor
            assert runs["naive"].enrich_count == far.enrich_count

        calls = {s: runs[s].enrich_count for s, _, _ in STRATEGIES}
        entry = {
            "in_fragment": True, "shape": SHAPES[qid], "note": NOTES[qid],
            "ours": qid.startswith("FV") or qid == "q4sf",
            "exact": True, "calls": calls,
            "farsight_per_attr": dict(far.counts),
            "farsight_iterations": far.iterations,
            "answer_rows": len(far.answer),
            "wall_seconds": {s: round(runs[s].wall, 1) for s, _, _ in STRATEGIES},
        }
        if qid in measured:
            entry["ipdb_measured"] = {k: measured[qid][k] for k in
                                      ("requests", "tuples", "rows_out", "wall_seconds")}
        # our q4 maps to the measured 'q4' (Titanic); q4sf to 'q4_startrek'
        if qid == "q4sf" and "q4_startrek" in measured:
            entry["ipdb_measured"] = {k: measured["q4_startrek"][k] for k in
                                      ("requests", "tuples", "rows_out", "wall_seconds")}
        if qid in PAPER_COUNTS:
            entry["paper_counts"] = PAPER_COUNTS[qid]
        queries[qid] = entry

        im = entry.get("ipdb_measured", {})
        print(f"{qid:5s} offline={calls['offline']:6d} naive={calls['naive']:6d} "
              f"pipeline={calls['pipeline']:6d} farsight={calls['farsight']:6d}  "
              f"ipdb_measured={im.get('tuples', '-'):>6} tuples/{im.get('requests', '-'):>4} calls"
              f"  exact=True rows={len(far.answer)}")

        os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
        with open(RESULTS, "w") as f:
            json.dump(report, f, indent=2)
    print(f"\nwrote {RESULTS}")
    return report


if __name__ == "__main__":
    main()
