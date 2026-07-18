"""SemBench movie workload (sf_2000): the full gold query suite, with the
self-join pair queries (Q5/Q6/Q7) as the headline.

SemBench's movie scenario classifies Rotten Tomatoes review text as POSITIVE /
NEGATIVE. The call-count comparison is structural: it depends on how many
per-row (or per-pair) sentiment calls each system issues, not on the classifier.
So the enrichment oracle is the dataset's own gold ``scoreSentiment`` label via
a deterministic dict lookup that records a counted call (the sembench_medical
pattern), and every Farsight answer is asserted equal to Offline's.

Query mapping (gold SQL in sembench/files/movie/query/gold_sql/):
  Q1            virtual predicate over every review: structural floor, every
                cell provably necessary, all online strategies tie at n.
  Q2/Q3/Q4/Q8   single-movie real-predicate pushdown: Farsight ties the
                operator pipeline (both push id='taken_3'), beats Naive.
                Q3/Q4/Q8 emit COUNT / a ratio / GROUP-BY counts over the
                filtered rows, so every filtered cell is necessary and the
                aggregate is computed relationally over materialized state.
  Q5/Q6/Q7      HEADLINE: self-join pairs of one movie's reviews with same /
                opposite sentiment. A LOTUS-style sem_join evaluates the pair
                predicate with the model on all n*(n-1) ordered pairs;
                Farsight's decomposition enriches each review's sentiment ONCE
                (n calls) and computes the pair join relationally over the
                materialized column. Reported like biodex_exp.py reports the
                naive join: Farsight runs, the sem_join count is structural.
  Q9/Q10        purely relational (no virtual attribute referenced): zero
                query-time calls for every online strategy.

The gold pair-query movie (ant_man_and_the_wasp_quantumania, n=256) is also the
movie with the most reviews; an ALL-movies variant (filter dropped) gives the
scale ratio. reviewId is not unique in sf_2000 (duplicated reviews), so the
harness keys rows by a surrogate ``rid``; gold SQL is also executed verbatim
over the raw fully-labeled CSVs in DuckDB as a sanity check.

Run:
    .venv/bin/python experiments/sembench_movie.py
"""

from __future__ import annotations

import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from farsight import Engine, EnrichmentCounter, run_farsight, run_naive, run_offline
from farsight.strategies import run_operator_pipeline
from farsight.database import create_schema, load_rows
from farsight.schema import Predicate, Query, Relation, Schema, VirtualAttribute

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOVIE_DIR = os.path.abspath(os.path.join(ROOT, "..", "sembench", "files", "movie"))
MOVIES_CSV = os.path.join(MOVIE_DIR, "data", "sf_2000", "Movies.csv")
REVIEWS_CSV = os.path.join(MOVIE_DIR, "data", "sf_2000", "Reviews.csv")
GOLD_DIR = os.path.join(MOVIE_DIR, "query", "gold_sql")

BATCH = 64
SEED = 7
SENTIMENTS = ("POSITIVE", "NEGATIVE")
TAKEN = "taken_3"
ANT = "ant_man_and_the_wasp_quantumania"


# --------------------------------------------------------------------------- #
# Data, oracle, schema
# --------------------------------------------------------------------------- #

def load_data():
    movies = []
    with open(MOVIES_CSV) as f:
        for i, r in enumerate(csv.DictReader(f), 1):
            movies.append({"mid": i, "id": r["id"],
                           "audienceScore": float(r["audienceScore"]) if r["audienceScore"] else None})
    reviews, gold = [], {}
    with open(REVIEWS_CSV) as f:
        for i, r in enumerate(csv.DictReader(f), 1):
            s = r["scoreSentiment"]
            assert s in SENTIMENTS, f"unexpected gold label {s!r}"
            reviews.append({"rid": i, "reviewId": int(r["reviewId"]), "id": r["id"],
                            "originalScore": r["originalScore"] or None,
                            "reviewText": r["reviewText"] or None})
            gold[i] = s
    return movies, reviews, gold


def sentiment_oracle(counter, gold):
    def f(row):
        counter.record("sentiment")
        return gold[int(row["rid"])]
    return f


def build(counter, gold):
    sent = VirtualAttribute("sentiment", "REVIEWS", sentiment_oracle(counter, gold),
                            cost=1.0, domain_values=SENTIMENTS)
    reviews = Relation("REVIEWS", "rid",
                       ("rid", "reviewId", "id", "originalScore", "reviewText"), (sent,))
    movies = Relation("MOVIES", "mid", ("mid", "id", "audienceScore"))
    text_real = {("REVIEWS", "id"), ("REVIEWS", "originalScore"),
                 ("REVIEWS", "reviewText"), ("MOVIES", "id")}
    return Schema((reviews, movies)), text_real


# --------------------------------------------------------------------------- #
# Gold-SQL sanity connection (raw fully-labeled CSVs) and row normalization
# --------------------------------------------------------------------------- #

def gold_connection():
    import duckdb
    con = duckdb.connect()
    con.execute(f"CREATE TABLE Movies AS SELECT * FROM read_csv_auto('{MOVIES_CSV}', header=true)")
    con.execute(f"CREATE TABLE Reviews AS SELECT * FROM read_csv_auto('{REVIEWS_CSV}', header=true)")
    return con


def gold_sql(qid):
    with open(os.path.join(GOLD_DIR, f"{qid}.sql")) as f:
        return f.read()


def _norm_val(x):
    if x is None:
        return "NULL"
    if isinstance(x, float):
        return str(int(x)) if x.is_integer() else f"{x:.6f}"
    return str(x)


def norm_rows(rows):
    return sorted(tuple(_norm_val(x) for x in r) for r in rows)


# --------------------------------------------------------------------------- #
# Strategy runner (fresh engine per strategy; Farsight asserted == Offline)
# --------------------------------------------------------------------------- #

def run_strategies(make_engine, schema, counter, q, extra_sql=None):
    strats = (("offline", run_offline, {}), ("naive", run_naive, {}),
              ("pipeline", run_operator_pipeline, {}),
              ("farsight", run_farsight, {"batch_size": BATCH, "seed": SEED}))
    out = {}
    for name, fn, kw in strats:
        e = make_engine()
        counter.reset()
        res = fn(e, q, schema, counter, **kw)
        extra = norm_rows(e.query(extra_sql)) if extra_sql else None
        e.close()
        out[name] = {"calls": res.enrich_count, "answer": res.answer, "extra": extra}
    assert out["farsight"]["answer"] == out["offline"]["answer"], \
        f"{q.name}: Farsight answer != Offline (deterministic oracle)"
    if extra_sql:
        assert out["farsight"]["extra"] == out["offline"]["extra"], \
            f"{q.name}: Farsight pair/group answer != Offline"
    return out


def pair_sql(op, movie):
    sql = ("SELECT R1.id, R1.reviewId, R2.reviewId "
           "FROM REVIEWS R1, REVIEWS R2 "
           "WHERE R1.id = R2.id AND R1.reviewId <> R2.reviewId "
           f"AND R1.sentiment {op} R2.sentiment")
    if movie:
        sql += f" AND R1.id = '{movie}'"
    return sql


# --------------------------------------------------------------------------- #
# Query definitions
# --------------------------------------------------------------------------- #

def real_id(movie):
    return Predicate("REVIEWS", "id", "=", movie, is_virtual=False)


POSITIVE = Predicate("REVIEWS", "sentiment", "=", "POSITIVE", is_virtual=True)

QUERIES = {
    "Q1": Query("movie_q1", ("REVIEWS",), predicates=(POSITIVE,),
                select="REVIEWS.reviewId"),
    "Q2": Query("movie_q2", ("REVIEWS",), predicates=(real_id(TAKEN), POSITIVE),
                select="REVIEWS.reviewId"),
    "Q3": Query("movie_q3", ("REVIEWS",), predicates=(real_id(TAKEN), POSITIVE),
                select="COUNT(*) AS positive_review_cnt"),
    "Q4": Query("movie_q4", ("REVIEWS",), predicates=(real_id(TAKEN),),
                select=("CAST(SUM(CASE WHEN REVIEWS.sentiment = 'POSITIVE' "
                        "THEN 1 ELSE 0 END) AS FLOAT) / COUNT(*) AS positivity_ratio")),
    # Q8 enrichment: the selection that makes every taken_3 cell necessary;
    # the GROUP BY itself is computed relationally over materialized state.
    "Q8": Query("movie_q8_enrich", ("REVIEWS",), predicates=(real_id(TAKEN),),
                select="REVIEWS.sentiment"),
    "Q9": Query("movie_q9", ("REVIEWS",), predicates=(real_id(ANT),),
                select=("REVIEWS.reviewId, CAST(SPLIT_PART(REVIEWS.originalScore, "
                        "'/', 1) AS FLOAT) AS reviewScore")),
    "Q10": Query("movie_q10", ("MOVIES",), select="MOVIES.id, MOVIES.audienceScore"),
}

Q8_GROUP_SQL = ("SELECT REVIEWS.sentiment, COUNT(*) AS cnt FROM REVIEWS "
                f"WHERE REVIEWS.id = '{TAKEN}' GROUP BY REVIEWS.sentiment")


def pair_enrich_query(qid, movie):
    preds = (real_id(movie),) if movie else ()
    return Query(f"movie_{qid}_enrich", ("REVIEWS",), predicates=preds,
                 select="REVIEWS.reviewId, REVIEWS.sentiment")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    movies, reviews, gold = load_data()
    counter = EnrichmentCounter()
    schema, text_real = build(counter, gold)

    def make_engine():
        e = Engine()
        create_schema(e, schema, text_real=text_real)
        load_rows(e, schema.relation("REVIEWS"), reviews)
        load_rows(e, schema.relation("MOVIES"), movies)
        return e

    gcon = gold_connection()
    n_by_movie = {}
    for r in reviews:
        n_by_movie[r["id"]] = n_by_movie.get(r["id"], 0) + 1
    max_movie = max(n_by_movie, key=lambda m: (n_by_movie[m], m))
    n_ant, n_taken, n_all = n_by_movie[ANT], n_by_movie[TAKEN], len(reviews)
    print(f"reviews={n_all}  movies={len(movies)}  (gold-label sentiment oracle)")
    print(f"most-reviewed movie: {max_movie} (n={n_by_movie[max_movie]}); "
          f"gold pair-query movie: {ANT} (n={n_ant})")
    assert max_movie == ANT, "expected the gold pair-query movie to be the most reviewed"

    results = {}

    # ---- standard (non-pair) gold queries through the Query machinery ---- #
    standard = [
        ("Q1", QUERIES["Q1"], None,
         "selection on virtual predicate over all reviews (emitted reviewIds)",
         "structural floor: every cell provably necessary, all online strategies tie"),
        ("Q2", QUERIES["Q2"], None,
         "selection: real movie filter AND virtual sentiment predicate",
         "real-predicate pushdown: Farsight == OperatorPipeline < Naive"),
        ("Q3", QUERIES["Q3"], None,
         "COUNT(*) over real movie filter AND virtual sentiment predicate",
         "pushdown only; emitted COUNT makes every filtered cell necessary"),
        ("Q4", QUERIES["Q4"], None,
         "positivity ratio (SUM CASE / COUNT) over real movie filter",
         "pushdown only; ratio emitted in SELECT, every filtered cell necessary "
         "(emitted-cell rule); aggregate computed relationally in the final query"),
        ("Q8", QUERIES["Q8"], Q8_GROUP_SQL,
         "GROUP BY sentiment with COUNT(*) under real movie filter",
         "pushdown only; group-key emission needs every filtered cell; modeled as "
         "selection emitting sentiment, GROUP BY computed over materialized state"),
        ("Q9", QUERIES["Q9"], None,
         "real-only projection (score parsed from originalScore by SQL)",
         "no virtual attribute referenced: zero calls for every online strategy"),
        ("Q10", QUERIES["Q10"], None,
         "real-only scan of Movies",
         "no virtual attribute referenced: zero calls for every online strategy"),
    ]
    for qid, q, extra_sql, shape, lever in standard:
        out = run_strategies(make_engine, schema, counter, q, extra_sql=extra_sql)
        harness_rows = out["offline"]["extra"] if extra_sql else norm_rows(out["offline"]["answer"])
        grows = norm_rows(gcon.execute(gold_sql(qid)).fetchall())
        gold_match = harness_rows == grows
        assert gold_match, f"{qid}: harness answer differs from gold SQL over labeled CSVs"
        calls = {k: out[k]["calls"] for k in ("offline", "naive", "pipeline", "farsight")}
        results[qid] = {"shape": shape, "lever": lever, "in_fragment": True,
                        "calls": calls, "answer_rows": len(grows),
                        "exact_farsight_eq_offline": True, "gold_sql_match": True}
        print(f"\n{qid}: {shape}")
        print(f"  offline={calls['offline']}  naive={calls['naive']}  "
              f"pipeline={calls['pipeline']}  farsight={calls['farsight']}  "
              f"rows={len(grows)}  gold_match={gold_match}")

    # ---- HEADLINE: pair self-joins Q5/Q6/Q7 (+ all-movies variant) ---- #
    pair_specs = [
        ("Q5", ANT, "=", "self-join: pairs of one movie's reviews with SAME sentiment"),
        ("Q6", ANT, "<>", "self-join: pairs of one movie's reviews with OPPOSITE sentiment"),
        ("Q7", ANT, "<>", "duplicate of Q6 (gold SQL files are byte-identical)"),
        ("Q5_allmovies", None, "=",
         "Q5 with the single-movie filter dropped: same-sentiment pairs within every movie"),
    ]
    for qid, movie, op, shape in pair_specs:
        q = pair_enrich_query(qid, movie)
        psql = pair_sql(op, movie)
        out = run_strategies(make_engine, schema, counter, q, extra_sql=psql)
        n = n_by_movie[movie] if movie else n_all
        semjoin = n * (n - 1)
        # pairs the sem_join would judge after pushing ALL relational conditions
        # (movie filter / id equijoin and reviewId <>); duplicates of reviewId in
        # sf_2000 make this slightly below n*(n-1)
        cond = "R1.id = R2.id AND R1.reviewId <> R2.reviewId"
        if movie:
            cond += f" AND R1.id = '{movie}'"
        pushed = gcon.execute(
            f"SELECT COUNT(*) FROM Reviews R1, Reviews R2 WHERE {cond}").fetchone()[0]
        # gold check: Q5/Q6/Q7 gold files; the all-movies variant runs the same
        # pair SQL over the raw labeled CSVs
        if movie:
            grows = norm_rows(gcon.execute(gold_sql(qid)).fetchall())
        else:
            grows = norm_rows(gcon.execute(
                "SELECT R1.id, R1.reviewId, R2.reviewId FROM Reviews R1, Reviews R2 "
                f"WHERE {cond} AND R1.scoreSentiment {op} R2.scoreSentiment").fetchall())
        gold_match = out["farsight"]["extra"] == grows
        assert gold_match, f"{qid}: pair answer differs from gold over labeled CSVs"
        far = out["farsight"]["calls"]
        results[qid] = {
            "shape": shape, "in_fragment": True,
            "lever": "sem_join decomposition: enrich each review once, join relationally",
            "movie": movie or "ALL", "n_reviews_scanned": n,
            "calls": {"offline": out["offline"]["calls"], "naive": out["naive"]["calls"],
                      "pipeline_semjoin_pairs": semjoin, "farsight": far},
            "pipeline_semjoin_note": ("pipeline-model count: one call per ordered "
                                      "pair, n*(n-1), per the declared convention"),
            "pipeline_filter_calls_measured": out["pipeline"]["calls"],
            "semjoin_pairs_after_relational_pushdown": pushed,
            "semjoin_to_farsight_ratio": round(semjoin / far, 1),
            "answer_rows": len(grows),
            "exact_farsight_eq_offline": True, "gold_sql_match": True}
        if not movie:
            results[qid]["semjoin_pairs_no_equijoin_pushdown"] = n_all * (n_all - 1)
            results[qid]["note"] = (
                f"pushed comparator gives the equijoin to LOTUS for free "
                f"({pushed} pairs); a pure sem_join over the cross product is "
                f"{n_all * (n_all - 1)} pairs")
        print(f"\n{qid}: {shape}")
        print(f"  movie={movie or 'ALL'}  n={n}")
        print(f"  Offline                 calls={out['offline']['calls']:7d}")
        print(f"  Naive                   calls={out['naive']['calls']:7d}")
        print(f"  sem_join (LOTUS model)  pairs={semjoin:7d}  (after relational pushdown: {pushed})")
        print(f"  Farsight                calls={far:7d}  (enrich once, join relationally)")
        print(f"  pair rows={len(grows)}  exact={gold_match}  ratio={semjoin/far:.1f}x")

    gcon.close()
    return {"dataset": "SemBench movie sf_2000", "batch_size": BATCH, "seed": SEED,
            "n_reviews": n_all, "n_movies": len(movies),
            "movie_most_reviews": {"id": max_movie, "n": n_by_movie[max_movie],
                                   "note": "equals the gold pair-query movie"},
            "oracle": "gold scoreSentiment label, deterministic dict lookup, counted",
            "queries": results}


if __name__ == "__main__":
    out = main()
    rd = os.path.join(ROOT, "results")
    os.makedirs(rd, exist_ok=True)
    path = os.path.join(rd, "sembench_movie_results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {path}")
