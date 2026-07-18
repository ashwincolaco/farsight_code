"""SemBench ecomm binary semantic joins (Q8, Q9): the two out-of-fragment pair
queries run via the Section-4 direct-binary fallback, with a gold-label counting
stub.

sembench_ecomm.py classifies Q8 and Q9 OUT-OF-FRAGMENT: Q8's gold collapses the
text-to-image semantic join to identity pairs behind a REAL length filter, and
Q9 needs the cross-relation inequality ``id1 != id2`` that the Query model's
JoinEdge (equality only) / Predicate (column vs constant) cannot express. Both
are genuine binary semantic predicates, so we run them the way the paper's
Section-4 fallback prescribes: ``farsight.binary.run_direct_binary`` calls the
binary model once per post-real-filter survivor pair. No decomposition, no unary
attributes. This is the honest "never worse than baseline" case: Farsight ties
the operator-pipeline baseline (both push the relation-local real predicates) and
both are far below the naive all-pairs sem_join.

Every model call is a counted deterministic gold-label lookup (no inference); the
answer is asserted equal to the benchmark's own ``ground_truth`` SQL
(files/ecomm/queries/q8.toml, q9.toml) executed over the labeled parquet, which
IS the materialize-everything (Offline) exact result. So answer == gold ==
offline, and farsight_calls == pipeline_calls <= naive_calls.

Gold-label binary oracles (the physical facts a real image/text model would
infer, read from the labeled columns):
  Q8  fits(styles s, image m) := s.id == m.id
      Each product has exactly one image keyed by the same id (verified: the id
      sets are equal), so "the image fits the (>=3000-char) product description"
      is true iff m is s's own image. The benchmark ground_truth confirms it: the
      exact result is the identity pairs id||'-'||id over long-description
      products.
  Q9  same(p1, p2) := p1.id != p2.id
                      AND articleType(p1) == articleType(p2)
                      AND baseColour(p1)  == baseColour(p2)
      "same object category and same dominant surface colour, different product",
      exactly the ground_truth SQL surrogate (same articleType and baseColour).

Real predicates pushed under the binary call (per side):
  Q8: character_length(description) >= 3000 on styles (left); none on images.
  Q9: baseColour IN (6 colours) AND colour1='' AND colour2='' AND price<800 on
      both self-join copies.

Counts (n_L, n_R = full table sizes; s_L, s_R = post-real-filter survivors):
  naive     = n_L * n_R      LOTUS sem_join over the full cross product (no
                             pushdown); reported structurally, not executed.
  pipeline  = s_L * s_R      operator-ordering pushes the relation-local reals.
  farsight  = s_L * s_R      run_direct_binary (executed); == pipeline <= naive.

Run:
    .venv/bin/python experiments/sembench_ecomm_binary.py
"""

from __future__ import annotations

import json
import os
import sys
import tomllib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import duckdb

from farsight import binary as B
from farsight.engine import Engine
from farsight.enrichment import EnrichmentCounter
from farsight.database import create_schema, load_rows
from farsight.schema import BinaryPredicate, Decomposition, Relation, Schema

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ECOMM = os.path.abspath(os.path.join(ROOT, "..", "sembench", "files", "ecomm"))
SF_DIR = os.path.join(ECOMM, "data", "sf_4000")
STYLES_PQ = os.path.join(SF_DIR, "styles_details.parquet")
IMAGE_PQ = os.path.join(SF_DIR, "image_mapping.parquet")
QUERIES_DIR = os.path.join(ECOMM, "queries")

Q9_COLOURS = ("Black", "Blue", "Red", "White", "Orange", "Green")


# --------------------------------------------------------------------------- #
# Data loading (labeled parquet -> in-memory rows with the gold-label columns)
# --------------------------------------------------------------------------- #

def load_styles():
    con = duckdb.connect()
    cur = con.execute(f"""
        SELECT id,
               CAST(price AS DOUBLE) AS price,
               COALESCE(character_length(productDescriptors.description.value), 0) AS desc_len,
               baseColour AS base_colour,
               colour1, colour2,
               articleType.typeName AS atype
        FROM read_parquet('{STYLES_PQ}')
    """)
    names = [d[0] for d in cur.description]
    rows = [dict(zip(names, r)) for r in cur.fetchall()]
    for r in rows:
        r["id"] = int(r["id"])
        r["desc_len"] = int(r["desc_len"])
    con.close()
    return rows


def load_images():
    con = duckdb.connect()
    ids = con.execute(f"SELECT id FROM read_parquet('{IMAGE_PQ}')").fetchall()
    con.close()
    return [{"id": int(i[0])} for i in ids]


# --------------------------------------------------------------------------- #
# Gold SQL (the benchmark's own ground_truth, from the query toml)
# --------------------------------------------------------------------------- #

def gold_answer(qid):
    with open(os.path.join(QUERIES_DIR, f"{qid.lower()}.toml"), "rb") as f:
        sql = tomllib.load(f)["definition"]["ground_truth"]
    sql = sql.replace("read_parquet('styles_details.parquet')",
                      f"read_parquet('{STYLES_PQ}')")
    con = duckdb.connect()
    rows = con.execute(sql).fetchall()
    con.close()
    return sorted(str(r[0]) for r in rows)


# --------------------------------------------------------------------------- #
# Q8: text-to-image join -> identity pairs behind a real length filter
# --------------------------------------------------------------------------- #

def run_q8(styles, images):
    counter = EnrichmentCounter()

    def fits(s, m):
        counter.record("fits")
        return int(s["id"]) == int(m["id"])

    binp = BinaryPredicate("fits", "STYLES", "IMAGES", fits)
    styles_rel = Relation("STYLES", "id", ("id", "desc_len"))
    images_rel = Relation("IMAGES", "id", ("id",))
    schema = Schema((styles_rel, images_rel))
    decomp = Decomposition(binp, (), (), ())

    e = Engine()
    create_schema(e, schema)
    load_rows(e, styles_rel, styles)
    load_rows(e, images_rel, images)

    n_L, n_R = len(styles), len(images)
    s_L = e.query_one_column("SELECT id FROM STYLES WHERE desc_len >= 3000")
    n_surv_L, n_surv_R = len(s_L), n_R  # images carry no real predicate

    far = B.run_direct_binary(e, decomp, schema, counter,
                              left_where="desc_len >= 3000", right_where="1 = 1")
    e.close()

    answer = sorted(f"{lk}-{rk}" for (lk, rk) in far.answer)
    naive = n_L * n_R
    pipeline = n_surv_L * n_surv_R
    return dict(qid="Q8", answer=answer, farsight=far.enrich_count,
                pipeline=pipeline, naive=naive,
                surv_left=n_surv_L, surv_right=n_surv_R, full_left=n_L, full_right=n_R)


# --------------------------------------------------------------------------- #
# Q9: image-to-image self-join (same category + same colour, distinct products)
# --------------------------------------------------------------------------- #

Q9_REAL = ("base_colour IN ('Black', 'Blue', 'Red', 'White', 'Orange', 'Green') "
           "AND colour1 = '' AND colour2 = '' AND price < 800")


def run_q9(styles):
    counter = EnrichmentCounter()

    def same(p1, p2):
        counter.record("same")
        return (int(p1["id"]) != int(p2["id"])
                and p1["atype"] == p2["atype"]
                and p1["base_colour"] == p2["base_colour"])

    binp = BinaryPredicate("same", "P1", "P2", same)
    cols = ("id", "atype", "base_colour", "colour1", "colour2", "price")
    p1 = Relation("P1", "id", cols)
    p2 = Relation("P2", "id", cols)
    schema = Schema((p1, p2))
    decomp = Decomposition(binp, (), (), ())
    text_real = {(r, c) for r in ("P1", "P2")
                 for c in ("atype", "base_colour", "colour1", "colour2")}

    e = Engine()
    create_schema(e, schema, text_real=text_real)
    load_rows(e, p1, styles)
    load_rows(e, p2, styles)

    n = len(styles)
    surv = e.query_one_column(f"SELECT id FROM P1 WHERE {Q9_REAL}")
    n_surv = len(surv)

    far = B.run_direct_binary(e, decomp, schema, counter,
                              left_where=Q9_REAL, right_where=Q9_REAL)
    e.close()

    answer = sorted(f"{lk}-{rk}" for (lk, rk) in far.answer)
    naive = n * n
    pipeline = n_surv * n_surv
    return dict(qid="Q9", answer=answer, farsight=far.enrich_count,
                pipeline=pipeline, naive=naive,
                surv_left=n_surv, surv_right=n_surv, full_left=n, full_right=n)


# --------------------------------------------------------------------------- #
# Main: run, self-verify (faithful + never-worse), record
# --------------------------------------------------------------------------- #

def verify(res):
    gold = gold_answer(res["qid"])
    # answer == gold == offline (the ground_truth SQL is the materialize-all exact
    # result over the whole labeled table).
    assert res["answer"] == gold, (
        f"{res['qid']}: farsight answer != gold ground_truth SQL "
        f"({len(res['answer'])} vs {len(gold)} rows)")
    # farsight == pipeline (both push the relation-local real predicates); the
    # executed run_direct_binary count must equal s_L * s_R exactly.
    assert res["farsight"] == res["pipeline"] == res["surv_left"] * res["surv_right"], \
        f"{res['qid']}: farsight {res['farsight']} != pipeline {res['pipeline']}"
    # never worse than baseline: farsight <= naive all-pairs sem_join.
    assert res["farsight"] <= res["naive"], \
        f"{res['qid']}: farsight {res['farsight']} > naive {res['naive']}"
    res["gold_rows"] = len(gold)
    res["faithful"] = True
    res["le_baseline"] = True
    return res


def main():
    for p in (STYLES_PQ, IMAGE_PQ):
        if not os.path.exists(p):
            raise SystemExit(f"missing {p}")
    styles = load_styles()
    images = load_images()
    # every product has its own image, keyed by the same id (Q8's identity gold)
    style_ids = {r["id"] for r in styles}
    image_ids = {r["id"] for r in images}
    assert style_ids == image_ids, "styles/images id sets differ (Q8 identity gold)"
    print(f"styles={len(styles)}  images={len(images)}  (labeled sf_4000 parquet, "
          f"gold-label binary oracle)")

    results = [verify(run_q8(styles, images)), verify(run_q9(styles))]

    print(f"\n{'qid':>4} {'farsight':>10} {'pipeline':>10} {'naive':>12} "
          f"{'rows':>6} {'faithful':>9} {'<=base':>7}")
    for r in results:
        print(f"{r['qid']:>4} {r['farsight']:>10} {r['pipeline']:>10} {r['naive']:>12} "
              f"{r['gold_rows']:>6} {str(r['faithful']):>9} {str(r['le_baseline']):>7}")

    for r in results:
        r.pop("answer")  # keep the json compact; counts + flags are what matters
    return dict(
        dataset="SemBench ecomm (Fashion Product Images) sf_4000, binary joins",
        oracle="gold-label deterministic binary predicate, counted per pair, no inference",
        path="farsight.binary.run_direct_binary (Section-4 direct-binary fallback)",
        n_styles=len(styles), n_images=len(images), queries=results)


if __name__ == "__main__":
    out = main()
    rd = os.path.join(ROOT, "results")
    os.makedirs(rd, exist_ok=True)
    path = os.path.join(rd, "sembench_ecomm_binary_results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {os.path.relpath(path, ROOT)}")
