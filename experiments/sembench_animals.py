"""SemBench ANIMALS workload (wildlife, image + audio): Farsight's HAVING-MAX
witness vs labeling every sighting, on the gold queries.

SemBench's animals scenario identifies species in camera-trap images
(ImageData: 200 rows, gold Species label) and animal calls in audio clips
(AudioData: 66 rows, gold Animal label), placed in cities. As in
sembench_medical.py the call-count comparison is structural, so the oracle is
the dataset's own gold label behind a deterministic dict lookup that records a
counted enrichment call. Strategies run on fresh engines; Farsight's answer is
asserted equal to Offline's, and composed answers are checked against the gold
SQL executed in DuckDB over the fully-labeled CSVs.

Modeling decisions (documented per the fragment rules):
  - Gold dicts are keyed by row id, not file path: one ImagePath occurs twice
    with different gold labels, so the path is not a usable key.
  - The image gold Species is multi-label text (e.g. 'IMPALA, ZEBRA') and the
    gold SQL filters with LIKE '%X%'. The fragment has no LIKE, so each
    species mention is a boolean virtual has_X in {0,1} ("does this image
    contain an X?"), derived from the gold label by the same substring test.
    One call per image per question, exactly a sem_filter's call structure.
  - Audio Animal is a single-label categorical; it is modeled as a virtual
    categorical attribute with domain_values = the 13 distinct gold labels,
    and Q2's equality predicate uses it directly. The city-existence queries
    need the HAVING-MAX witness, which requires a numeric bounded domain, so
    they use boolean is_elephant / is_monkey (gold == X), again one call per
    clip per question.
  - City existence  SELECT DISTINCT city WHERE is_X  is modeled as
    SELECT city GROUP BY city HAVING MAX(is_X) > 0 : an exact rewrite for a
    boolean is_X, and the form whose witness settles a city at its first
    sighting.
  - Gold UNION / INTERSECT across modalities (Q5, Q7, Q8, Q9) decompose into
    per-relation in-fragment subqueries run sequentially on ONE engine per
    strategy (enrichment state shared, calls summed); the final set algebra
    over the tiny city sets is client-side and involves no enrichment.
  - Q1/Q2 emit a bare COUNT over a virtual predicate: outside the fragment's
    pruning levers, every cell is necessary for an exact count. They still
    execute exactly; reported plainly as the structural floor (naive ==
    farsight). Q3/Q4/Q10 (argmax of per-city counts) and Q6 (NOT EXISTS) are
    out-of-fragment as written and are reported as such, with in-fragment
    city-membership variants run for Q3/Q4/Q10.

Run:
    From the repo root: .venv/bin/python experiments/sembench_animals.py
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
from farsight.schema import Aggregate, Predicate, Query, Relation, Schema, VirtualAttribute

ANIMALS = os.path.abspath(os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "..", "sembench", "files", "animals"))
IMG_CSV = os.path.join(ANIMALS, "data", "sf_200", "image_data.csv")
AUD_CSV = os.path.join(ANIMALS, "data", "sf_200", "audio_data.csv")
GOLD_SQL_DIR = os.path.join(ANIMALS, "query", "gold_sql")

BATCH_SIZE = 64
SEED = 7

IMG_SPECIES = ("ZEBRA", "IMPALA", "ELEPHANT", "MONKEY")   # species the queries mention
AUD_ANIMALS = ("Elephant", "Monkey")


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #

def load_data():
    img_rows, gold_species = [], {}
    with open(IMG_CSV) as f:
        for i, r in enumerate(csv.DictReader(f), start=1):
            img_rows.append({"id": i, "image_path": r["ImagePath"],
                             "city": r["City"], "station_id": r["StationID"]})
            gold_species[i] = r["Species"]
    aud_rows, gold_animal = [], {}
    with open(AUD_CSV) as f:
        for i, r in enumerate(csv.DictReader(f), start=1):
            aud_rows.append({"id": i, "audio_path": r["AudioPath"],
                             "city": r["City"], "station_id": r["StationID"]})
            gold_animal[i] = r["Animal"]
    return img_rows, gold_species, aud_rows, gold_animal


def bool_oracle(counter, attr, gold, test):
    """Gold-label deterministic oracle for a boolean virtual attribute."""
    def f(row):
        counter.record(attr)
        return 1.0 if test(gold[row["id"]]) else 0.0
    return f


def label_oracle(counter, attr, gold):
    """Gold-label deterministic oracle for the categorical audio Animal."""
    def f(row):
        counter.record(attr)
        return gold[row["id"]]
    return f


def build_schema(counter, gold_species, gold_animal):
    img_virtual = tuple(
        VirtualAttribute(f"has_{sp.lower()}", "IMAGEDATA",
                         bool_oracle(counter, f"has_{sp.lower()}", gold_species,
                                     lambda lbl, sp=sp: sp in lbl),
                         cost=1.0, domain_min=0.0, domain_max=1.0)
        for sp in IMG_SPECIES)
    animal_domain = tuple(sorted(set(gold_animal.values())))
    aud_virtual = (
        VirtualAttribute("animal", "AUDIODATA",
                         label_oracle(counter, "animal", gold_animal),
                         cost=1.0, domain_values=animal_domain),
    ) + tuple(
        VirtualAttribute(f"is_{an.lower()}", "AUDIODATA",
                         bool_oracle(counter, f"is_{an.lower()}", gold_animal,
                                     lambda lbl, an=an: lbl == an),
                         cost=1.0, domain_min=0.0, domain_max=1.0)
        for an in AUD_ANIMALS)
    image = Relation("IMAGEDATA", "id", ("id", "image_path", "city", "station_id"),
                     img_virtual)
    audio = Relation("AUDIODATA", "id", ("id", "audio_path", "city", "station_id"),
                     aud_virtual)
    text_real = {(r, c) for r in ("IMAGEDATA", "AUDIODATA")
                 for c in ("image_path", "audio_path", "city", "station_id")}
    return Schema((image, audio)), text_real


# --------------------------------------------------------------------------- #
# In-fragment query builders
# --------------------------------------------------------------------------- #

def count_q(name, rel, attr, value):
    """Bare COUNT over one virtual predicate (Q1/Q2 structural floor)."""
    return Query(name, (rel,),
                 predicates=(Predicate(rel, attr, "=", value, is_virtual=True),),
                 select="COUNT(*)")


def membership_q(name, rel, attr, keys=("city",)):
    """Which groups have at least one X:
    SELECT keys GROUP BY keys HAVING MAX(has_X) > 0 (boolean has_X)."""
    return Query(name, (rel,),
                 aggregate=Aggregate(rel, keys, "MAX", attr, ">", 0.0, True),
                 select="DISTINCT " + ", ".join(f"{rel}.{k}" for k in keys))


def emit_map_q(name, rel, attr):
    """Emit (city, attr) for every row: an emitted map, so every referenced cell
    is provably necessary (naive == farsight == the structural floor). Used for
    an out-of-fragment non-monotone query whose exact answer needs every cell."""
    return Query(name, (rel,), select=f"{rel}.city, {rel}.{attr}")


def flag_cities(rows):
    """Cities with at least one true boolean flag, from emitted (city, flag) rows."""
    return frozenset(c for (c, f) in rows if float(f) >= 1.0)


# --------------------------------------------------------------------------- #
# Strategy runner over a plan (a sequence of subqueries on one engine)
# --------------------------------------------------------------------------- #

STRATEGIES = (
    ("offline", run_offline, {}),
    ("naive", run_naive, {}),
    ("pipeline", run_operator_pipeline, {}),
    ("farsight", run_farsight, {"batch_size": BATCH_SIZE, "seed": SEED}),
)


def run_plan(make_engine, schema, counter, queries):
    """Run every strategy on a fresh engine; within a strategy the subqueries
    share the engine (enrichment state persists), and calls are summed."""
    out = {}
    for sname, fn, kw in STRATEGIES:
        engine = make_engine()
        results = []
        for q in queries:
            counter.reset()
            results.append(fn(engine, q, schema, counter, **kw))
        engine.close()
        out[sname] = results
    return out


def totals(results):
    return sum(r.enrich_count for r in results)


def merged_counts(results):
    out = {}
    for r in results:
        for k, v in r.counts.items():
            out[k] = out.get(k, 0) + v
    return out


def city_set(answer):
    return frozenset(t[0] for t in answer)


def js_answer(ans):
    """JSON-friendly composed answer: a set of cities / key tuples, or a scalar."""
    if isinstance(ans, frozenset):
        return sorted(list(t) if isinstance(t, tuple) else t for t in ans)
    return ans


# --------------------------------------------------------------------------- #
# Gold SQL over the fully-labeled CSVs (DuckDB)
# --------------------------------------------------------------------------- #

def gold_answers():
    import duckdb
    con = duckdb.connect()
    con.execute(f"CREATE TABLE ImageData AS SELECT * FROM read_csv_auto('{IMG_CSV}')")
    con.execute(f"CREATE TABLE AudioData AS SELECT * FROM read_csv_auto('{AUD_CSV}')")
    out = {}
    for i in range(1, 11):
        with open(os.path.join(GOLD_SQL_DIR, f"Q{i}.sql")) as f:
            out[f"Q{i}"] = con.execute(f.read()).fetchall()
    con.close()
    return out


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    for path in (IMG_CSV, AUD_CSV, GOLD_SQL_DIR):
        if not os.path.exists(path):
            raise SystemExit(f"BLOCKED: missing {path}")

    img_rows, gold_species, aud_rows, gold_animal = load_data()
    counter = EnrichmentCounter()
    schema, text_real = build_schema(counter, gold_species, gold_animal)

    def make_engine():
        e = Engine()
        create_schema(e, schema, text_real=text_real)
        load_rows(e, schema.relation("IMAGEDATA"), img_rows)
        load_rows(e, schema.relation("AUDIODATA"), aud_rows)
        return e

    gold = gold_answers()
    n_cells = 4 * len(img_rows) + 3 * len(aud_rows)
    print(f"images={len(img_rows)}  audio={len(aud_rows)}  "
          f"virtual cells={n_cells}  (gold-label oracle, batch={BATCH_SIZE}, seed={SEED})")
    print("NOTE: run_offline enriches every virtual cell of the declared schema, "
          "so its count is the full-DB constant for every query.\n")

    report = {"dataset": "sembench-animals sf_200", "batch_size": BATCH_SIZE,
              "seed": SEED, "rows": {"IMAGEDATA": len(img_rows), "AUDIODATA": len(aud_rows)},
              "virtual_cells": n_cells, "queries": {}}

    # ---- reusable subqueries ----
    m_img_zebra = membership_q("img_zebra_cities", "IMAGEDATA", "has_zebra")
    m_img_impala = membership_q("img_impala_cities", "IMAGEDATA", "has_impala")
    m_img_elephant = membership_q("img_elephant_cities", "IMAGEDATA", "has_elephant")
    m_img_monkey = membership_q("img_monkey_cities", "IMAGEDATA", "has_monkey")
    m_aud_elephant = membership_q("aud_elephant_cities", "AUDIODATA", "is_elephant")
    m_aud_monkey = membership_q("aud_monkey_cities", "AUDIODATA", "is_monkey")

    def record(qid, plan, compose, gold_set, in_fragment, shape, note, floor=False):
        """Run all strategies on a plan, assert exactness, record the entry."""
        runs = run_plan(make_engine, schema, counter, plan)
        # every subquery: Farsight answer == Offline answer (deterministic oracle)
        for off_r, far_r in zip(runs["offline"], runs["farsight"]):
            assert far_r.answer == off_r.answer, \
                f"{qid}/{far_r.strategy}: {far_r.answer} != {off_r.answer}"
        ans = compose([r.answer for r in runs["farsight"]])
        ans_off = compose([r.answer for r in runs["offline"]])
        assert ans == ans_off, f"{qid}: composed farsight != composed offline"
        assert ans == gold_set, f"{qid}: {ans!r} != gold {gold_set!r}"
        if floor:
            assert totals(runs["naive"]) == totals(runs["farsight"]), \
                f"{qid}: structural floor must have naive == farsight"
        calls = {s: totals(runs[s]) for s, _, _ in STRATEGIES}
        entry = {"in_fragment": in_fragment, "shape": shape, "note": note,
                 "exact": True, "calls": calls,
                 "farsight_per_attr": merged_counts(runs["farsight"]),
                 "farsight_iterations": sum(r.iterations for r in runs["farsight"]),
                 "answer": js_answer(ans)}
        report["queries"][qid] = entry
        print(f"{qid:5s} offline={calls['offline']:4d} naive={calls['naive']:4d} "
              f"pipeline={calls['pipeline']:4d} farsight={calls['farsight']:4d}  "
              f"exact=True  {shape}")
        return entry

    def record_oof(qid, shape, note, variant=None):
        report["queries"][qid] = {"in_fragment": False, "shape": shape, "note": note,
                                  "gold_answer": sorted(map(list, gold[qid])),
                                  **({"variant": variant} if variant else {})}
        print(f"{qid:5s} OUT-OF-FRAGMENT ({shape})"
              + (f"  -> in-fragment variant {variant}" if variant else ""))

    # ---- Q1 / Q2: bare COUNT over a virtual predicate (structural floor) ----
    record("Q1", [count_q("q1", "IMAGEDATA", "has_zebra", 1)],
           lambda a: a[0][0][0], gold["Q1"][0][0], in_fragment=False,
           shape="emitted COUNT over virtual predicate",
           note="Structural floor: every cell is necessary for an exact count; "
                "executes exactly with naive == farsight. LIKE '%ZEBRA%' modeled "
                "as boolean has_zebra.", floor=True)
    record("Q2", [count_q("q2", "AUDIODATA", "animal", "Elephant")],
           lambda a: a[0][0][0], gold["Q2"][0][0], in_fragment=False,
           shape="emitted COUNT over virtual predicate",
           note="Structural floor over the categorical animal attribute "
                "(equality, as in the gold SQL); naive == farsight.", floor=True)

    # ---- Q3 / Q4 / Q10: argmax of per-city counts (out-of-fragment) + variants ----
    # gold sets for the in-fragment membership variants, from the labeled CSVs
    import duckdb
    con = duckdb.connect()
    con.execute(f"CREATE TABLE ImageData AS SELECT * FROM read_csv_auto('{IMG_CSV}')")
    con.execute(f"CREATE TABLE AudioData AS SELECT * FROM read_csv_auto('{AUD_CSV}')")

    def g_cities(sql):
        return frozenset(t[0] for t in con.execute(sql).fetchall())

    g_zebra_cities = g_cities("SELECT DISTINCT city FROM ImageData WHERE Species LIKE '%ZEBRA%'")
    g_aud_elephant_cities = g_cities("SELECT DISTINCT city FROM AudioData WHERE Animal = 'Elephant'")
    g_zebra_stations = frozenset((t[0], t[1]) for t in con.execute(
        "SELECT DISTINCT city, stationID FROM ImageData WHERE Species LIKE '%ZEBRA%'").fetchall())
    con.close()

    runs_note = ("In-fragment city-membership variant: GROUP BY city "
                 "HAVING MAX(has_X) > 0; one witness sighting settles a city.")

    record_oof("Q3", "argmax of per-group COUNT (CTE + scalar-subquery MAX)",
               "Emitted per-city counts are outside the fragment; an exact answer "
               "labels every image (floor = 200).", variant="Q3v")
    record("Q3v", [m_img_zebra], lambda a: city_set(a[0]), g_zebra_cities,
           in_fragment=True, shape="GROUP BY city HAVING MAX(has_zebra) > 0",
           note=runs_note)
    # the gold argmax city must be among the membership cities
    assert frozenset(t[0] for t in gold["Q3"]) <= g_zebra_cities

    record_oof("Q4", "argmax of per-group COUNT (CTE + scalar-subquery MAX)",
               "Out-of-fragment as written; exact answer labels every clip "
               "(floor = 66).", variant="Q4v")
    record("Q4v", [m_aud_elephant], lambda a: city_set(a[0]), g_aud_elephant_cities,
           in_fragment=True, shape="GROUP BY city HAVING MAX(is_elephant) > 0",
           note=runs_note + " Savings are small here because the mandated "
                "batch_size=64 covers nearly all 66 clips in the first batch "
                "before the witness can prune (batch granularity, not a witness "
                "failure).")
    assert frozenset(t[0] for t in gold["Q4"]) <= g_aud_elephant_cities

    # ---- Q5: cities with elephant images OR elephant audio (cross-modal UNION) ----
    record("Q5", [m_img_elephant, m_aud_elephant],
           lambda a: city_set(a[0]) | city_set(a[1]),
           frozenset(t[0] for t in gold["Q5"]), in_fragment=True,
           shape="UNION of two per-relation HAVING-MAX memberships",
           note="Gold UNION across modalities decomposed into two in-fragment "
                "subqueries on one engine; answers unioned client-side, calls "
                "summed. No image contains ELEPHANT, so the image arm must "
                "enrich all 200 cells to prove absence (exactness, not waste).")

    # ---- Q6: NOT EXISTS anti-join (monkey image AND NOT monkey audio) ----
    # Non-monotone, so it is outside the conjunctive monotone fragment and Farsight
    # has no in-fragment plan. Its honest fallback materializes every referenced
    # cell (both sides emitted as maps, the structural floor) and evaluates the
    # anti-join relationally, tying Naive exactly (never worse than baseline).
    # RUN and asserted faithful: composed answer == gold == offline.
    record("Q6", [emit_map_q("q6_img_monkey", "IMAGEDATA", "has_monkey"),
                  emit_map_q("q6_aud_monkey", "AUDIODATA", "is_monkey")],
           lambda a: flag_cities(a[0]) - flag_cities(a[1]),
           frozenset(t[0] for t in gold["Q6"]), in_fragment=False,
           shape="NOT EXISTS anti-join (monkey image AND NOT monkey audio)",
           note="Non-monotone (NOT EXISTS): out of the monotone fragment, so "
                "Farsight materializes all referenced cells = Naive cost and "
                "evaluates the anti-join relationally. A faithful tie with Naive: "
                "the honest never-worse-than-baseline case.", floor=True)

    # ---- Q7: cities with zebra AND impala images (INTERSECT, same relation) ----
    record("Q7", [m_img_zebra, m_img_impala],
           lambda a: city_set(a[0]) & city_set(a[1]),
           frozenset(t[0] for t in gold["Q7"]), in_fragment=True,
           shape="conjunction of two HAVING-MAX memberships (gold INTERSECT)",
           note="Gold INTERSECT of two selections rewritten as the conjunctive "
                "equivalent: the Query model carries one aggregate, so the two "
                "HAVING-MAX memberships run on one engine and the city sets are "
                "intersected client-side.")

    # ---- Q8: (elephant in either modality) AND (monkey in either modality) ----
    record("Q8", [m_img_elephant, m_aud_elephant, m_img_monkey, m_aud_monkey],
           lambda a: (city_set(a[0]) | city_set(a[1])) & (city_set(a[2]) | city_set(a[3])),
           frozenset(t[0] for t in gold["Q8"]), in_fragment=True,
           shape="(UNION) INTERSECT (UNION) of four HAVING-MAX memberships",
           note="Four in-fragment per-modality memberships on one engine; "
                "set algebra client-side, calls summed.")

    # ---- Q9: cities with monkey images AND monkey audio ----
    record("Q9", [m_img_monkey, m_aud_monkey],
           lambda a: city_set(a[0]) & city_set(a[1]),
           frozenset(t[0] for t in gold["Q9"]), in_fragment=True,
           shape="conjunction of two HAVING-MAX memberships (gold INTERSECT)",
           note="Cross-modal INTERSECT decomposed as in Q7.")

    # ---- Q10: argmax (city, station) zebra counts + membership variant ----
    record_oof("Q10", "argmax of per-(city, station) COUNT",
               "Out-of-fragment as written (floor = 200).", variant="Q10v")
    record("Q10v", [membership_q("zebra_stations", "IMAGEDATA", "has_zebra",
                                 keys=("city", "station_id"))],
           lambda a: frozenset(a[0]), g_zebra_stations, in_fragment=True,
           shape="GROUP BY city, station_id HAVING MAX(has_zebra) > 0",
           note=runs_note + " Two group keys: a (city, station) pair is settled "
                "by its first zebra.")
    assert frozenset((t[0], t[1]) for t in gold["Q10"]) <= g_zebra_stations

    return report


if __name__ == "__main__":
    out = main()
    rd = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    os.makedirs(rd, exist_ok=True)
    path = os.path.join(rd, "sembench_animals_results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote results/sembench_animals_results.json")
