"""SemBench e-commerce workload (Fashion Product Images): Farsight vs the
baselines on the gold queries, with a gold-label deterministic oracle.

SemBench's ecomm scenario asks semantic questions (brand, category, colour,
attributes) over product titles, descriptions, and images. Every gold
ground-truth query is a plain SQL query over ``styles_details.parquet``, whose
columns (brandName, articleType, baseColour, articleAttributes, ...) ARE the
gold labels for those semantic questions. As in sembench_medical.py, the
call-count comparison is structural: it depends on how many per-row semantic
calls each strategy issues, not on what a model would answer. So each semantic
attribute is a virtual attribute whose oracle is a counted dict lookup of the
row's own gold label, and exactness (Farsight == Offline == gold SQL) is
asserted per query.

Data: the official SemBench pipeline (scenario/ecomm/download.py) over the
Kaggle "fashion-product-images-dataset" archive, sampled with the repo's own
sampler (seed 12345600) at scale factor 4000, the largest official ecomm scale
(metrics/across_system_2.5flash_sf4000). Images are not needed: the oracle
stands in for the image/text model. UNION-dedup of the pinned solution rows
leaves 3,994 distinct products.

Query classification (14 gold queries):
  IN-FRAGMENT (run here): Q1, Q2 (conjunctive virtual filters), Q3 (emitted
    full-table map: structural floor), Q4 (emitted map + IN-prefilter on the
    same attribute: structural floor; IN rewritten, see below), Q5/Q6
    (virtual filter + emitted map; Q6 is structurally identical to Q5 under
    gold labels, the modality only changes the oracle's input), Q7 (self-join
    on two virtual equijoin keys under a real price filter), Q10/Q11
    (multi-way joins on virtual keys with virtual selections), Q12 (virtual
    filter + emitted map), Q13 (eight-conjunct virtual selection), Q14 (the
    gold SQL collapses the benchmark's semantic join + per-group ranking to a
    conjunctive selection; we model the gold SQL).
  IN-list rewrite: ``A IN (v1..vk)`` over a virtual categorical attribute is a
    disjunction, outside the conjunctive fragment as written. Over an honestly
    declared finite domain it is exactly equivalent to the conjunction of
    ``A != u`` for every u in the domain complement, which IS in the fragment;
    Q4, Q10, Q11, Q13 are modeled that way (noted per query). Call counts are
    unaffected: all conjuncts reference the same attribute, so necessity per
    row is identical to native IN support. Q12's IN spans 2 of 341 brands; the
    same rewrite applies and is used (339 conjuncts), noted as the surface
    form furthest from the gold SQL.
  OUT-OF-FRAGMENT (classified, not run): Q8 (binary semantic join whose gold
    collapses to an identity join behind a REAL length filter: no unary
    virtual reference remains, nothing to count; meaningful only via the
    Section-4 binary-decomposition machinery), Q9 (self-join requiring the
    cross-relation inequality p1.id != p2.id, not expressible as JoinEdge
    equality or column-vs-constant predicates).

Self-joins (Q7, Q10, Q11) load independent relation copies; enrichment calls
are counted per copy for every strategy alike (a cross-scan cache would
rescale all strategies equally). The core keys per-attribute probe state by
attribute NAME, so relation copies carry per-copy attribute names
(``sh_brand``, ``lo_brand``, ...) mapped to the same gold field.

Run:
    .venv/bin/python experiments/sembench_ecomm.py
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import duckdb

from farsight import Engine, EnrichmentCounter, run_farsight, run_naive, run_offline
from farsight.strategies import run_operator_pipeline
from farsight.database import create_schema, load_rows
from farsight.schema import JoinEdge, Predicate, Query, Relation, Schema, VirtualAttribute

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SF_DIR = os.path.abspath(os.path.join(
    ROOT, "..", "sembench", "files", "ecomm", "data", "sf_4000"))
PARQUET = os.path.join(SF_DIR, "styles_details.parquet")

BATCH_SIZE = 64
SEED = 7

CAT_FIELDS = ("brand", "brand_lower", "article_type", "master_category",
              "master_lower", "sub_category", "base_colour", "gender",
              "usage", "season")
BOOL_FIELDS = ("has_yellow", "has_silver", "sleeve_short", "neck_round",
               "pattern_striped")

GOLD_SQL = f"""
SELECT id, price,
  brandName AS brand,
  lower(brandName) AS brand_lower,
  articleType.typeName AS article_type,
  masterCategory.typeName AS master_category,
  lower(masterCategory.typeName) AS master_lower,
  subCategory.typeName AS sub_category,
  baseColour AS base_colour,
  gender, usage, season,
  COALESCE(list_contains([baseColour, colour1, colour2], 'Yellow'), false) AS has_yellow,
  COALESCE(list_contains([baseColour, colour1, colour2], 'Silver'), false) AS has_silver,
  COALESCE('Short Sleeves' IN articleAttributes['Sleeve Length'], false) AS sleeve_short,
  COALESCE('Round Neck' IN articleAttributes['Neck'], false) AS neck_round,
  COALESCE('Striped' IN articleAttributes['Pattern'], false) AS pattern_striped
FROM read_parquet('{PARQUET}')
"""


def load_gold():
    con = duckdb.connect()
    cur = con.execute(GOLD_SQL)
    names = [d[0] for d in cur.description]
    gold, rows = {}, []
    for rec in cur.fetchall():
        d = dict(zip(names, rec))
        pid = int(d["id"])
        for b in BOOL_FIELDS:
            d[b] = 1.0 if d[b] else 0.0
        gold[pid] = d
        rows.append({"id": pid, "price": float(d["price"])})
    con.close()
    domains = {f: tuple(sorted({g[f] for g in gold.values()})) for f in CAT_FIELDS}
    return rows, gold, domains


def gold_oracle(counter, gold, rel, field):
    key = f"{rel}.{field}"

    def f(row):
        counter.record(key)
        return gold[row["id"]][field]
    return f


def build_schema(counter, gold, domains, rel_fields):
    """rel_fields: {relation_name: (spec, ...)} where spec is a gold field name
    or an (attr_name, gold_field) pair for self-join copies. Attribute names
    must be unique across the whole schema: run_farsight keys its per-attribute
    probe state by attribute name."""
    rels, seen = [], set()
    for rname, fields in rel_fields.items():
        attrs = []
        for spec in fields:
            name, f = spec if isinstance(spec, tuple) else (spec, spec)
            assert name not in seen, f"duplicate attribute name {name!r}"
            seen.add(name)
            kw = (dict(domain_min=0.0, domain_max=1.0) if f in BOOL_FIELDS
                  else dict(domain_values=domains[f]))
            attrs.append(VirtualAttribute(
                name, rname, gold_oracle(counter, gold, rname, f), cost=1.0, **kw))
        rels.append(Relation(rname, "id", ("id", "price"), tuple(attrs)))
    return Schema(tuple(rels))


def vp(rel, col, op, value):
    return Predicate(rel, col, op, value, is_virtual=True)


def rp(rel, col, op, value):
    return Predicate(rel, col, op, value, is_virtual=False)


def in_complement(domains, rel, field, allowed, attr=None):
    """A IN allowed  ==  AND_{u in dom \\ allowed} A != u  (exact over the
    declared finite domain; counts identical to native IN support). ``attr``
    is the (possibly per-copy renamed) column; ``field`` names the domain."""
    return tuple(vp(rel, attr or field, "!=", u)
                 for u in domains[field] if u not in allowed)


def specs(domains):
    P = "PRODUCTS"
    gt = lambda sql: sql.replace("read_parquet('styles_details.parquet')",
                                 f"read_parquet('{PARQUET}')")
    out = []

    out.append(dict(
        qid="Q1", lever="co-predicate pruning (2 virtual conjuncts)",
        rel_fields={P: ("article_type", "brand")},
        query=Query("ecomm_q1", (P,), predicates=(
            vp(P, "article_type", "=", "Backpacks"),
            vp(P, "brand", "=", "Reebok")), select=f"{P}.id"),
        gold=gt("select id from read_parquet('styles_details.parquet') "
                "where articleType.typeName = 'Backpacks' and brandName = 'Reebok'"),
        note="SEM_FILTER 'backpack from Reebok' = article_type AND brand."))

    out.append(dict(
        qid="Q2", lever="co-predicate pruning (3 virtual conjuncts, image)",
        rel_fields={P: ("article_type", "has_yellow", "has_silver")},
        query=Query("ecomm_q2", (P,), predicates=(
            vp(P, "article_type", "=", "Sports Shoes"),
            vp(P, "has_yellow", "=", 1),
            vp(P, "has_silver", "=", 1)), select=f"{P}.id"),
        gold=gt("select id from read_parquet('styles_details.parquet') "
                "where articleType.typeName = 'Sports Shoes' "
                "and list_has_all([baseColour, colour1, colour2], ['Yellow', 'Silver'])"),
        note="list_has_all gold = has_yellow AND has_silver booleans."))

    out.append(dict(
        qid="Q3", lever="none: emitted full-table map (structural floor)",
        floor=True,
        rel_fields={P: ("brand",)},
        query=Query("ecomm_q3", (P,), select=f"{P}.id, {P}.brand"),
        gold=gt("SELECT id, brandName AS category FROM read_parquet('styles_details.parquet')"),
        note="Every brand cell is emitted, so every cell is provably necessary; "
             "naive == farsight is the floor."))

    out.append(dict(
        qid="Q4", lever="none: emitted map + IN-prefilter on the same attribute "
                        "(structural floor)",
        floor=True,
        rel_fields={P: ("base_colour",)},
        query=Query("ecomm_q4", (P,), predicates=in_complement(
            domains, P, "base_colour",
            {"Black", "Blue", "Red", "White", "Orange", "Green"}),
            select=f"{P}.id, {P}.base_colour"),
        gold=gt("SELECT id, baseColour as category FROM read_parquet('styles_details.parquet') "
                "WHERE baseColour IN ('Black', 'Blue', 'Red', 'White', 'Orange', 'Green')"),
        note="IN over 6 colours rewritten as != over the domain complement "
             "(exact); the predicate sits on the emitted attribute itself, so "
             "every cell stays necessary: a floor."))

    q5 = dict(
        lever="co-predicate pruning of an emitted map (sub_category enriched "
              "only on still-possible Apparel rows)",
        rel_fields={P: ("master_category", "sub_category")},
        query=Query("ecomm_q5", (P,), predicates=(
            vp(P, "master_category", "=", "Apparel"),
            vp(P, "sub_category", "!=", "Saree"),
            vp(P, "sub_category", "!=", "Apparel Set"),
            vp(P, "sub_category", "!=", "Loungewear and Nightwear")),
            select=f"{P}.id, {P}.sub_category"),
        gold=gt("SELECT id, subCategory.typeName AS category "
                "FROM read_parquet('styles_details.parquet') "
                "WHERE masterCategory.typeName = 'Apparel' "
                "AND subCategory.typeName NOT IN ('Saree', 'Apparel Set', "
                "'Loungewear and Nightwear')"),
        note="NOT IN is natively conjunctive (three != predicates).")
    out.append(dict(qid="Q5", **q5))
    q6 = dict(q5)
    q6["note"] = ("Identical structure to Q5 under gold-label modeling; the "
                  "image modality only changes the oracle's input.")
    out.append(dict(qid="Q6", **q6))

    out.append(dict(
        qid="Q7", lever="real-predicate pushdown under a virtual-key self-join "
                        "(join keys must be enriched on every filtered row, so "
                        "farsight == pipeline: a structural floor given the "
                        "pushdown)",
        rel_fields={"P1": (("p1_atype", "article_type"), ("p1_brand", "brand")),
                    "P2": (("p2_atype", "article_type"), ("p2_brand", "brand"))},
        query=Query("ecomm_q7", ("P1", "P2"),
                    joins=(JoinEdge("P1", "p1_atype", "P2", "p2_atype"),
                           JoinEdge("P1", "p1_brand", "P2", "p2_brand")),
                    predicates=(rp("P1", "price", "<=", 500),
                                rp("P2", "price", "<=", 500)),
                    select="P1.id || '-' || P2.id"),
        gold=gt("WITH ps AS (SELECT * FROM read_parquet('styles_details.parquet') "
                "WHERE price <= 500) "
                "SELECT p1.id || '-' || p2.id AS id FROM ps p1 JOIN ps p2 "
                "ON p1.articleType.typeName = p2.articleType.typeName "
                "AND p1.brandName = p2.brandName"),
        note="Self-join on two virtual equijoin keys (parallel edges); copies "
             "counted independently."))

    sh, lo, up, ac = "SHOES", "BOTTOMW", "TOPW", "ACCS"
    out.append(dict(
        qid="Q10", lever="co-predicate pruning + real pushdown across a "
                         "3-way virtual-key join",
        rel_fields={sh: (("sh_master", "master_category"),
                         ("sh_colour", "base_colour"), ("sh_brand", "brand")),
                    lo: (("lo_master", "master_category"),
                         ("lo_sub", "sub_category"),
                         ("lo_colour", "base_colour"), ("lo_brand", "brand")),
                    up: (("up_master", "master_category"),
                         ("up_sub", "sub_category"),
                         ("up_colour", "base_colour"), ("up_brand", "brand"))},
        query=Query("ecomm_q10", (sh, lo, up),
                    joins=(JoinEdge(sh, "sh_colour", lo, "lo_colour"),
                           JoinEdge(sh, "sh_brand", lo, "lo_brand"),
                           JoinEdge(lo, "lo_colour", up, "up_colour"),
                           JoinEdge(lo, "lo_brand", up, "up_brand")),
                    predicates=(vp(sh, "sh_master", "=", "Footwear"),
                                rp(sh, "price", "<=", 1000),
                                vp(lo, "lo_master", "=", "Apparel"),
                                vp(lo, "lo_sub", "=", "Bottomwear"),
                                rp(lo, "price", "<=", 1000),
                                vp(up, "up_master", "=", "Apparel"),
                                vp(up, "up_sub", "=", "Topwear"),
                                rp(up, "price", "<=", 1000))
                    + in_complement(domains, sh, "base_colour",
                                    {"Black", "Blue", "Red", "White"},
                                    attr="sh_colour"),
                    select=f"{sh}.id || '-' || {lo}.id || '-' || {up}.id"),
        gold=gt("WITH shoes AS (SELECT id, baseColour as color, price, brandName "
                "FROM read_parquet('styles_details.parquet') "
                "WHERE masterCategory.typeName = 'Footwear' AND price <= 1000), "
                "lower AS (SELECT id, baseColour as color, price, brandName "
                "FROM read_parquet('styles_details.parquet') "
                "WHERE masterCategory.typeName = 'Apparel' AND "
                "subCategory.typeName = 'Bottomwear' AND price <= 1000), "
                "upper AS (SELECT id, baseColour as color, price, brandName "
                "FROM read_parquet('styles_details.parquet') "
                "WHERE masterCategory.typeName = 'Apparel' AND "
                "subCategory.typeName = 'Topwear' AND price <= 1000) "
                "SELECT shoes.id || '-' || lower.id || '-' || upper.id AS id "
                "FROM shoes JOIN lower ON shoes.color = lower.color AND "
                "shoes.brandName = lower.brandName "
                "JOIN upper ON lower.color = upper.color AND "
                "lower.brandName = upper.brandName "
                "WHERE shoes.color IN ('Black', 'Blue', 'Red', 'White')"),
        note="Composite (colour, brand) virtual join keys as parallel edges; "
             "shoes-colour IN over 4 values rewritten as domain-complement "
             "conjunction (exact)."))

    out.append(dict(
        qid="Q11", lever="co-predicate pruning + real pushdown across a "
                         "4-way chain join on a virtual brand key",
        rel_fields={sh: (("sh_master", "master_category"),
                         ("sh_colour", "base_colour"), ("sh_brand", "brand")),
                    lo: (("lo_master", "master_category"),
                         ("lo_sub", "sub_category"),
                         ("lo_atype", "article_type"),
                         ("lo_colour", "base_colour"), ("lo_brand", "brand")),
                    up: (("up_master", "master_category"),
                         ("up_sub", "sub_category"),
                         ("up_atype", "article_type"),
                         ("up_colour", "base_colour"), ("up_brand", "brand")),
                    ac: (("ac_master", "master_category"),
                         ("ac_sub", "sub_category"), ("ac_brand", "brand"))},
        query=Query("ecomm_q11", (sh, lo, up, ac),
                    joins=(JoinEdge(sh, "sh_brand", lo, "lo_brand"),
                           JoinEdge(lo, "lo_brand", up, "up_brand"),
                           JoinEdge(up, "up_brand", ac, "ac_brand")),
                    predicates=(vp(sh, "sh_master", "=", "Footwear"),
                                vp(sh, "sh_colour", "=", "Black"),
                                vp(lo, "lo_master", "=", "Apparel"),
                                vp(lo, "lo_sub", "=", "Bottomwear"),
                                vp(lo, "lo_atype", "!=", "Swimwear"),
                                vp(lo, "lo_colour", "=", "Black"),
                                vp(up, "up_master", "=", "Apparel"),
                                vp(up, "up_sub", "=", "Topwear"),
                                vp(up, "up_atype", "!=", "Swimwear"),
                                vp(up, "up_colour", "=", "Black"),
                                vp(ac, "ac_master", "=", "Accessories"),
                                rp(ac, "price", "<=", 500))
                    + in_complement(domains, ac, "sub_category",
                                    {"Watches", "Jewellery", "Bags"},
                                    attr="ac_sub"),
                    select=(f"{sh}.id || '-' || {lo}.id || '-' || "
                            f"{up}.id || '-' || {ac}.id")),
        gold=gt("WITH shoes AS (SELECT id, brandName as brand "
                "FROM read_parquet('styles_details.parquet') "
                "WHERE masterCategory.typeName = 'Footwear' AND baseColour = 'Black'), "
                "lower AS (SELECT id, brandName as brand "
                "FROM read_parquet('styles_details.parquet') "
                "WHERE masterCategory.typeName = 'Apparel' AND "
                "subCategory.typeName = 'Bottomwear' AND "
                "articleType.typeName <> 'Swimwear' AND baseColour = 'Black'), "
                "upper AS (SELECT id, brandName as brand "
                "FROM read_parquet('styles_details.parquet') "
                "WHERE masterCategory.typeName = 'Apparel' AND "
                "subCategory.typeName = 'Topwear' AND "
                "articleType.typeName <> 'Swimwear' AND baseColour = 'Black'), "
                "accessories AS (SELECT id, brandName as brand "
                "FROM read_parquet('styles_details.parquet') "
                "WHERE masterCategory.typeName = 'Accessories' AND "
                "subCategory.typeName IN ('Watches', 'Jewellery', 'Bags') AND "
                "price <= 500) "
                "SELECT shoes.id || '-' || lower.id || '-' || upper.id || '-' || "
                "accessories.id AS id "
                "FROM shoes JOIN lower ON shoes.brand = lower.brand "
                "JOIN upper ON lower.brand = upper.brand "
                "JOIN accessories ON upper.brand = accessories.brand"),
        note="Single-key brand chain (a true join tree); accessories "
             "sub_category IN over 3 values rewritten as domain-complement "
             "conjunction (exact)."))

    out.append(dict(
        qid="Q12", lever="co-predicate pruning of an emitted map "
                         "(master category enriched only on still-possible "
                         "adidas/puma rows)",
        rel_fields={P: ("brand_lower", "master_lower")},
        query=Query("ecomm_q12", (P,), predicates=in_complement(
            domains, P, "brand_lower", {"adidas", "puma"}),
            select=(f"json_object('id', {P}.id, 'brand', {P}.brand_lower, "
                    f"'category', {P}.master_lower)")),
        gold=gt("SELECT json_object('id', id, 'brand', lower(brandName), "
                "'category', lower(masterCategory.typeName)) as id "
                "FROM read_parquet('styles_details.parquet') "
                "WHERE lower(brandName) in ('adidas', 'puma')"),
        note="brand IN ('adidas','puma') rewritten as != over the 339-value "
             "domain complement (exact, counts identical to native IN); the "
             "surface form furthest from the gold SQL."))

    out.append(dict(
        qid="Q13", lever="co-predicate pruning (8 virtual conjuncts, "
                         "text+image)",
        rel_fields={P: ("gender", "usage", "article_type", "base_colour",
                        "sleeve_short", "neck_round", "pattern_striped",
                        "season")},
        query=Query("ecomm_q13", (P,), predicates=(
            vp(P, "gender", "=", "Men"),
            vp(P, "usage", "=", "Sports"),
            vp(P, "article_type", "=", "Tshirts"),
            vp(P, "sleeve_short", "=", 1),
            vp(P, "neck_round", "=", 1),
            vp(P, "pattern_striped", "=", 1),
            vp(P, "season", "!=", "Winter"))
            + in_complement(domains, P, "base_colour", {"Blue", "Black"}),
            select=f"{P}.id"),
        gold=gt("SELECT id FROM read_parquet('styles_details.parquet') "
                "WHERE gender = 'Men' AND usage = 'Sports' "
                "AND articleType.typeName = 'Tshirts' "
                "AND (baseColour = 'Blue' OR baseColour = 'Black') "
                "AND 'Short Sleeves' IN articleAttributes['Sleeve Length'] "
                "AND 'Round Neck' IN articleAttributes['Neck'] "
                "AND 'Striped' IN articleAttributes['Pattern'] "
                "AND season <> 'Winter'"),
        note="colour OR rewritten as domain-complement conjunction (exact); "
             "attribute booleans from articleAttributes map."))

    out.append(dict(
        qid="Q14", lever="real-predicate pushdown + co-predicate pruning",
        rel_fields={P: ("article_type", "base_colour")},
        query=Query("ecomm_q14", (P,), predicates=(
            rp(P, "price", "<", 130),
            vp(P, "article_type", "=", "Socks"),
            vp(P, "base_colour", "=", "White")), select=f"{P}.id"),
        gold=gt("SELECT id as id FROM read_parquet('styles_details.parquet') "
                "as styles_details WHERE styles_details.articleType.typeName = 'Socks' "
                "AND styles_details.baseColour = 'White' AND styles_details.price < 130"),
        note="The benchmark phrases Q14 as a semantic join + per-group top-1 "
             "ranking; its own gold SQL collapses to this conjunctive "
             "selection, which is what we model."))

    return out


OUT_OF_FRAGMENT = [
    dict(qid="Q8", shape="binary semantic join (text description vs image)",
         reason="The gold SQL collapses the join to identity pairs behind a "
                "REAL filter (character_length(description) >= 3000): no unary "
                "virtual reference remains under gold-label modeling, so there "
                "are no semantic calls to compare. Expressible only via the "
                "Section-4 binary-decomposition machinery, where the provided "
                "decomposition would be the gold identity itself.",
         covered_by="sembench_ecomm_binary.py",
         binary_note="RUN via the direct-binary fallback (run_direct_binary): "
                     "farsight == pipeline == |sigma_real(L)|*|sigma_real(R)| "
                     "binary calls <= naive |L|*|R|; answer == gold == offline."),
    dict(qid="Q9", shape="image-image self-join with id inequality",
         reason="Requires the cross-relation inequality p1.id != p2.id, which "
                "is neither a JoinEdge (equality only) nor a Predicate "
                "(column vs constant). Composite virtual join keys alone "
                "would be expressible (as in Q10).",
         covered_by="sembench_ecomm_binary.py",
         binary_note="RUN via the direct-binary fallback (run_direct_binary): "
                     "farsight == pipeline == |sigma_real(L)|*|sigma_real(R)| "
                     "binary calls <= naive |L|*|R|; answer == gold == offline."),
]


def canon(rows):
    return sorted(tuple(str(x) for x in r) for r in rows)


def run_query(spec, rows, gold, domains):
    counter = EnrichmentCounter()
    schema = build_schema(counter, gold, domains, spec["rel_fields"])

    def make_engine():
        e = Engine()
        create_schema(e, schema)
        for rel in schema.relations:
            load_rows(e, rel, rows)
        return e

    def run(fn, **kw):
        e = make_engine()
        counter.reset()
        res = fn(e, spec["query"], schema, counter, **kw)
        e.close()
        return res

    off = run(run_offline)
    nai = run(run_naive)
    op = run(run_operator_pipeline)
    far = run(run_farsight, batch_size=BATCH_SIZE, seed=SEED)

    exact = (far.answer == off.answer == nai.answer == op.answer)
    assert exact, f"{spec['qid']}: strategies disagree"
    con = duckdb.connect()
    gold_rows = con.execute(spec["gold"]).fetchall()
    con.close()
    gold_ok = canon(gold_rows) == canon(off.answer)
    assert gold_ok, f"{spec['qid']}: answer != gold SQL over labeled parquet"
    if spec.get("floor"):
        assert nai.enrich_count == far.enrich_count == off.enrich_count, \
            f"{spec['qid']}: declared floor but counts differ"

    print(f"{spec['qid']:>4}  offline={off.enrich_count:6d}  naive={nai.enrich_count:6d}  "
          f"pipeline={op.enrich_count:6d}  farsight={far.enrich_count:6d}  "
          f"rows={len(far.answer):5d}  iters={far.iterations:4d}  exact={exact}")
    return dict(
        qid=spec["qid"], in_fragment=True, lever=spec["lever"],
        note=spec["note"], answer_rows=len(far.answer),
        exact=exact, gold_sql_check=gold_ok,
        calls=dict(offline=off.enrich_count, naive=nai.enrich_count,
                   pipeline=op.enrich_count, farsight=far.enrich_count),
        farsight_per_attr=dict(far.counts), farsight_iterations=far.iterations)


def main():
    if not os.path.exists(PARQUET):
        raise SystemExit(f"missing {PARQUET}: build the official sf_4000 sample "
                         f"first (see scenario/ecomm/download.py)")
    rows, gold, domains = load_gold()
    print(f"products={len(rows)}  (official SemBench sampler, sf=4000, "
          f"seed 12345600; gold-label oracle)  batch_size={BATCH_SIZE} seed={SEED}")

    results = [run_query(s, rows, gold, domains) for s in specs(domains)]
    for o in OUT_OF_FRAGMENT:
        print(f"{o['qid']:>4}  OUT-OF-FRAGMENT: {o['shape']}  "
              f"(RUN via {o['covered_by']})")
        results.append(dict(qid=o["qid"], in_fragment=False, shape=o["shape"],
                            reason=o["reason"], covered_by=o["covered_by"],
                            binary_note=o["binary_note"]))
    results.sort(key=lambda r: int(r["qid"][1:]))
    return dict(
        dataset="SemBench ecomm (Fashion Product Images), official sf_4000 "
                "sample (3,994 products)",
        n_products=len(rows), batch_size=BATCH_SIZE, seed=SEED,
        oracle="dataset gold labels (styles_details columns) via counted "
               "deterministic dict lookup",
        queries=results)


if __name__ == "__main__":
    out = main()
    rd = os.path.join(ROOT, "results")
    os.makedirs(rd, exist_ok=True)
    path = os.path.join(rd, "sembench_ecomm_results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {os.path.relpath(path, ROOT)}")
