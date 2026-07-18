"""Real public dataset: Amazon Reviews 2023 -> REVIEWS + PRODUCTS.

We use the ungated HuggingFace dataset ``McAuley-Lab/Amazon-Reviews-2023``
(no auth token needed). It ships, per product category, a ``raw_review_<Cat>``
file (one row per review: rating, title, text, parent_asin, ...) and a
``raw_meta_<Cat>`` file (one row per product: main_category, title, price,
parent_asin, ...). We build two related relations joined on the product id:

    REVIEWS(review_id, product_id, rating_real, body_text, is_complaint*)
    PRODUCTS(product_id, category_real, avg_rating_real, num_ratings_real)

``review_id`` is a surrogate integer PK (the dataset has no stable review id).
``product_id`` is a surrogate integer mapped from ``parent_asin`` (so the join
key and PKs are single integer columns, matching the harness's schema shape).
``is_complaint`` is the LLM-computed virtual attribute.

Everything is cached to ``code/results/real_data_<cat>_<n>.json`` after the first
load so reruns are fast and offline-reproducible.
"""

from __future__ import annotations

import json
import os
import re

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(CODE_DIR, "results")

# A small, ungated, complaint-rich category so a few-thousand-review pull is quick.
DEFAULT_CATEGORY = "Magazine_Subscriptions"

# The virtual-attribute question (used identically by Farsight enrichment AND the
# LOTUS langex). Keep it short and unambiguous for a small instruct model.
IS_COMPLAINT_QUESTION = (
    "Does this product review describe a product defect, failure, or something "
    "that did not work as expected (a complaint)?"
)


def _slug(category: str, n: int) -> str:
    return os.path.join(RESULTS_DIR, f"real_data_{category}_{n}.json")


def load_real_data(category: str = DEFAULT_CATEGORY, n_reviews: int = 1500,
                   seed: int = 7, force: bool = False):
    """Return ``(reviews, products)`` as lists of dicts.

    reviews:  {review_id:int, product_id:int, rating_real:float, body_text:str}
    products: {product_id:int, category_real:str, avg_rating_real:float,
               num_ratings_real:int}

    Downloads the ungated raw JSONL files directly from the HF hub repo
    ``McAuley-Lab/Amazon-Reviews-2023`` (the ``datasets`` 5.x loader rejects the
    repo's loading script, so we read the published JSONL data files instead;
    same data, no auth token). Keeps the first ``n_reviews`` reviews with
    non-empty text and a resolvable product, then constructs PRODUCTS from the
    distinct products of those reviews (price/category from the meta file, with a
    fallback price of 0.0 if the meta row lacks a parseable price)."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    cache = _slug(category, n_reviews)
    if os.path.exists(cache) and not force:
        with open(cache) as f:
            d = json.load(f)
        return d["reviews"], d["products"]

    from huggingface_hub import hf_hub_download

    REPO = "McAuley-Lab/Amazon-Reviews-2023"
    meta_path = hf_hub_download(
        REPO, f"raw/meta_categories/meta_{category}.jsonl", repo_type="dataset")
    rev_path = hf_hub_download(
        REPO, f"raw/review_categories/{category}.jsonl", repo_type="dataset")

    # ---- meta: product_id (parent_asin) -> (category, avg_rating, num_ratings) ----
    meta_by_asin: dict[str, dict] = {}
    with open(meta_path) as f:
        for line in f:
            row = json.loads(line)
            asin = row.get("parent_asin")
            if not asin:
                continue
            meta_by_asin[asin] = {
                "category_real": (row.get("main_category") or category).strip(),
                "avg_rating_real": _to_float(row.get("average_rating")),
                "num_ratings_real": _to_int(row.get("rating_number")),
            }

    # ---- reviews ----
    asin_to_pid: dict[str, int] = {}
    reviews = []
    products = []
    rid = 1
    with open(rev_path) as f:
        for line in f:
            row = json.loads(line)
            text = (row.get("text") or "").strip()
            asin = row.get("parent_asin")
            rating = row.get("rating")
            if not text or not asin or rating is None:
                continue
            # collapse whitespace, cap length so prompts stay small
            text = re.sub(r"\s+", " ", text)[:1200]
            if asin not in asin_to_pid:
                pid = len(asin_to_pid) + 1
                asin_to_pid[asin] = pid
                m = meta_by_asin.get(asin, {})
                products.append({
                    "product_id": pid,
                    "category_real": m.get("category_real", category),
                    "avg_rating_real": m.get("avg_rating_real", 0.0),
                    "num_ratings_real": m.get("num_ratings_real", 0),
                })
            reviews.append({
                "review_id": rid,
                "product_id": asin_to_pid[asin],
                "rating_real": float(rating),
                "body_text": text,
            })
            rid += 1
            if len(reviews) >= n_reviews:
                break

    with open(cache, "w") as f:
        json.dump({"category": category, "reviews": reviews,
                   "products": products}, f)
    return reviews, products


def _to_float(raw) -> float:
    if raw is None:
        return 0.0
    if isinstance(raw, (int, float)):
        return float(raw)
    m = re.search(r"\d+(?:\.\d+)?", str(raw).replace(",", ""))
    return float(m.group()) if m else 0.0


def _to_int(raw) -> int:
    return int(_to_float(raw))
