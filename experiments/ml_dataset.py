"""Extra real datasets for the ML-enrichment evaluation (beyond Amazon Reviews).

Each loader returns a single-relation, categorical-attribute task: a document
collection whose virtual attribute is a topic label predicted from text. The
native multi-class label drives a real categorical domain ``dom(A_i)``, so the
DISTINCT-witness pruning rule (Section 4.2) is exercised on real data:

    AG-News        4 topic classes   (news domain,   HuggingFace ``ag_news``)
    20-Newsgroups  20 topic classes  (usenet domain, scikit-learn fetch)

Both are cached to ``results/ml_data_<name>.json`` after the first load so reruns
are fast and offline-reproducible. Loaders return:

    {
      "name", "domain",
      "pk":            primary-key column name,
      "text_column":   the document-text column,
      "classes":       the categorical domain (predicted-label set),
      "train_texts", "train_labels":  the DISJOINT training split (string labels),
      "eval_rows":     list of {pk, text, n_words}  (no labels; values are predicted),
    }
"""

from __future__ import annotations

import json
import os
import re

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(CODE_DIR, "results")


def _cache(name: str) -> str:
    return os.path.join(RESULTS_DIR, f"ml_data_{name}.json")


def _clean(text: str, cap: int = 1500) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())[:cap]


def _n_words(text: str) -> int:
    return len(text.split())


def load_agnews(n_train: int = 4000, n_eval: int = 4000,
                force: bool = False) -> dict:
    """AG News (HuggingFace ``ag_news``): 4 topic classes, news domain."""
    cache = _cache("agnews")
    if os.path.exists(cache) and not force:
        with open(cache) as f:
            return json.load(f)

    from datasets import load_dataset
    classes = ["World", "Sports", "Business", "Sci/Tech"]
    ds = load_dataset("ag_news")
    tr, te = ds["train"], ds["test"]

    train_texts = [_clean(t) for t in tr["text"][:n_train]]
    train_labels = [classes[i] for i in tr["label"][:n_train]]
    eval_rows = []
    for i, t in enumerate(te["text"][:n_eval], start=1):
        txt = _clean(t)
        eval_rows.append({"article_id": i, "text": txt, "n_words": _n_words(txt)})

    out = {"name": "AG-News", "domain": "news", "pk": "article_id",
           "text_column": "text", "classes": classes,
           "train_texts": train_texts, "train_labels": train_labels,
           "eval_rows": eval_rows}
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(cache, "w") as f:
        json.dump(out, f)
    return out


def load_20newsgroups(n_eval: int = 4000, seed: int = 7,
                      force: bool = False) -> dict:
    """20 Newsgroups (scikit-learn fetch): 20 topic classes, usenet domain.

    Headers/footers/quotes are stripped so the classifier learns from body text,
    not metadata. The 20-way domain makes DISTINCT pruning prune only after all
    twenty topics have been witnessed."""
    cache = _cache("20news")
    if os.path.exists(cache) and not force:
        with open(cache) as f:
            return json.load(f)

    from sklearn.datasets import fetch_20newsgroups
    strip = ("headers", "footers", "quotes")
    tr = fetch_20newsgroups(subset="train", remove=strip, random_state=seed)
    te = fetch_20newsgroups(subset="test", remove=strip, random_state=seed)
    names = list(tr.target_names)

    train_texts = [_clean(t) for t in tr.data]
    train_labels = [names[i] for i in tr.target]
    eval_rows = []
    rid = 1
    for t in te.data[: n_eval * 2]:
        txt = _clean(t)
        if _n_words(txt) < 5:        # skip near-empty docs after stripping
            continue
        eval_rows.append({"doc_id": rid, "text": txt, "n_words": _n_words(txt)})
        rid += 1
        if len(eval_rows) >= n_eval:
            break

    out = {"name": "20-Newsgroups", "domain": "usenet", "pk": "doc_id",
           "text_column": "text", "classes": names,
           "train_texts": train_texts, "train_labels": train_labels,
           "eval_rows": eval_rows}
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(cache, "w") as f:
        json.dump(out, f)
    return out
