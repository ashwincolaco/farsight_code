"""Real ML-backed enrichment (non-LLM).

The synthetic experiments use deterministic mock ``f_{A_i}`` (``farsight.enrichment``)
and the real-LLM evaluation prompts a served instruct model
(``farsight.llm_enrichment``). This module provides a third backend whose virtual
cells are computed by ordinary machine-learning models:

- a scikit-learn text classifier  -> a boolean virtual attribute  (e.g. is_complaint)
- a scikit-learn text regressor    -> a numeric virtual attribute  (e.g. predicted rating)
- a scikit-learn text classifier  -> a categorical virtual attribute (e.g. topic)
- a HuggingFace transformer pipeline -> the same, via a heavier model.

The point is that Farsight's probe-and-prune saving is a property of *expensive
enrichment*, not of LLMs specifically: nothing in the probe synthesis, the
iterative loop, or the exactness argument changes when the oracle is an ML model.

Design points carried over verbatim from ``LLMEnrichment`` so the comparison is
honest and "exact" is well defined:

- **Cache by cell (the oracle).** A cell ``(attr_name, primary_key)`` is computed
  at most once, ever. Offline/Naive/OperatorPipeline/Farsight share one
  ``MLEnrichment`` so every strategy reads the SAME value for a cell. (sklearn
  ``predict`` and a temperature-free transformer are already deterministic; the
  cache also makes ``distinct_model_calls`` exact.)
- **Cost vs. round-trips.** ``counter`` records one call on EVERY ``enrich``
  invocation (the strategy's standalone cost, cached or not); ``latencies`` holds
  per-inference wall times.

Every ``*_attr`` method returns an ``enrich(row) -> object`` callable matching the
``VirtualAttribute.enrich`` signature ``Callable[[dict], object]``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional


# --------------------------------------------------------------------------- #
# Deterministic scikit-learn model factories (trained on a disjoint split).
# --------------------------------------------------------------------------- #

def _tfidf(min_df: int = 2):
    from sklearn.feature_extraction.text import TfidfVectorizer
    return TfidfVectorizer(min_df=min_df, ngram_range=(1, 2),
                           max_features=50000, sublinear_tf=True)


def fit_text_classifier(texts, labels, seed: int = 0, min_df: int = 2):
    """Fit a deterministic TF-IDF + logistic-regression text classifier.

    Used for both boolean (2-class) and categorical (k-class) virtual attributes.
    ``predict`` is deterministic, so the resulting enrichment is a true function
    of the cell. ``min_df`` lowers to 1 for tiny corpora (e.g. unit tests)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    pipe = Pipeline([
        ("tfidf", _tfidf(min_df)),
        ("clf", LogisticRegression(max_iter=2000, C=4.0, random_state=seed)),
    ])
    pipe.fit(texts, labels)
    return pipe


def fit_text_regressor(texts, targets, seed: int = 0, min_df: int = 2):
    """Fit a deterministic TF-IDF + ridge text regressor (closed-form solver)."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    pipe = Pipeline([
        ("tfidf", _tfidf(min_df)),
        ("reg", Ridge(alpha=1.0)),
    ])
    pipe.fit(texts, targets)
    return pipe


def hf_pipeline(task: str, model: str, device: Optional[int] = None):
    """Lazily build a HuggingFace ``pipeline`` for the heavier transformer oracle.

    ``device`` defaults to GPU 0 when CUDA is available, else CPU (-1). The model
    is run greedily (no sampling) so a cell's value is deterministic."""
    from transformers import pipeline
    if device is None:
        try:
            import torch
            device = 0 if torch.cuda.is_available() else -1
        except Exception:
            device = -1
    return pipeline(task, model=model, device=device, truncation=True)


# --------------------------------------------------------------------------- #
# The enrichment backend.
# --------------------------------------------------------------------------- #

@dataclass
class MLEnrichment:
    """A real, cached, counted ML enrichment backend.

    One instance backs one or more virtual attributes, each bound to its own
    fitted model via ``classifier_attr`` / ``regressor_attr`` / ``categorical_attr``
    (scikit-learn) or ``transformer_attr`` (HuggingFace). The counter/cache
    discipline matches :class:`farsight.llm_enrichment.LLMEnrichment`.
    """

    counter: "object"  # EnrichmentCounter
    cache: dict = field(default_factory=dict)
    latencies: list = field(default_factory=list)

    # ------------------------------------------------------------------ #
    # Generic bind: wrap a per-cell predictor in the counter+cache oracle.
    # ------------------------------------------------------------------ #

    def _bind(
        self,
        attr_name: str,
        predict_one: Callable[[str], object],
        text_column: str,
        pk_column: str,
        clamp: Optional[tuple[float, float]] = None,
    ) -> Callable[[dict], object]:
        """Return ``enrich(row) -> value``. ``predict_one(text) -> value`` already
        returns the stored encoding (0.0/1.0 for boolean, float for numeric, a
        category string for categorical). ``clamp`` optionally bounds a numeric
        value to the declared ``[domain_min, domain_max]`` so the SUM/HAVING and
        TOP-K witness rules stay sound."""
        def enrich(row: dict) -> object:
            pk = row[pk_column]
            key = (attr_name, pk)
            # COST: every cell a strategy materializes counts, cached or not.
            self.counter.record(attr_name)
            if key in self.cache:
                return self.cache[key]
            # ORACLE miss: run the model exactly once for this cell.
            t0 = time.perf_counter()
            val = predict_one(str(row[text_column]))
            self.latencies.append(time.perf_counter() - t0)
            if clamp is not None:
                lo, hi = clamp
                val = max(lo, min(hi, float(val)))
            self.cache[key] = val
            return val

        return enrich

    # ------------------------------------------------------------------ #
    # scikit-learn attribute factories.
    # ------------------------------------------------------------------ #

    def classifier_attr(self, attr_name: str, model, text_column: str,
                        pk_column: str, positive_label=1) -> Callable[[dict], float]:
        """Boolean virtual attribute: 1.0 iff the classifier predicts
        ``positive_label`` for the row's text, else 0.0 (DOUBLE, so it lives in the
        numeric column machinery and ``= 1`` / SUM-HAVING work on both backends)."""
        def predict_one(text: str) -> float:
            return 1.0 if model.predict([text])[0] == positive_label else 0.0
        return self._bind(attr_name, predict_one, text_column, pk_column)

    def regressor_attr(self, attr_name: str, model, text_column: str,
                       pk_column: str,
                       clamp: Optional[tuple[float, float]] = None) -> Callable[[dict], float]:
        """Numeric virtual attribute: the regressor's scalar prediction, optionally
        clamped to the declared domain so the numeric witness rules stay sound."""
        def predict_one(text: str) -> float:
            return float(model.predict([text])[0])
        return self._bind(attr_name, predict_one, text_column, pk_column, clamp=clamp)

    def categorical_attr(self, attr_name: str, model, text_column: str,
                        pk_column: str) -> Callable[[dict], str]:
        """Categorical virtual attribute: the classifier's predicted class label,
        stored as text. The declared ``domain_values`` drive DISTINCT-witness
        pruning."""
        def predict_one(text: str) -> str:
            return str(model.predict([text])[0])
        return self._bind(attr_name, predict_one, text_column, pk_column)

    # ------------------------------------------------------------------ #
    # HuggingFace transformer attribute factories (the heavier oracle).
    # ------------------------------------------------------------------ #

    def transformer_bool_attr(self, attr_name: str, pipe, text_column: str,
                            pk_column: str, positive_label: str,
                            max_chars: int = 1000) -> Callable[[dict], float]:
        """Boolean attribute from a transformer text-classification pipeline:
        1.0 iff the pipeline's top label equals ``positive_label`` (e.g. a
        sentiment pipeline's ``"NEGATIVE"`` standing in for a complaint)."""
        def predict_one(text: str) -> float:
            out = pipe(text[:max_chars])[0]
            return 1.0 if out["label"] == positive_label else 0.0
        return self._bind(attr_name, predict_one, text_column, pk_column)
