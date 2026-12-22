"""Real LLM-backed enrichment functions for the real-data evaluation.

The synthetic experiments use deterministic mock ``f_{A_i}`` (``farsight.enrichment``).
This module provides a REAL enrichment backend: each virtual cell is computed by
prompting a locally-served, OpenAI-compatible instruct model (e.g. vLLM serving
``Qwen/Qwen2.5-3B-Instruct``) at temperature 0, so the function is deterministic.

Design points that keep the comparison honest:

- **Cache by row id (the oracle).** A cell ``(attr, primary_key)`` is sent to the
  model at most once, ever. Offline/Naive/Farsight share one ``LLMEnrichment``, so
  every strategy reads the SAME value for a cell. This makes the enrichment a true
  (memoized) function of the cell and "exact" well defined: a borderline review
  cannot flip between the Offline pass and the Farsight pass, so Farsight's pruned
  answer must equal Offline's full-materialization answer.
- **Cost vs. round-trips.** The per-strategy ``EnrichmentCounter`` (reset before
  each strategy/query in real_data.py) counts every cell a strategy MATERIALIZES
  (cached or not): that is the strategy's standalone cost. The number of real GPU
  round-trips is ``len(model_calls)`` (distinct cells), reported separately.
- **Deterministic.** temperature 0, greedy. The served vLLM is run with prefix
  caching off and eager mode (``--no-enable-prefix-caching --enforce-eager
  --seed 0``) so the single oracle computation is reproducible across reruns.
- **Same endpoint as LOTUS.** The model is served once; both Farsight's enrichment
  and the LOTUS baseline point at ``http://localhost:8000/v1`` with the same model
  name, so call counts are apples-to-apples.

The enrichment returned by :meth:`LLMEnrichment.bool_attr` matches the existing
``VirtualAttribute.enrich`` signature ``Callable[[dict], object]``.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

from .enrichment import EnrichmentCounter


DEFAULT_BASE_URL = os.environ.get("FARSIGHT_LLM_BASE_URL", "http://localhost:8000/v1")
DEFAULT_MODEL = os.environ.get("FARSIGHT_LLM_MODEL", "Qwen/Qwen2.5-3B-Instruct")


@dataclass
class LLMEnrichment:
    """A real, cached, counted LLM enrichment backend over one served model.

    One instance backs one or more virtual attributes (each a separate prompt).
    It separates two quantities the experiment must keep distinct:

    - ``counter`` (per-strategy COST): records one call on EVERY ``enrich``
      invocation, i.e. every cell a strategy decides to materialize. This is the
      strategy's standalone cost (Offline enriches all cells, Naive all referenced
      cells, Farsight only probe survivors), reported as "enrichment calls".

    - ``cache`` (the deterministic ORACLE): keyed ``(attr_name, primary_key)`` ->
      parsed model value. The model is queried at most ONCE per distinct cell,
      ever; subsequent requests for the same cell read the cache. Sharing one
      ``LLMEnrichment`` across Offline/Naive/Farsight therefore makes the
      enrichment a true (memoized) function of the cell, so the SAME cell yields
      the SAME value to every strategy. This is what makes real-world exactness
      well defined and removes any dependence on bit-level serving reproducibility
      across separate runs.

    ``model_calls`` is the set of cells actually sent to the GPU (its size is the
    real number of model round-trips). ``latencies`` holds per-round-trip wall
    times for the mean-latency report.
    """

    counter: EnrichmentCounter
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    api_key: str = "dummy"
    temperature: float = 0.0
    max_tokens: int = 4
    cache: dict = field(default_factory=dict)
    model_calls: set = field(default_factory=set)
    latencies: list = field(default_factory=list)
    _client: object = None

    def __post_init__(self):
        from openai import OpenAI
        self._client = OpenAI(base_url=self.base_url, api_key=self.api_key)

    # ------------------------------------------------------------------ #
    # Low-level model call (cached, counted)
    # ------------------------------------------------------------------ #

    def _complete(self, system: str, user: str) -> str:
        t0 = time.perf_counter()
        resp = self._client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        self.latencies.append(time.perf_counter() - t0)
        return (resp.choices[0].message.content or "").strip()

    # ------------------------------------------------------------------ #
    # Boolean virtual attribute (e.g. is_complaint)
    # ------------------------------------------------------------------ #

    def bool_attr(self, attr_name: str, text_column: str, question: str,
                  pk_column: str = "review_id"):
        """Return an ``enrich(row) -> {0.0, 1.0}`` callable for a boolean virtual
        attribute, prompting the model with ``question`` over ``row[text_column]``.

        The value is encoded as a DOUBLE (0.0 / 1.0) so it lives in the existing
        numeric virtual-column machinery and equality predicates (``= 1``) work on
        both DuckDB and sqlite without a boolean type. Cache key is
        ``(attr_name, row[pk_column])`` so a cell is sent to the model at most
        once; ``pk_column`` is the relation's primary key, present in the row dict
        the database fetch returns."""
        system = (
            "You are a precise data-labeling assistant. Answer the user's "
            "yes/no question about a product review with exactly one word: "
            "'yes' or 'no'. Do not explain."
        )

        def parse(out: str) -> float:
            low = out.strip().lower()
            # first token decides; be liberal about punctuation/casing
            tok = low.replace(".", " ").replace(",", " ").split()
            first = tok[0] if tok else ""
            if first.startswith("yes"):
                return 1.0
            if first.startswith("no"):
                return 0.0
            # fallback: substring scan; an unparseable reply is a domain
            # violation and is rejected at write-back (it aborts the query),
            # never silently stored as 'no'
            if "yes" in low and "no" not in low:
                return 1.0
            if "no" in low and "yes" not in low:
                return 0.0
            raise ValueError(f"unparseable model reply, outside the declared domain: {out!r}")

        def enrich(row: dict) -> float:
            pk = row[pk_column]
            key = (attr_name, pk)
            # COST: every cell a strategy materializes counts, cached or not.
            self.counter.record(attr_name)
            if key in self.cache:
                return self.cache[key]
            # ORACLE miss: query the model exactly once for this cell.
            text = str(row[text_column])
            user = f"{question}\n\nReview:\n\"\"\"\n{text}\n\"\"\"\n\nAnswer (yes/no):"
            out = self._complete(system, user)
            val = parse(out)
            self.cache[key] = val
            self.model_calls.add(key)
            return val

        return enrich


def wait_for_server(base_url: str = DEFAULT_BASE_URL, model: str = DEFAULT_MODEL,
                    timeout: float = 600.0) -> bool:
    """Block until the OpenAI-compatible server answers a trivial completion.

    Returns True once a request succeeds, False on timeout. Used by the harness to
    avoid racing the vLLM startup (which loads weights onto the GPU)."""
    from openai import OpenAI
    client = OpenAI(base_url=base_url, api_key="dummy")
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            client.chat.completions.create(
                model=model, max_tokens=1, temperature=0.0,
                messages=[{"role": "user", "content": "ping"}],
            )
            return True
        except Exception:
            time.sleep(3.0)
    return False
