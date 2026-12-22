"""Declaration-time conformance check for a decomposed binary predicate.

Section 4 replaces a binary predicate p(x, y), evaluated by a model per pair,
with one per-side function on each relation plus a relational comparison of
their values. Losslessness holds against the committed decomposition, so
whether the decomposition is faithful to the pair predicate is a property of
the model, checked before the user commits it: sample k pairs, evaluate both
forms under the same model, report the agreement rate and the disagreeing
pairs. Nothing here runs a query; the caller supplies the callables (gold
labels, a trained model or a served one).

The sampling is that of experiments/studies/conformance.py, which measured
the movie and BioDEX joins: ``random.Random(seed).sample(pairs, k)``.
"""

from __future__ import annotations

import random


def check_conformance(pairs, pair_fn, left_fn, right_fn, compare, k: int,
                      seed: int = 0):
    """Return ``(agreement, disagreements)`` over k pairs drawn uniformly.

    ``pairs`` is the pair universe, a sequence of (left_row, right_row);
    ``pair_fn(left, right)`` is the binary predicate; ``left_fn(left)`` and
    ``right_fn(right)`` are the per-side functions and ``compare(lv, rv)`` the
    relational condition of the decomposition. As in the decomposed plan, each
    row's per-side value is computed once (rows are keyed by identity) however
    many sampled pairs it appears in. When k >= len(pairs) every pair is
    checked. ``agreement`` is the fraction of checked pairs on which the two
    forms agree; ``disagreements`` lists (left, right, pair verdict, decomposed
    verdict) in draw order."""
    pairs = list(pairs)
    if not pairs:
        raise ValueError("no pairs to check")
    sample = pairs if k >= len(pairs) else random.Random(seed).sample(pairs, k)
    left_vals, right_vals = {}, {}
    disagreements = []
    for left, right in sample:
        if id(left) not in left_vals:
            left_vals[id(left)] = left_fn(left)
        if id(right) not in right_vals:
            right_vals[id(right)] = right_fn(right)
        direct = bool(pair_fn(left, right))
        decomposed = bool(compare(left_vals[id(left)], right_vals[id(right)]))
        if direct != decomposed:
            disagreements.append((left, right, direct, decomposed))
    return (len(sample) - len(disagreements)) / len(sample), disagreements
