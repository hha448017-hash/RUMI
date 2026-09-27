"""Feedback-channel helpers shared by the online benchmark runners.

The benchmark exposes one binary answer outcome for a selected *set* of
memories.  These helpers turn that outcome into a single fractional update
instead of broadcasting an identical full observation to every selected item.
They are deliberately retrieval-score based: answer/evidence labels are never
used to compute attribution weights.
"""
from __future__ import annotations

import math
from typing import Iterable, Mapping

import numpy as np


def attribution_weights(selected: Iterable[str], candidates,
                        utility=None, temperature: float = .5,
                        cold_start_bonus: float = 0., utility_mix: float = .35,
                        observed_feedback: int | None = None,
                        uniform_mix: float = 0.
                        ) -> dict[str, float]:
    """Return deterministic nonnegative responsibilities summing to one.

    Responsibilities use only information available at selection time: the
    candidate score, plus an optional uncertainty/cold-start bonus.  Utility
    counts influence the bonus only through exposure, never through the
    ground-truth answer.  Equal/zero candidate scores fall back to a stable
    uniform allocation.
    """
    selected = [str(key) for key in selected]
    if len(selected) != len(set(selected)):
        raise ValueError("Selected memories must be unique")
    if not selected:
        return {}
    if (observed_feedback not in (None, 0, 1)):
        raise ValueError("observed_feedback must be binary when supplied")
    if (not math.isfinite(float(temperature)) or float(temperature) <= 0
            or not math.isfinite(float(cold_start_bonus))
            or float(cold_start_bonus) < 0 or not math.isfinite(float(utility_mix))
            or not 0 <= float(utility_mix) <= 1
            or not math.isfinite(float(uniform_mix))
            or not 0 <= float(uniform_mix) <= 1):
        raise ValueError("invalid attribution temperature, bonus, utility mix, or uniform mix")
    # Retrieval scores are not on a comparable scale across BM25 queries (and
    # may all exceed one), so using their raw magnitudes makes the support
    # proxy saturate at the clipping bound and silently turns credit assignment
    # into uniform broadcast.  Derive a scale-free prior from the deterministic
    # candidate ordering instead.  This keeps attribution label-free while
    # preserving the retriever's relative ranking.
    candidate_items = []
    score_by_id = {}
    for key, score in candidates:
        key, score = str(key), float(score)
        if not math.isfinite(score):
            raise ValueError("Candidate scores must be finite")
        if key in score_by_id:
            raise ValueError(f"Duplicate candidate memory {key!r}")
        candidate_items.append((key, score))
        score_by_id[key] = score
    ordered_ids = [key for key, _ in sorted(
        candidate_items, key=lambda item: (-item[1], item[0]))]
    denominator = max(1, len(ordered_ids) - 1)
    rank_prior = {
        key: 1. - position / denominator
        for position, key in enumerate(ordered_ids)
    }
    logits = []
    support = []
    for key in selected:
        if key not in score_by_id:
            raise KeyError(f"Selected memory {key!r} is not in candidate pool")
        value = rank_prior[key]
        posterior_mean = .5
        if utility is not None:
            exposure = max(0., float(utility.estimate(key).feedback_count))
            confidence = (utility.confidence(key)
                          if hasattr(utility, "confidence")
                          else exposure / (exposure + 2.))
            # As evidence accumulates, combine retrieval relevance with the
            # utility posterior.  At cold start the responsibility remains
            # retrieval-led, so an uninformed prior cannot hijack attribution.
            posterior_mean = float(utility.estimate(key).mean)
            mix = float(utility_mix) * confidence
            value = (1. - mix) * value + mix * posterior_mean
            if cold_start_bonus:
                value += (float(cold_start_bonus) * (1. - confidence)
                          / math.sqrt(1. + exposure))
        logits.append(value / float(temperature))
        # A bounded expected-support proxy enables leave-one-out attribution
        # once the observed outcome is available. It remains label-free until
        # the caller explicitly passes observed_feedback.
        support.append(float(np.clip(rank_prior[key]
                                    * (.5 + .5 * posterior_mean), .01, .95)))
    logits = np.asarray(logits, dtype=float)
    if not np.all(np.isfinite(logits)):
        raise ValueError("Candidate scores must be finite")
    if observed_feedback is not None and len(selected) > 1:
        q = np.asarray(support, dtype=float)
        if observed_feedback == 1:
            # Probability that item i was the unique supporting item under
            # the independent-support approximation.
            # The shared product(prod(1-q)) cancels during normalization.
            # Odds give the same responsibilities in O(k), without underflow.
            raw = q / (1. - q)
        else:
            # A failed high-support item is more diagnostic than a low-support
            # distractor, so negative feedback is also responsibility weighted.
            raw = q
        if np.all(np.isfinite(raw)) and float(raw.sum()) > 0:
            weights = raw
        else:
            shifted = logits - float(np.max(logits))
            weights = np.exp(np.clip(shifted, -60., 0.))
    else:
        shifted = logits - float(np.max(logits))
        weights = np.exp(np.clip(shifted, -60., 0.))
    total = float(weights.sum())
    if not total or not math.isfinite(total):
        weights = np.ones(len(selected), dtype=float)
        total = float(len(selected))
    # A small uniform component is a conservative safeguard against assigning
    # nearly all of a delayed/noisy task label to one memory.  It preserves the
    # non-broadcasting property (one unit of total mass) while retaining a
    # minimum exploration/update path for co-selected memories.
    weights = weights / total
    total = 1.
    if uniform_mix:
        weights = ((1. - float(uniform_mix)) * weights
                   + float(uniform_mix) / len(selected))
        total = float(weights.sum())
    return {key: float(value / total) for key, value in zip(selected, weights)}


def corrupt_feedback(label: int, rng, symmetric: float = 0.,
                     false_positive: float | None = None,
                     false_negative: float | None = None,
                     random_value: float | None = None) -> int:
    """Apply symmetric or asymmetric binary observation noise.

    ``symmetric`` is retained for compatibility with earlier configs.  When
    asymmetric rates are supplied, a true zero flips with the false-positive
    rate and a true one flips with the false-negative rate.
    """
    if label not in (0, 1):
        raise ValueError("label must be binary")
    if false_positive is None:
        false_positive = symmetric
    if false_negative is None:
        false_negative = symmetric
    if (not all(math.isfinite(float(rate)) and 0 <= float(rate) <= 1
                for rate in (false_positive, false_negative))):
        raise ValueError("feedback noise rates must lie in [0, 1]")
    rate = float(false_negative if label else false_positive)
    if random_value is None:
        if rng is None or not hasattr(rng, "random"):
            raise ValueError("rng is required when random_value is omitted")
        random_value = float(rng.random())
    elif (not math.isfinite(float(random_value))
          or not 0 <= float(random_value) <= 1):
        raise ValueError("random_value must lie in [0, 1]")
    return 1 - int(label) if float(random_value) < rate else int(label)


def weighted_update(utility, selected: Iterable[str], weights: Mapping[str, float],
                    observed_feedback: int, effective_mass: float = 1.):
    """Apply a heuristic effective observation mass across selected memories.

    Mass is a hyperparameter, not identified causal credit or a calibrated
    likelihood. All selected items still receive the same binary label with
    different weights; do not confuse fractional weighting with item-level
    supervision. Experimental set-likelihood inference lives in set_utility.
    """
    if utility is None:
        return
    selected = [str(key) for key in selected]
    if observed_feedback not in (0, 1):
        raise ValueError("observed_feedback must be binary")
    if (not math.isfinite(float(effective_mass))
            or float(effective_mass) < 0):
        raise ValueError("effective_mass must be finite and nonnegative")
    if not selected:
        return
    if len(set(selected)) != len(selected):
        raise ValueError("Selected memory IDs must be unique")
    normalized_weights = {}
    for key in selected:
        value = float(weights.get(key, 0.))
        if not math.isfinite(value) or value < 0:
            raise ValueError("Attribution weights must be finite and nonnegative")
        normalized_weights[key] = value
    total = sum(normalized_weights.values())
    if not math.isfinite(total) or total <= 0:
        raise ValueError("Attribution weights must have positive finite mass")
    scale = float(effective_mass) / total
    updates = [
        (key, int(observed_feedback), normalized_weights[key] * scale)
        for key in selected
    ]
    batch_update = getattr(utility, "update_weighted_batch", None)
    if callable(batch_update):
        batch_update(updates)
    else:
        for key, label, weight in updates:
            utility.update_weighted(key, label, weight)
