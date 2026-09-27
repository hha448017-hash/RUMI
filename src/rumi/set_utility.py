"""Experimental factorized Bayesian set feedback; CPU research only.

Unlike fractional copies of a set label, this updates each marginal with the
likelihood of the observed *set* outcome. Assumption: independent supports and
noisy-OR task success. Exact for the first observation under independent priors;
later updates are assumed-density filtering, NOT exact joint Bayes. Relevance
must be calibrated probabilities, not raw BM25 scores. No group transfer assumed.
"""
import math
import numpy as np
from .utility import Estimate, UtilityState


class SetFeedbackUtility(UtilityState):
    def __init__(self, groups, grid_size=81, false_positive=0., false_negative=0.):
        if not isinstance(grid_size, int) or grid_size < 11:
            raise ValueError("grid_size must be an integer >= 11")
        if not all(math.isfinite(x) and 0 <= x <= 1 for x in
                   (false_positive, false_negative)) or false_positive + false_negative >= 1:
            raise ValueError("Noise rates must be valid and sum to less than one")
        self.false_positive, self.false_negative = false_positive, false_negative
        self.grid = (np.arange(grid_size) + .5) / grid_size
        self.probabilities = {}
        super().__init__(groups)

    def _on_register(self, memory_id, group):
        self.probabilities[memory_id] = np.full(len(self.grid), 1. / len(self.grid))

    def estimate(self, memory_id):
        p = self.probabilities[memory_id]
        mean = float(p @ self.grid)
        return Estimate(mean, float(p @ (self.grid - mean) ** 2),
                        self.counts[memory_id][1])

    def update_weighted(self, *args, **kwargs):
        raise TypeError("SetFeedbackUtility requires update_set, not individual task labels")

    def rank_expected_support(self, candidates, relevance):
        """Bayesian predictive selection under calibrated independent support."""
        keys = [key for key, _ in candidates]
        if len(set(keys)) != len(keys):
            raise ValueError("Candidate IDs must be unique")
        score = {}
        for key in keys:
            r = float(relevance[key])
            if not math.isfinite(r) or not 0 <= r <= 1:
                raise ValueError("Relevance must be a probability, not a raw retrieval score")
            score[key] = r * self.score(key)
        # Python stable sort keeps the original candidate order on ties.
        return sorted(keys, key=lambda key: -score[key])

    def update_set(self, selected, relevance, observed_feedback):
        selected = list(selected)
        if not selected or len(selected) != len(set(selected)):
            raise ValueError("A nonempty unique selected set is required")
        self._validate_feedback(observed_feedback)
        activation = np.asarray([relevance[key] for key in selected], dtype=float)
        if not np.all(np.isfinite(activation)) or np.any((activation < 0) | (activation > 1)):
            raise ValueError("Relevance must be finite probabilities in [0, 1]")
        means = np.asarray([self.score(key) for key in selected])
        no_support = 1. - activation * means
        # Prefix/suffix products: O(k), no division near zero, permutation invariant.
        prefix = np.concatenate(([1.], np.cumprod(no_support)))
        suffix = np.concatenate((np.cumprod(no_support[::-1])[::-1], [1.]))
        prepared = {}
        reliability = 1. - self.false_positive - self.false_negative
        for i, key in enumerate(selected):
            other_failure = prefix[i] * suffix[i + 1]
            success = self.false_positive + reliability * (
                1. - (1. - activation[i] * self.grid) * other_failure)
            likelihood = success if observed_feedback else 1. - success
            posterior = self.probabilities[key] * likelihood
            normalizer = float(posterior.sum())
            if normalizer <= 0 or not math.isfinite(normalizer):
                raise ValueError("Impossible observation under configured feedback channel")
            prepared[key] = posterior / normalizer
        for i, key in enumerate(selected):
            self.probabilities[key] = prepared[key]
            # Effective sensitivity, not one duplicated full observation per item.
            self.counts[key][1] += float((reliability * activation[i] *
                                          prefix[i] * suffix[i + 1]) ** 2)

    def _on_decay(self):
        factor = self._last_decay_factor
        for key, probabilities in self.probabilities.items():
            logits = factor * np.log(np.maximum(probabilities, np.finfo(float).tiny))
            weights = np.exp(logits - logits.max())
            self.probabilities[key] = weights / weights.sum()
