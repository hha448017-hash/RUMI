"""Beta-Bernoulli estimators; hierarchical inference integrates group uncertainty.

mu_g ~ Uniform(0, 1); p_i | mu_g ~ Beta(kappa*mu_g, kappa*(1-mu_g)).
The group posterior is integrated on a midpoint grid, not estimated from
ground-truth utilities. Observations enter the likelihood exactly once.
This is a probability-scale alternative to the brief's Gaussian sketch.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class Estimate:
    mean: float
    variance: float
    feedback_count: int


class UtilityState(ABC):
    def __init__(self, groups):
        self.groups = {}
        self.counts = {}
        for memory_id, group in groups.items():
            self.register(memory_id, group)
        if not self.groups:
            raise ValueError("At least one memory is required")

    def register(self, memory_id, group):
        """Register a newly observed memory without changing its prior."""
        if memory_id in self.groups:
            if self.groups[memory_id] != group:
                raise ValueError("Memory cannot change groups")
            return
        self.groups[memory_id] = group
        self.counts[memory_id] = [0, 0]
        self._on_register(memory_id, group)

    def _on_register(self, memory_id, group):
        return None

    def update(self, memory_id, observed_feedback):
        if observed_feedback not in (0, 1):
            raise ValueError("Feedback must be binary; missing feedback must be skipped")
        self.counts[memory_id][0] += int(observed_feedback)
        self.counts[memory_id][1] += 1

    @abstractmethod
    def estimate(self, memory_id):
        raise NotImplementedError

    def score(self, memory_id):
        return self.estimate(memory_id).mean


class IndependentUtility(UtilityState):
    def __init__(self, groups, alpha=1., beta=1.):
        super().__init__(groups)
        if not (math.isfinite(alpha) and math.isfinite(beta) and alpha > 0 and beta > 0):
            raise ValueError("Positive finite prior parameters required")
        self.alpha, self.beta = alpha, beta

    def estimate(self, memory_id):
        s, n = self.counts[memory_id]
        a, b = self.alpha + s, self.beta + n - s
        return Estimate(a / (a+b), a*b / ((a+b)**2*(a+b+1)), n)


def _betaln(a, b):
    lgamma = np.vectorize(math.lgamma, otypes=[float])
    return lgamma(a) + lgamma(b) - lgamma(a+b)


class HierarchicalUtility(UtilityState):
    def __init__(self, groups, concentration=12., grid_size=81):
        if not math.isfinite(concentration) or concentration <= 0 or grid_size < 11:
            raise ValueError("Positive concentration and grid_size >= 11 required")
        self.concentration = concentration
        self.grid = (np.arange(grid_size) + .5) / grid_size
        self.a = concentration * self.grid
        self.b = concentration * (1-self.grid)
        self.members = {}
        self.cache = {}
        super().__init__(groups)

    def _on_register(self, memory_id, group):
        self.members.setdefault(group, []).append(memory_id)
        self.cache.pop(group, None)

    def update(self, memory_id, observed_feedback):
        super().update(memory_id, observed_feedback)
        self.cache.pop(self.groups[memory_id], None)

    def _weights(self, group):
        if group not in self.cache:
            logp = np.zeros(len(self.grid))
            prior = _betaln(self.a, self.b)
            for key in self.members[group]:
                s, n = self.counts[key]
                if n:
                    logp += _betaln(self.a+s, self.b+n-s) - prior
            p = np.exp(logp-logp.max())
            self.cache[group] = p / p.sum()
        return self.cache[group]

    def estimate(self, memory_id):
        s, n = self.counts[memory_id]
        w = self._weights(self.groups[memory_id])
        a, b = self.a+s, self.b+n-s
        means = a / (a+b)
        mean = float(w @ means)
        variances = a*b / ((a+b)**2*(a+b+1))
        # Total variance includes uncertainty about the shared group mean.
        variance = float(w @ (variances + (means-mean)**2))
        return Estimate(mean, max(0., variance), n)


class NoiseAwareHierarchicalUtility(HierarchicalUtility):
    """Hierarchical estimator with known binary-feedback noise rates.

    The latent success is not observed.  For each observed label, the
    estimator computes its posterior probability of being a latent success
    under the current utility estimate and accumulates that probability as a
    fractional success count.  This is an online EM/variational correction,
    not an exact closed-form noisy Beta-binomial posterior; the approximation
    is explicit so it can be compared against the naive hierarchical model.
    """

    def __init__(self, groups, concentration=12., grid_size=81,
                 false_positive=0., false_negative=0.):
        if (not math.isfinite(false_positive) or not math.isfinite(false_negative)
                or false_positive < 0 or false_negative < 0
                or false_positive + false_negative >= 1):
            raise ValueError("Noise rates must be nonnegative and sum to less than one")
        self.false_positive = float(false_positive)
        self.false_negative = float(false_negative)
        super().__init__(groups, concentration, grid_size)

    def noise_rates(self):
        """Return the rates used by the current observation model."""
        return self.false_positive, self.false_negative

    def _latent_probability(self, p, observed_feedback):
        """P(latent success=1 | observed label, current p, known rates)."""
        if observed_feedback == 1:
            numerator = p * (1.-self.false_negative)
            denominator = numerator + (1.-p) * self.false_positive
        else:
            numerator = p * self.false_negative
            denominator = numerator + (1.-p) * (1.-self.false_positive)
        return numerator / denominator if denominator else p

    def update(self, memory_id, observed_feedback):
        if memory_id not in self.groups:
            raise KeyError(memory_id)
        if observed_feedback not in (0, 1):
            raise ValueError("Feedback must be binary; missing feedback must be skipped")

        # P(z=1 | y, p) under false-positive/false-negative observation noise.
        p = min(max(self.score(memory_id), 1e-8), 1.-1e-8)
        latent_success_probability = self._latent_probability(p, observed_feedback)

        # Counts are intentionally fractional: they are expected latent
        # counts, while the denominator remains one observation per update.
        self.counts[memory_id][0] += latent_success_probability
        self.counts[memory_id][1] += 1.
        self.cache.pop(self.groups[memory_id], None)


class EstimatedNoiseHierarchicalUtility(NoiseAwareHierarchicalUtility):
    """Noise-aware hierarchy that estimates FP/FN rates online.

    The rates are not identifiable from a single binary feedback stream
    without assumptions.  This implementation therefore uses an explicit
    informative Beta prior for both rates and an online EM update.  The prior
    and the resulting rates are recorded as part of the experiment; this is
    an uncertainty/misspecification stress test, not an oracle-free claim of
    exact noise identification.
    """

    def __init__(self, groups, concentration=12., grid_size=81,
                 prior_alpha=1., prior_beta=9., max_rate_sum=.9):
        if (not math.isfinite(prior_alpha) or not math.isfinite(prior_beta)
                or prior_alpha <= 0 or prior_beta <= 0):
            raise ValueError("Positive finite noise-rate prior required")
        if not math.isfinite(max_rate_sum) or not 0 < max_rate_sum < 1:
            raise ValueError("max_rate_sum must lie in (0,1)")
        self.noise_prior_alpha = float(prior_alpha)
        self.noise_prior_beta = float(prior_beta)
        self.max_rate_sum = float(max_rate_sum)
        self.fp_alpha = self.fp_beta = None
        self.fn_alpha = self.fn_beta = None
        super().__init__(groups, concentration, grid_size, 0., 0.)
        self.fp_alpha = self.fn_alpha = self.noise_prior_alpha
        self.fp_beta = self.fn_beta = self.noise_prior_beta
        self._refresh_noise_rates()

    def _refresh_noise_rates(self):
        fp = self.fp_alpha / (self.fp_alpha + self.fp_beta)
        fn = self.fn_alpha / (self.fn_alpha + self.fn_beta)
        total = fp + fn
        if total >= self.max_rate_sum:
            scale = self.max_rate_sum / total
            fp, fn = fp * scale, fn * scale
        self.false_positive = float(fp)
        self.false_negative = float(fn)

    def update(self, memory_id, observed_feedback):
        if memory_id not in self.groups:
            raise KeyError(memory_id)
        if observed_feedback not in (0, 1):
            raise ValueError("Feedback must be binary; missing feedback must be skipped")

        p = min(max(self.score(memory_id), 1e-8), 1.-1e-8)
        latent_success_probability = self._latent_probability(p, observed_feedback)
        latent_failure_probability = 1. - latent_success_probability

        # Expected confusion-matrix counts under the current latent posterior.
        if observed_feedback == 1:
            self.fp_alpha += latent_failure_probability
            self.fn_beta += latent_success_probability
        else:
            self.fp_beta += latent_failure_probability
            self.fn_alpha += latent_success_probability
        self._refresh_noise_rates()

        self.counts[memory_id][0] += latent_success_probability
        self.counts[memory_id][1] += 1.
        self.cache.pop(self.groups[memory_id], None)
