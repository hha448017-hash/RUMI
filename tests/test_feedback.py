import numpy as np
import pytest

from rumi.feedback import attribution_weights, corrupt_feedback, weighted_update
from rumi.utility import IndependentUtility


def test_attribution_weights_are_normalized_and_score_sensitive():
    utility = IndependentUtility({"a": "g", "b": "g", "c": "g"})
    weights = attribution_weights(["a", "b", "c"],
                                  [("a", 3.), ("b", 1.), ("c", 0.)],
                                  utility, temperature=.5)
    assert sum(weights.values()) == pytest.approx(1.)
    assert weights["a"] > weights["b"] > weights["c"]


def test_weighted_feedback_does_not_broadcast():
    utility = IndependentUtility({"a": "g", "b": "g"})
    weighted_update(utility, ["a", "b"], {"a": .2, "b": .8}, 1)
    assert utility.counts["a"] == pytest.approx([.2, .2])
    assert utility.counts["b"] == pytest.approx([.8, .8])


def test_asymmetric_noise_uses_label_direction():
    class FixedRng:
        def random(self):
            return .5
    assert corrupt_feedback(0, FixedRng(), false_positive=1., false_negative=0.) == 1
    assert corrupt_feedback(1, FixedRng(), false_positive=0., false_negative=0.) == 1


def test_outcome_conditioned_credit_is_normalized():
    utility = IndependentUtility({"a": "g", "b": "g", "c": "g"})
    weights = attribution_weights(["a", "b", "c"],
                                  [("a", .9), ("b", .5), ("c", .2)],
                                  utility, observed_feedback=1)
    assert sum(weights.values()) == pytest.approx(1.)
    assert weights["a"] > weights["b"] > weights["c"]

def test_uniform_mix_preserves_order_and_normalization():
    utility = IndependentUtility({"a": "g", "b": "g", "c": "g"})
    weights = attribution_weights(
        ["a", "b", "c"], [("a", .9), ("b", .5), ("c", .2)],
        utility, observed_feedback=1, uniform_mix=.5)
    assert sum(weights.values()) == pytest.approx(1.)
    assert weights["a"] > weights["b"] > weights["c"]


def test_effective_mass_is_weighted_not_broadcast():
    utility = IndependentUtility({"a": "g", "b": "g"})
    weighted_update(utility, ["a", "b"], {"a": .25, "b": .75},
                    observed_feedback=0, effective_mass=2.)
    assert utility.counts["a"] == pytest.approx([0., .5])
    assert utility.counts["b"] == pytest.approx([0., 1.5])

def test_bm25_scale_does_not_collapse_credit_to_uniform():
    utility = IndependentUtility({f"m{i}": "g" for i in range(5)})
    weights = attribution_weights(
        [f"m{i}" for i in range(5)],
        [(f"m{i}", 12.0 - i) for i in range(20)],
        utility, observed_feedback=0,
    )
    assert sum(weights.values()) == pytest.approx(1.)
    assert weights["m0"] > weights["m1"] > weights["m2"] > weights["m3"] > weights["m4"]

def test_corrupt_feedback_accepts_shared_random_draw():
    assert corrupt_feedback(0, None, false_positive=.5, random_value=.1) == 1
    assert corrupt_feedback(0, None, false_positive=.5, random_value=.9) == 0
    with pytest.raises(ValueError):
        corrupt_feedback(0, None, false_positive=.5, random_value=1.1)

def test_feedback_rejects_invalid_candidate_or_credit_values():
    utility = IndependentUtility({"a": "g", "b": "g"})
    with pytest.raises(ValueError):
        attribution_weights(["a"], [("a", np.nan)], utility)
    with pytest.raises(ValueError):
        weighted_update(utility, ["a", "b"], {"a": .5, "b": -.5}, 1)
    with pytest.raises(ValueError):
        weighted_update(utility, ["a", "a"], {"a": 1.}, 1)
