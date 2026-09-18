import numpy as np
import pytest
from rumi.feedback import weighted_update
from rumi.utility import (IndependentUtility, HierarchicalUtility,
                          EstimatedNoiseHierarchicalUtility,
                          NoiseAwareHierarchicalUtility, RumiUtility)


def test_independent_conjugacy():
    m = IndependentUtility({"a": "g"})
    assert m.score("a") == .5
    m.update("a", 1)
    e = m.estimate("a")
    assert e.mean == pytest.approx(2/3)
    assert e.variance == pytest.approx(1/18)
    assert e.feedback_count == 1


def test_groups_share_but_do_not_leak():
    m = HierarchicalUtility({"a": "g", "b": "g", "c": "other"})
    before = m.estimate("b")
    for _ in range(20):
        m.update("a", 1)
    assert m.score("b") > before.mean
    assert m.score("c") == pytest.approx(.5)
    assert m.estimate("b").feedback_count == 0
    assert m.estimate("b").variance > 0


def test_individual_evidence_overcomes_group():
    m = HierarchicalUtility({"a": "g", "b": "g"})
    for _ in range(500):
        m.update("a", 1)
        m.update("b", 0)
    assert m.score("a") > .95
    assert m.score("b") < .05


def test_grid_convergence_and_order_invariance():
    a = HierarchicalUtility({"a": "g", "b": "g"}, grid_size=81)
    b = HierarchicalUtility({"a": "g", "b": "g"}, grid_size=401)
    events = [("a", 1)]*4 + [("b", 0)]*2
    for key, y in events:
        a.update(key, y)
    for key, y in reversed(events):
        b.update(key, y)
    assert a.score("a") == pytest.approx(b.score("a"), abs=.002)


def test_total_variance_and_symmetric_prior():
    m = HierarchicalUtility({"a": "g"}, concentration=12, grid_size=401)
    e = m.estimate("a")
    # Var(p) = E[mu(1-mu)/(k+1)] + Var(mu) under Uniform mu.
    assert e.mean == pytest.approx(.5)
    assert e.variance == pytest.approx(1/(6*13)+1/12, abs=1e-5)


@pytest.mark.parametrize("cls", [IndependentUtility, HierarchicalUtility])
def test_invalid_feedback(cls):
    m = cls({"a": "g"})
    for bad in (None, -1, .5, 2, np.nan):
        with pytest.raises(ValueError):
            m.update("a", bad)
    assert m.estimate("a").feedback_count == 0
    with pytest.raises(KeyError):
        m.update("unknown", 1)


def test_noise_aware_uses_fractional_latent_count():
    m = NoiseAwareHierarchicalUtility({"a": "g"}, false_positive=.2, false_negative=.2)
    m.update("a", 1)
    # With the symmetric prior p=.5, P(latent=1 | observed=1)=.8.
    assert m.counts["a"][0] == pytest.approx(.8)
    assert m.estimate("a").feedback_count == pytest.approx(1.)


def test_noise_aware_clean_feedback_is_binary():
    m = NoiseAwareHierarchicalUtility({"a": "g"})
    m.update("a", 1)
    m.update("a", 0)
    assert m.counts["a"] == pytest.approx([1., 2.])


def test_estimated_noise_rates_are_bounded():
    m = EstimatedNoiseHierarchicalUtility({"a": "g"}, prior_alpha=1., prior_beta=9.)
    for label in [1, 0, 1, 1, 0, 0]:
        m.update("a", label)
        fp, fn = m.noise_rates()
        assert 0 <= fp < 1
        assert 0 <= fn < 1
        assert fp + fn < 1


def test_weighted_update_preserves_one_effective_observation():
    m = IndependentUtility({"a": "g", "b": "g"})
    m.update_weighted("a", 1, .25)
    m.update_weighted("b", 1, .75)
    assert m.counts["a"] == pytest.approx([.25, .25])
    assert m.counts["b"] == pytest.approx([.75, .75])
    assert sum(m.counts[key][1] for key in ("a", "b")) == pytest.approx(1.)


def test_decay_shrinks_evidence_but_keeps_prior():
    m = IndependentUtility({"a": "g"})
    m.update("a", 1)
    m.decay(.5)
    assert m.counts["a"] == pytest.approx([.5, .5])
    assert m.score("a") == pytest.approx(1.5 / 2.5)


def test_rumi_utility_accepts_fractional_noisy_credit():
    m = RumiUtility({"a": "g", "b": "g"}, false_positive=.2,
                    false_negative=.1)
    m.update_weighted("a", 1, .4)
    m.update_weighted("b", 0, .6)
    assert sum(m.counts[key][1] for key in ("a", "b")) == pytest.approx(1.)

def test_rumi_batch_credit_is_order_invariant():
    groups = {"a": "g", "b": "g", "c": "g"}
    first = RumiUtility(groups, false_positive=.2, false_negative=.1)
    second = RumiUtility(groups, false_positive=.2, false_negative=.1)
    weights = {"a": .2, "b": .3, "c": .5}
    weighted_update(first, ["a", "b", "c"], weights, observed_feedback=1)
    weighted_update(second, ["c", "b", "a"], weights, observed_feedback=1)
    for key in groups:
        assert first.counts[key] == pytest.approx(second.counts[key])
        assert first.score(key) == pytest.approx(second.score(key))
