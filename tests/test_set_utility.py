import numpy as np
import pytest
from rumi.set_utility import SetFeedbackUtility


@pytest.mark.parametrize("label", [0, 1])
@pytest.mark.parametrize("noise", [(0., 0.), (.15, .3)])
def test_first_update_matches_enumerated_joint(label, noise):
    model = SetFeedbackUtility({"a": "g", "b": "g"}, 41, *noise)
    x = model.grid
    success = noise[0] + (1 - sum(noise)) * (1 - (1 - .8*x[:, None]) * (1 - .3*x[None, :]))
    joint = success if label else 1 - success
    joint /= joint.sum()
    model.update_set(["a", "b"], {"a": .8, "b": .3}, label)
    np.testing.assert_allclose(model.probabilities["a"], joint.sum(axis=1))
    np.testing.assert_allclose(model.probabilities["b"], joint.sum(axis=0))


def test_order_invariance_zero_relevance_and_forgetting():
    a = SetFeedbackUtility({"a": "g", "b": "g", "c": "g"})
    b = SetFeedbackUtility({"a": "g", "b": "g", "c": "g"})
    for label in [1, 0, 1, 0]:
        a.update_set(["a", "b", "c"], {"a": .8, "b": .3, "c": 0.}, label)
        b.update_set(["c", "b", "a"], {"a": .8, "b": .3, "c": 0.}, label)
    for key in a.groups:
        np.testing.assert_allclose(a.probabilities[key], b.probabilities[key])
    assert a.score("c") == pytest.approx(.5)
    assert a.confidence("c") == 0
    a.decay(0)
    assert a.score("a") == pytest.approx(.5)
    assert a.confidence("a") == 0


def test_reject_invalid_feedback_transactionally():
    model = SetFeedbackUtility({"a": "g", "b": "g"})
    prior = model.probabilities["a"].copy()
    for ids, relevance, label in [(["a", "a"], {"a": .5}, 1),
                                  (["a", "b"], {"a": .5, "b": float("nan")}, 0),
                                  (["a"], {"a": .5}, 2)]:
        with pytest.raises(ValueError):
            model.update_set(ids, relevance, label)
        np.testing.assert_array_equal(model.probabilities["a"], prior)
    with pytest.raises(TypeError):
        model.update("a", 1)


def test_predictive_selection_preserves_cold_order_and_rejects_raw_bm25_scores():
    model = SetFeedbackUtility({"a": "g", "b": "g", "c": "g"})
    candidates = [("b", .9), ("a", .9), ("c", .3)]
    assert model.rank_expected_support(candidates, dict(candidates)) == ["b", "a", "c"]
    with pytest.raises(ValueError, match="raw retrieval score"):
        model.rank_expected_support([("a", 20.)], {"a": 20.})


def test_predictive_selection_maximizes_model_set_success():
    from itertools import combinations
    model = SetFeedbackUtility({"a": "g", "b": "g", "c": "g"})
    for _ in range(12):
        model.update_set(["a"], {"a": .9}, 0)
        model.update_set(["c"], {"c": .9}, 1)
    candidates = [("a", .9), ("b", .7), ("c", .5)]
    relevance = dict(candidates)
    ranking = model.rank_expected_support(candidates, relevance)
    value = lambda keys: 1 - np.prod([1 - relevance[key] * model.score(key) for key in keys])
    assert value(ranking[:2]) == max(value(keys) for keys in combinations(relevance, 2))
