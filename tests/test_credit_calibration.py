import numpy as np
import pytest
from rumi.feedback import attribution_weights


@pytest.mark.parametrize('label', [None, 0, 1])
@pytest.mark.parametrize('mix', [0., .25, .5, 1.])
def test_uniform_mix_is_exact_convex_combination(label, mix):
    ids = ['a', 'b', 'c']
    candidates = [('a', 12.), ('b', 7.), ('c', 2.)]
    base = attribution_weights(ids, candidates, observed_feedback=label)
    result = attribution_weights(ids, candidates, observed_feedback=label,
                                 uniform_mix=mix)
    for key in ids:
        assert result[key] == pytest.approx((1-mix)*base[key] + mix/3)


def test_success_odds_match_unique_support_probabilities():
    ids = ['a', 'b', 'c']
    q = np.array([.75, .375, .01])
    raw = q * np.array([np.prod(np.delete(1-q, i)) for i in range(3)])
    actual = attribution_weights(ids, [('a', 3.), ('b', 2.), ('c', 1.)],
                                 observed_feedback=1)
    assert list(actual.values()) == pytest.approx(raw/raw.sum())


def test_large_selected_set_remains_finite_and_normalized():
    candidates = [(str(i), float(2000-i)) for i in range(2000)]
    result = attribution_weights([k for k, _ in candidates], candidates,
                                 observed_feedback=1, uniform_mix=.5)
    assert sum(result.values()) == pytest.approx(1.)
    assert all(np.isfinite(x) and x > 0 for x in result.values())
