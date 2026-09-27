import pytest
from types import SimpleNamespace
from rumi.memory import Memory, MemoryBank
from rumi.utility import IndependentUtility


def bank():
    b = MemoryBank()
    b.add(Memory("a", "a", [1., 0.], "g"))
    b.add(Memory("b", "b", [.9, .1], "g"))
    return b


def test_semantic_and_utility_rerank():
    b = bank()
    m = IndependentUtility({"a": "g", "b": "g"})
    for _ in range(10):
        m.update("a", 0)
        m.update("b", 1)
    assert b.retrieve([1., 0.], 2, 1) == ["a"]
    assert b.retrieve([1., 0.], 2, 1, m, .5) == ["b"]
    assert b.memories["a"].retrieval_count == 1


def test_persistence(tmp_path):
    b = bank()
    b.save(tmp_path/"bank.json")
    assert MemoryBank.load(tmp_path/"bank.json").candidates([1., 0.], 2) == b.candidates([1., 0.], 2)


def test_validation():
    b = bank()
    with pytest.raises(ValueError):
        b.add(Memory("a", "dup", [1., 0.], "g"))
    for vector in ([0., 0.], [1.], [float("nan"), 1.]):
        with pytest.raises(ValueError):
            b.candidates(vector, 2)
    with pytest.raises(ValueError):
        b.retrieve([1., 0.], 1, 2)


class FixedUtility:
    def __init__(self, means):
        self.means = means

    def estimate(self, key):
        return SimpleNamespace(mean=self.means[key], feedback_count=1.)

    def confidence(self, key):
        return .5


def test_rank_fusion_margin_suppresses_fragile_adjacent_swap():
    b = bank()
    b.add(Memory("c", "c", [.8, .2], "g"))
    utility = FixedUtility({"a": .2, "b": .8, "c": .5})
    candidates = [("a", .99), ("b", .80), ("c", .70)]
    assert b.rank_from_candidates(candidates, utility, 1., 0., True, 0.) == [
        "b", "a", "c"
    ]
    assert b.rank_from_candidates(candidates, utility, 1., 0., True, .35) == [
        "a", "b", "c"
    ]


def test_rank_fusion_margin_rejects_invalid_values():
    b = bank()
    with pytest.raises(ValueError):
        b.rank_from_candidates([("a", 1.)], rank_fusion=True,
                               rank_fusion_margin=-.01)
    with pytest.raises(ValueError):
        b.rank_from_candidates([("a", 1.), ("a", .9)])
    with pytest.raises(ValueError):
        b.rank_from_candidates([("a", float("nan"))])


def test_preserve_selected_order_changes_only_context_order():
    b = bank()
    b.add(Memory("c", "c", [.8, .2], "g"))
    utility = FixedUtility({"a": .2, "b": .8, "c": .5})
    candidates = [("a", .99), ("b", .80), ("c", .70)]
    assert b.select_from_candidates(candidates, 2, utility, 1., 0., True,
                                   0., False) == ["b", "a"]
    assert b.select_from_candidates(candidates, 2, utility, 1., 0., True,
                                   0., True) == ["a", "b"]
