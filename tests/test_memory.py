import pytest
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


def test_rank_fusion_normalizes_candidate_score_scale():
    b = bank()
    m = IndependentUtility({"a": "g", "b": "g"})
    for _ in range(10):
        m.update("a", 0)
        m.update("b", 1)
    candidates = [("a", 100.), ("b", 99.)]
    assert b.rank_from_candidates(candidates, m, 1.5, 0., True)[0] == "b"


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
