import json
import pytest
from rumi.longmemeval import (BM25Index, HashTfidfEncoder, LongMemEvalDataset,
                              OnlineGrouper, answer_match, parse_benchmark_date)


def fixture(tmp_path):
    sample = [{"question_id": "q1", "question_type": "multi-session", "question": "What happened?",
               "answer": "A cat slept", "question_date": "2024/01/03 (Wed) 00:00",
               "haystack_session_ids": ["s1", "s2"],
               "haystack_dates": ["2024/01/01 (Mon) 00:00", "2024/01/02 (Tue) 00:00"],
               "haystack_sessions": [[{"role": "user", "content": "A cat slept."}],
                                     [{"role": "assistant", "content": "It was sunny."}]],
               "answer_session_ids": ["s1"]}]
    path = tmp_path / "data.json"
    path.write_text(json.dumps(sample), encoding="utf-8")
    return path


def test_load_and_manifest(tmp_path):
    dataset = LongMemEvalDataset.load(fixture(tmp_path))
    assert len(dataset.examples) == 1
    assert dataset.examples[0].sessions[0].text.startswith("user:")
    assert dataset.manifest()["questions"] == 1
    assert parse_benchmark_date("2024/01/01 (Mon) 00:00").year == 2024


def test_sessions_are_sorted_and_question_date_is_not_cutoff(tmp_path):
    path = fixture(tmp_path)
    raw = json.loads(path.read_text())
    raw[0]["haystack_dates"][0] = "2024/01/04 (Thu) 00:00"
    path.write_text(json.dumps(raw))
    dataset = LongMemEvalDataset.load(path)
    assert [session.session_id for session in dataset.examples[0].sessions] == ["s2", "s1"]
    assert dataset.manifest()["normalization"]["question_date_is_not_history_cutoff"]


def test_hash_encoder_and_online_groups():
    encoder = HashTfidfEncoder(64)
    values = encoder.encode(["cat sleeps", "cat sleeps", "road car"])
    assert values.shape == (3, 64)
    assert values[0].tolist() == values[1].tolist()
    grouper = OnlineGrouper(2)
    assert grouper.assign(values[0]) == "0"
    assert grouper.assign(values[2]) == "1"
    assert grouper.assign(values[1]) in ("0", "1")


def test_answer_match_is_deterministic():
    assert answer_match("The answer is: A cat slept.", "A cat slept")
    assert not answer_match("I do not know", "A cat slept")


def test_bm25_is_online_and_deterministic():
    index = BM25Index()
    index.add("s2", "road car")
    index.add("s1", "cat sleeps")
    assert len(index) == 2
    assert index.candidates("cat", 2)[0][0] == "s1"
    # A missing term produces a deterministic ID tie rather than depending on
    # dictionary insertion order.
    assert [key for key, _ in index.candidates("missing", 2)] == ["s1", "s2"]
    index.add("s1", "future replacement")
    assert index.candidates("cat", 2)[0][0] == "s1"
