import json
import pytest
from rumi.longmemeval import (BM25Index, HashTfidfEncoder, LongMemEvalDataset,
                              LongMemSession, OnlineGrouper, add_sessions,
                              answer_match, new_methods, parse_benchmark_date)
from rumi.utility import HierarchicalUtility, RumiUtility
from scripts.run_longmemeval import _validate_config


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


def test_fast_hash_encoder_is_bitwise_equivalent_to_token_loop():
    import numpy as np
    encoder = HashTfidfEncoder(64)
    texts = ["cat cat road river " * 100, "", "CAT sits, dog sleeps."]
    reference = np.zeros((len(texts), 64), dtype=np.float32)
    for row, text in enumerate(texts):
        tokens = encoder._tokens(text)
        for token in tokens:
            reference[row, encoder._bucket(token)] += 1.0
        if tokens:
            reference[row] /= len(tokens)
    reference /= np.maximum(np.linalg.norm(reference, axis=1, keepdims=True), 1e-12)
    np.testing.assert_array_equal(encoder.encode(texts), reference)


def test_answer_match_is_deterministic():
    assert answer_match("The answer is: A cat slept.", "A cat slept")
    assert not answer_match("I do not know", "A cat slept")


def test_bm25_is_online_and_deterministic():
    index = BM25Index()
    index.add("s2", "road car")
    index.add("s1", "cat sleeps")
    assert len(index) == 2
    assert index.candidates("cat", 2)[0][0] == "s1"
    assert [key for key, _ in index.candidates("missing", 2)] == ["s1", "s2"]
    index.add("s1", "future replacement")
    assert index.candidates("cat", 2)[0][0] == "s1"


def test_bm25_scores_reproduce_across_hash_seeds():
    import os
    import subprocess
    import sys
    code = ("from rumi.longmemeval import BM25Index; "
            "b=BM25Index(); b.add('a','cat dog cat tree road river bed'); "
            "b.add('b','cat tree'); print(b.candidates('tree road river dog cat bed',2))")
    outputs = [subprocess.check_output([sys.executable, "-c", code],
               env=dict(os.environ, PYTHONHASHSEED=str(seed))) for seed in (11, 99)]
    assert outputs[0] == outputs[1]

def test_m3_noise_aware_flag_selects_requested_utility():
    methods = new_methods(
        n_groups=1, method_names=["M3"], false_positive=.2,
        false_negative=.1, m3_noise_aware=False,
    )
    session = LongMemSession(
        "s1", "2024/01/01 (Mon) 00:00",
        ({"role": "user", "content": "cat sleeps"},),
    )
    add_sessions(methods["M3"], [session], HashTfidfEncoder(64))
    assert isinstance(methods["M3"].utility, HierarchicalUtility)
    assert not isinstance(methods["M3"].utility, RumiUtility)

def test_qwen_config_is_validated_before_model_load():
    config = {
        "answer_mode": "qwen", "feedback_mode": "none",
        "qwen_backend": "transformers", "qwen_model": "Qwen3-14B",
        "seed": 42, "thinking": False, "top_k": 1,
        "candidate_count": 1, "max_tokens": 64,
        "max_input_tokens": 2048, "temperature": 0.0, "top_p": 1.0,
    }
    _validate_config(config)
    assert config["max_input_tokens"] == 2048
    assert config["max_tokens"] == 64
    bad = dict(config)
    bad["qwen_backend"] = "typo"
    with pytest.raises(ValueError):
        _validate_config(bad)
    bad = dict(config)
    bad["max_input_tokens"] = 0
    with pytest.raises(ValueError):
        _validate_config(bad)
    bad = dict(config)
    del bad["seed"]
    with pytest.raises(ValueError):
        _validate_config(bad)
