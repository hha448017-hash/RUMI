from types import SimpleNamespace
import json
import numpy as np
import pytest
from rumi.qwen import TransformersQwenClient
from scripts.run_longmemeval import _reader_messages


def test_neutral_source_ids_and_dates_without_label_metadata():
    example = SimpleNamespace(question="When?", question_date="2024/01/03",
                              sessions=[SimpleNamespace(session_id="answer_secret", date="2024/01/01")])
    method = SimpleNamespace(bank=SimpleNamespace(memories={"answer_secret": SimpleNamespace(content="A cat slept.")}))
    messages = _reader_messages(example, method, ["answer_secret"], "dated_anonymous_v1")
    assert "answer_secret" not in json.dumps(messages)
    payload = json.loads(messages[1]["content"])
    assert payload["question_date"] == "2024/01/03"
    assert payload["memories"][0]["date"] == "2024/01/01"
    assert payload["memories"][0]["id"] == "memory_1"


class FakeTokenizer:
    def __call__(self, prompt, return_tensors, truncation, max_length=None):
        length = min(len(prompt), max_length) if truncation else len(prompt)
        return {"input_ids": np.zeros((1, length)), "attention_mask": np.ones((1, length))}


def test_overflow_fails_before_generation_and_explicit_legacy_mode_logs_it():
    client = object.__new__(TransformersQwenClient)
    client.config = {"max_input_tokens": 10}
    client.tokenizer = FakeTokenizer()
    with pytest.raises(ValueError, match="CPU token-budget preflight"):
        client._encode_prompt("x" * 20)
    client.config["input_overflow_policy"] = "truncate"
    _, usage = client._encode_prompt("x" * 20)
    assert usage == {"original_prompt_tokens": 20, "prompt_tokens": 10, "prompt_truncated": True}
    _, usage = client._encode_prompt("x" * 5)
    assert not usage["prompt_truncated"]
