"""CPU execution of the actual benchmark entrypoint with a fake reader."""
import json
import sys
import pytest
import yaml
from scripts import run_longmemeval as runner


class FakeReader:
    def __init__(self, config):
        pass

    def health(self):
        pass

    def chat(self, messages):
        return {"choices": [{"message": {"content": "cat"}}]}


def execute(tmp_path, monkeypatch, methods, delay, global_order, m3_order, scope="legacy_union"):
    tmp_path.mkdir()
    data = [{"question_id": f"q{i}", "question_type": "single-session-user",
             "question": "cat sleeps", "answer": "cat",
             "question_date": f"2024/01/0{i+2} (Tue) 00:00",
             "haystack_session_ids": ["a", "b", "c"],
             "haystack_dates": ["2024/01/01 (Mon) 00:00"] * 3,
             "haystack_sessions": [[{"role": "user", "content": text}]
                                   for text in ["cat sleeps", "cat plays", "dog sleeps"]],
             "answer_session_ids": ["a"]} for i in range(4)]
    (tmp_path / "data.json").write_text(json.dumps(data))
    config = dict(data_path=str(tmp_path / "data.json"), seed=42,
                  methods=methods, embedding_features=32, n_groups=2,
                  candidate_count=3, top_k=2, utility_weight=.25,
                  answer_mode="qwen", feedback_mode="answer_match",
                  qwen_model="fake", thinking=False, retrieval_backend="bm25",
                  rank_fusion=True, feedback_delay_steps=delay,
                  history_scope=scope,
                  rank_fusion_preserve_selected_order=global_order,
                  m3_preserve_selected_order=m3_order)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))
    monkeypatch.setattr(runner, "QwenClient", FakeReader)
    monkeypatch.setattr(runner, "_require_gpu_acceptance", lambda config=None: None)
    monkeypatch.setattr(sys, "argv", ["runner", "--config", str(tmp_path / "config.yaml"),
                                      "--output", str(tmp_path / "result")])
    runner.main()
    records = [json.loads(line) for line in (tmp_path / "result/records.jsonl").read_text().splitlines()]
    summary = json.loads((tmp_path / "result/summary.json").read_text())
    assert len(records) == 16
    for method in methods:
        assert summary["methods"][method]["feedback_applied_total"] == 4
    for index in range(4):
        assert len({row["candidate_pool_hash"] for row in records if row["index"] == index}) == 1
    for row in records:
        expected = False if row["method"] == "M0" else (
            m3_order if row["method"] == "M3" else global_order)
        assert row["rank_fusion_preserve_selected_order"] == int(expected)
        assert set(row["selected_ids"]) <= set(row["candidate_ids"])
        assert set(row["ranked_ids"][:2]) == set(row["selected_ids"])
    return records


@pytest.mark.parametrize("delay", [0, 3])
@pytest.mark.parametrize("global_order", [False, True])
def test_full_runner_method_order_and_m3_isolation(tmp_path, monkeypatch, delay, global_order):
    a = execute(tmp_path / "a", monkeypatch, ["M0", "M1", "M2", "M3"], delay, global_order, False)
    b = execute(tmp_path / "b", monkeypatch, ["M3", "M2", "M1", "M0"], delay, global_order, True)
    rows_b = {(row["index"], row["method"]): row for row in b}
    for row in a:
        if row["method"] != "M3":
            assert row == rows_b[row["index"], row["method"]]


def test_gpu_block_is_active():
    with pytest.raises(RuntimeError, match="GPU experiments blocked"):
        runner._require_gpu_acceptance()


def test_per_question_protocol_does_not_learn_from_other_questions(tmp_path, monkeypatch):
    rows = execute(tmp_path / "scope", monkeypatch, ["M0", "M1", "M2", "M3"], 3, False, True,
                   scope="per_question")
    for row in rows:
        assert not row["selected_outside_question_history"]
        assert row["feedback_applied_before_query"] == 0
        assert row["memory_bank_size"] == 3
        if row["method"] != "M0":
            assert all(value == pytest.approx(.5) for value in row["utility_before"].values())


def test_boolean_strings_rejected():
    with pytest.raises(ValueError, match="YAML boolean"):
        runner._validate_config({"rank_fusion": "false"})


@pytest.mark.parametrize("key,value", [("top_k", 2.5), ("candidate_count", True),
                                      ("utility_weight", float("nan")), ("bm25_b", 1.5),
                                      ("max_input_tokens", 0), ("utility_grid_size", 3)])
def test_bad_parameters_fail_before_any_model_load(key, value):
    with pytest.raises(ValueError):
        runner._validate_config({key: value})
