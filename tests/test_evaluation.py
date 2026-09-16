import json

from rumi.evaluation import evaluate_records, evaluate_run


def test_streaming_evaluator_reports_cutoffs_and_question_types(tmp_path):
    path = tmp_path / "records.jsonl"
    rows = [
        {"method": "similarity", "question_type": "factual",
         "ranked_ids": ["s2", "s1", "s3"], "selected_ids": ["s2"],
         "evidence_session_ids": ["s1"], "answer_correct": True,
         "feedback_available": 0},
        {"method": "similarity", "question_type": "temporal",
         "selected_ids": ["s4"], "evidence_session_ids": ["s4"],
         "answer_correct": False, "feedback_available": 1},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    result = evaluate_records(path, (1, 5))
    overall = result["methods"]["similarity"]
    assert result["records"] == 2
    assert overall["evidence_recall_at_1"] == 0.5
    assert overall["evidence_recall_at_1_n"] == 2
    assert overall["evidence_recall_at_5_n"] == 1
    assert overall["answer_accuracy"] == 0.5
    assert overall["feedback_updates"] == 1
    assert overall["by_question_type"]["factual"]["n"] == 1
    output = tmp_path / "evaluation.json"
    evaluate_run(tmp_path, output, (1,))
    assert json.loads(output.read_text(encoding="utf-8"))["records"] == 2
