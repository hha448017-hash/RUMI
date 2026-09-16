import json

from rumi.comparison import compare_records, compare_methods


def _row(question_id, method, ranked, evidence, question_type="factual", answer_correct=None):
    return {"question_id": question_id, "method": method,
            "question_type": question_type, "ranked_ids": ranked,
            "evidence_session_ids": evidence, "answer_correct": answer_correct}


def test_paired_comparison_uses_question_method_pairs(tmp_path):
    baseline = tmp_path / "baseline.jsonl"
    candidate = tmp_path / "candidate.jsonl"
    baseline_rows = [_row("q1", "similarity", ["s2", "s1"], ["s1"], answer_correct=False),
                     _row("q2", "similarity", ["s1", "s2"], ["s1"], answer_correct=True)]
    candidate_rows = [_row("q1", "similarity", ["s1", "s2"], ["s1"], answer_correct=True),
                      _row("q2", "similarity", ["s2", "s1"], ["s1"], answer_correct=False)]
    baseline.write_text("\n".join(json.dumps(row) for row in baseline_rows), encoding="utf-8")
    candidate.write_text("\n".join(json.dumps(row) for row in candidate_rows), encoding="utf-8")
    result = compare_records(baseline, candidate, (1,))
    metric = result["methods"]["similarity"]["metrics"]["evidence_recall_at_1"]
    assert result["paired_records"] == 2
    assert metric["baseline_mean"] == 0.5
    assert metric["candidate_mean"] == 0.5
    assert metric["mean"] == 0.0
    assert metric["candidate_wins"] == 1
    assert metric["candidate_losses"] == 1
    assert metric["ties"] == 0
    qa = result["methods"]["similarity"]["metrics"]["answer_accuracy"]
    assert qa["baseline_mean"] == 0.5
    assert qa["candidate_mean"] == 0.5
    assert qa["mean"] == 0.0


def test_within_run_method_comparison_pairs_questions(tmp_path):
    path = tmp_path / "records.jsonl"
    rows = [
        _row("q1", "similarity", ["s2"], ["s1"], answer_correct=False),
        _row("q1", "independent", ["s1"], ["s1"], answer_correct=True),
        _row("q2", "similarity", ["s1"], ["s1"], answer_correct=True),
        _row("q2", "independent", ["s2"], ["s1"], answer_correct=False),
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    result = compare_methods(path, "similarity", "independent", (1,))
    assert result["paired_questions"] == 2
    assert result["metrics"]["answer_accuracy"]["mean"] == 0.0
    assert result["metrics"]["answer_accuracy"]["candidate_wins"] == 1
