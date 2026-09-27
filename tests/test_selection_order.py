import pytest

from scripts.analyze_selection_order import (
    classify_selected_rows,
    selected_ids_in_candidate_order,
    summarize_pairs,
)


def row(selected, *, answer=None, recall=0.0, hits=0, index=0):
    return {
        "index": index,
        "question_id": str(index),
        "selected_ids": selected,
        "answer_correct": answer,
        "evidence_recall_at_k": recall,
        "evidence_hit_count": hits,
    }


def test_classification_separates_set_and_order_changes():
    a = row(["a", "b"])
    assert classify_selected_rows(a, row(["a", "b"])) == "unchanged"
    assert classify_selected_rows(a, row(["b", "a"])) == "order_only"
    assert classify_selected_rows(a, row(["a", "c"])) == "selection_changed"


def test_order_only_keeps_order_invariant_evidence_metrics():
    left = {0: {"M0": row(["a", "b"], answer=True, recall=.5, hits=1)}}
    right = {0: {"M3": row(["b", "a"], answer=False, recall=.5, hits=1)}}
    summary, cases = summarize_pairs(left, right, "M0", "M3")
    assert summary["categories"]["order_only"]["questions"] == 1
    assert summary["categories"]["order_only"]["answer_flips"] == 1
    assert summary["categories"]["order_only"]["net_answer_delta"] == -1.0
    assert summary["order_only_invariance_check"] == {
        "questions": 1,
        "evidence_recall_anomalies": 0,
        "evidence_hit_anomalies": 0,
    }
    assert cases[0]["category"] == "order_only"


def test_selection_changed_reports_order_invariant_gain():
    left = {0: {"M0": row(["a", "b"], answer=False, recall=.0, hits=0)}}
    right = {0: {"M3": row(["a", "c"], answer=True, recall=1.0, hits=1)}}
    summary, _ = summarize_pairs(left, right, "M0", "M3")
    result = summary["categories"]["selection_changed"]
    assert result["mean_evidence_recall_delta_right_minus_left"] == 1.0
    assert result["mean_evidence_hit_delta_right_minus_left"] == 1.0
    assert result["right_wins"] == 1
    assert result["left_wins"] == 0


def test_counterfactual_order_preservation_does_not_change_membership():
    row_value = row(["b", "a"], index=0)
    row_value["candidate_ids"] = ["a", "b", "c"]
    assert selected_ids_in_candidate_order(row_value) == ["a", "b"]


def test_audit_rejects_wrong_question_pairing():
    left = {0: {"M0": row(["a"])}}
    right = {0: {"M3": row(["a"])}}
    right[0]["M3"]["question_id"] = "other"
    with pytest.raises(ValueError, match="identity mismatch"):
        summarize_pairs(left, right, "M0", "M3")
    with pytest.raises(ValueError, match="intersection"):
        summarize_pairs(left, {}, "M0", "M3")
