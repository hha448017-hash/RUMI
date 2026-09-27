"""Separate selected-memory-set changes from within-set order changes.

This audit consumes completed LongMemEval JSONL records.  It does not run a
language model: evidence metrics are order invariant, while answer flips are
an observational order-sensitivity signal from recorded generations.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


def load_records(path: str | Path) -> dict[int, dict[str, dict[str, Any]]]:
    """Load records grouped as ``index -> method -> row``."""
    grouped: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            try:
                index = int(row["index"])
                method = str(row["method"])
                selected = row["selected_ids"]
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid record at {path}:{line_number}"
                ) from exc
            if not isinstance(selected, list) or len(set(selected)) != len(selected):
                raise ValueError(
                    f"selected_ids must be a duplicate-free list at {path}:{line_number}"
                )
            if method in grouped[index]:
                raise ValueError(f"Duplicate index/method at {path}:{line_number}")
            grouped[index][method] = row
    return dict(grouped)


def classify_selected_rows(left: dict[str, Any], right: dict[str, Any]) -> str:
    """Classify a pair without conflating set and order changes."""
    left_ids = list(left["selected_ids"])
    right_ids = list(right["selected_ids"])
    if set(left_ids) == set(right_ids):
        return "unchanged" if left_ids == right_ids else "order_only"
    return "selection_changed"


def selected_ids_in_candidate_order(row: dict[str, Any]) -> list[str]:
    """Counterfactual context order: same selected set, candidate-pool order."""
    selected = set(row["selected_ids"])
    candidates = row.get("candidate_ids", row["selected_ids"])
    return [key for key in candidates if key in selected]


def _mean(values: Iterable[float]) -> float | None:
    values = list(values)
    return sum(values) / len(values) if values else None


def _numeric_delta(left: dict[str, Any], right: dict[str, Any], key: str) -> float | None:
    a = left.get(key)
    b = right.get(key)
    if isinstance(a, bool) or isinstance(b, bool):
        return None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(b) - float(a)
    return None


def _answer_pair(left: dict[str, Any], right: dict[str, Any]) -> tuple[int, int, int] | None:
    a = left.get("answer_correct")
    b = right.get("answer_correct")
    if not isinstance(a, bool) or not isinstance(b, bool):
        return None
    return int(b and not a), int(a and not b), int(a == b)


def summarize_pairs(
    left_records: dict[int, dict[str, dict[str, Any]]],
    right_records: dict[int, dict[str, dict[str, Any]]],
    left_method: str,
    right_method: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return category summaries and one auditable row per paired question."""
    if set(left_records) != set(right_records):
        raise ValueError("Cannot silently pair only an intersection of question indices")
    paired: list[dict[str, Any]] = []
    for index in sorted(set(left_records) & set(right_records)):
        left = left_records[index].get(left_method)
        right = right_records[index].get(right_method)
        if left is None or right is None:
            raise ValueError(f"Missing paired method at question index {index}")
        if not left.get("question_id") or left["question_id"] != right.get("question_id"):
            raise ValueError(f"Question identity mismatch at index {index}")
        category = classify_selected_rows(left, right)
        preserved_left = dict(left)
        preserved_left["selected_ids"] = selected_ids_in_candidate_order(left)
        preserved_right = dict(right)
        preserved_right["selected_ids"] = selected_ids_in_candidate_order(right)
        counterfactual_category = classify_selected_rows(
            preserved_left, preserved_right
        )
        answer = _answer_pair(left, right)
        paired.append(
            {
                "index": index,
                "question_id": left.get("question_id", right.get("question_id")),
                "category": category,
                "left_method": left_method,
                "right_method": right_method,
                "same_candidate_ids_and_order": (
                    left.get("candidate_ids") == right.get("candidate_ids")
                    if "candidate_ids" in left and "candidate_ids" in right else None),
                "left_selected_ids": left["selected_ids"],
                "right_selected_ids": right["selected_ids"],
                "left_selected_ids_preserved_order": preserved_left["selected_ids"],
                "right_selected_ids_preserved_order": preserved_right["selected_ids"],
                "counterfactual_category": counterfactual_category,
                "left_answer_correct": left.get("answer_correct"),
                "right_answer_correct": right.get("answer_correct"),
                "evidence_recall_delta_right_minus_left": _numeric_delta(
                    left, right, "evidence_recall_at_k"
                ),
                "evidence_hit_delta_right_minus_left": _numeric_delta(
                    left, right, "evidence_hit_count"
                ),
                "answer_flip": bool(answer and (answer[0] or answer[1])),
                "right_win": bool(answer and answer[0]),
                "left_win": bool(answer and answer[1]),
            }
        )

    summaries: dict[str, Any] = {
        "paired_questions": len(paired),
        "left_method": left_method,
        "right_method": right_method,
        "categories": {},
        "candidate_pool_mismatches": sum(row["same_candidate_ids_and_order"] is False for row in paired),
        "candidate_pool_unverified": sum(row["same_candidate_ids_and_order"] is None for row in paired),
    }
    for category in ("unchanged", "order_only", "selection_changed"):
        rows = [row for row in paired if row["category"] == category]
        recall = [
            row["evidence_recall_delta_right_minus_left"]
            for row in rows
            if row["evidence_recall_delta_right_minus_left"] is not None
        ]
        hits = [
            row["evidence_hit_delta_right_minus_left"]
            for row in rows
            if row["evidence_hit_delta_right_minus_left"] is not None
        ]
        answer_rows = [row for row in rows if row["answer_flip"] or (
            isinstance(row["left_answer_correct"], bool)
            and isinstance(row["right_answer_correct"], bool)
        )]
        right_wins = sum(row["right_win"] for row in answer_rows)
        left_wins = sum(row["left_win"] for row in answer_rows)
        summaries["categories"][category] = {
            "questions": len(rows),
            "mean_evidence_recall_delta_right_minus_left": _mean(recall),
            "mean_evidence_hit_delta_right_minus_left": _mean(hits),
            "answer_scored_questions": len(answer_rows),
            "right_wins": right_wins,
            "left_wins": left_wins,
            "net_answer_delta": (
                (right_wins - left_wins) / len(answer_rows)
                if answer_rows
                else None
            ),
            "answer_flips": sum(row["answer_flip"] for row in answer_rows),
        }

    order_rows = [row for row in paired if row["category"] == "order_only"]
    summaries["order_only_invariance_check"] = {
        "questions": len(order_rows),
        "evidence_recall_anomalies": sum(
            row["evidence_recall_delta_right_minus_left"] not in (0, None)
            for row in order_rows
        ),
        "evidence_hit_anomalies": sum(
            row["evidence_hit_delta_right_minus_left"] not in (0, None)
            for row in order_rows
        ),
    }
    counterfactual_counts = Counter(
        row["counterfactual_category"] for row in paired
    )
    summaries["counterfactual_preserve_selected_order"] = {
        "categories": {
            category: counterfactual_counts.get(category, 0)
            for category in ("unchanged", "order_only", "selection_changed")
        },
        "definition": "Reorder the right-hand selected set back to candidate-pool order without changing membership.",
    }
    return summaries, paired


def run_audit(
    run_a: str | Path,
    run_b: str | Path,
    left_method: str,
    right_method: str,
    output: str | Path,
    label: str,
) -> dict[str, Any]:
    left_path = Path(run_a)
    right_path = Path(run_b)
    left = load_records(left_path / "records.jsonl")
    right = load_records(right_path / "records.jsonl")
    summary, paired = summarize_pairs(left, right, left_method, right_method)
    summary.update(
        {
            "label": label,
            "left_run": str(left_path),
            "right_run": str(right_path),
            "limitations": [
                "Evidence recall and hit count isolate selected-set quality because they ignore order.",
                "An order_only answer flip is observational evidence from recorded generations, not a randomized causal estimate.",
                "Cross-run comparisons can also contain generation nondeterminism; unchanged rows are a residual check.",
            ],
        }
    )
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / f"{label}-summary.json"
    cases_path = out / f"{label}-cases.jsonl"
    if summary_path.exists() or cases_path.exists():
        raise FileExistsError("Audit outputs already exist; use a new output directory or label")
    with summary_path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False))
    with cases_path.open("x", encoding="utf-8") as handle:
        for row in paired:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--right", "--v10", dest="right", required=True, help="Later run directory")
    parser.add_argument("--left", "--v9", dest="left", required=True, help="Earlier run directory")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    output = Path(args.output)
    if (output / "summary.json").exists():
        raise FileExistsError("Combined audit already exists")
    summaries = {
        "right_m0_vs_m3": run_audit(
            args.right, args.right, "M0", "M3", output, "right_m0_vs_m3"
        ),
        "left_m3_vs_right_m3": run_audit(
            args.left, args.right, "M3", "M3", output, "left_m3_vs_right_m3"
        ),
    }
    combined = {
        "audits": summaries,
        "source_runs": {"left": args.left, "right": args.right},
        "interpretation": {
            "selected_set": "Use order-invariant evidence recall/hit deltas, especially in selection_changed rows.",
            "order_only": "Use rows with identical selected ID sets but different order; answer flips quantify observed context-order sensitivity.",
        },
    }
    (output / "summary.json").write_text(
        json.dumps(combined, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    for name, summary in summaries.items():
        print(name, json.dumps(summary["categories"], ensure_ascii=False), flush=True)
    print(f"WROTE {output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
