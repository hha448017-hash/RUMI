"""Streaming evaluators for LongMemEval retrieval records.

The evaluator intentionally consumes only the JSONL records produced by the
runner. It never reads answer labels into the online method and it does not
call a language model judge; answer accuracy is reported only when a runner
record already contains an explicit ``answer_correct`` value.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Iterable


def normalize_cutoffs(cutoffs: Iterable[int] = (1, 5, 10, 20)) -> tuple[int, ...]:
    values = sorted({int(value) for value in cutoffs})
    if not values or any(value < 1 for value in values):
        raise ValueError("cutoffs must contain positive integers")
    return tuple(values)


class _Bucket:
    def __init__(self, cutoffs: tuple[int, ...]):
        self.cutoffs = cutoffs
        self.n = 0
        self.sources = Counter()
        self.recall_sum = defaultdict(float)
        self.recall_count = Counter()
        self.hit_sum = defaultdict(float)
        self.hit_count = Counter()
        self.answer_sum = 0.0
        self.answer_count = 0
        self.feedback_updates = 0

    def add(self, row: dict):
        self.n += 1
        ranked_value = row.get("ranked_ids")
        if isinstance(ranked_value, list):
            source = "ranked"
            ranking = [str(value) for value in ranked_value]
        else:
            # Older runs only stored the selected top-k. They remain useful
            # for R@k up to that stored depth, but must not be treated as a
            # complete ranking at larger cutoffs.
            source = "selected"
            selected = row.get("selected_ids", [])
            ranking = [str(value) for value in selected] if isinstance(selected, list) else []
        self.sources[source] += 1

        evidence_value = row.get("evidence_session_ids")
        if isinstance(evidence_value, list):
            evidence = {str(value) for value in evidence_value}
            denominator = max(1, len(evidence))
            for cutoff in self.cutoffs:
                if source == "selected" and cutoff > len(ranking):
                    continue
                hits = len(set(ranking[:cutoff]) & evidence)
                self.recall_sum[cutoff] += hits / denominator
                self.recall_count[cutoff] += 1
                self.hit_sum[cutoff] += float(hits > 0)
                self.hit_count[cutoff] += 1

        answer = row.get("answer_correct")
        if answer is not None:
            self.answer_sum += float(bool(answer))
            self.answer_count += 1
        self.feedback_updates += int(row.get("feedback_available", 0) or 0)

    @staticmethod
    def _mean(total: float, count: int):
        return total / count if count else None

    def finish(self) -> dict:
        result = {
            "n": self.n,
            "ranking_source_counts": dict(sorted(self.sources.items())),
            "answer_accuracy": self._mean(self.answer_sum, self.answer_count),
            "answer_accuracy_n": self.answer_count,
            "feedback_updates": self.feedback_updates,
        }
        for cutoff in self.cutoffs:
            result[f"evidence_recall_at_{cutoff}"] = self._mean(
                self.recall_sum[cutoff], self.recall_count[cutoff])
            result[f"evidence_recall_at_{cutoff}_n"] = self.recall_count[cutoff]
            result[f"evidence_hit_rate_at_{cutoff}"] = self._mean(
                self.hit_sum[cutoff], self.hit_count[cutoff])
            result[f"evidence_hit_rate_at_{cutoff}_n"] = self.hit_count[cutoff]
        return result


def evaluate_records(records_path, cutoffs: Iterable[int] = (1, 5, 10, 20)) -> dict:
    """Evaluate a LongMemEval ``records.jsonl`` file without loading it all."""
    cutoffs = normalize_cutoffs(cutoffs)
    path = Path(records_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    buckets = defaultdict(lambda: _Bucket(cutoffs))
    by_type = defaultdict(lambda: defaultdict(lambda: _Bucket(cutoffs)))
    source_counts = Counter()
    records = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}") from exc
            if not isinstance(row, dict) or not row.get("method"):
                raise ValueError(f"Record on line {line_number} is missing method")
            method = str(row["method"])
            question_type = str(row.get("question_type", "unknown"))
            buckets[method].add(row)
            by_type[method][question_type].add(row)
            source_counts["ranked" if isinstance(row.get("ranked_ids"), list) else "selected"] += 1
            records += 1

    methods = {}
    for method in sorted(buckets):
        value = buckets[method].finish()
        value["by_question_type"] = {
            question_type: by_type[method][question_type].finish()
            for question_type in sorted(by_type[method])
        }
        methods[method] = value
    return {
        "records": records,
        "cutoffs": list(cutoffs),
        "ranking_source_counts": dict(sorted(source_counts.items())),
        "methods": methods,
    }


def evaluate_run(run_dir, output=None, cutoffs: Iterable[int] = (1, 5, 10, 20)) -> dict:
    """Evaluate a run directory and write a compact JSON artifact."""
    run_dir = Path(run_dir)
    result = evaluate_records(run_dir / "records.jsonl", cutoffs)
    result["run_dir"] = str(run_dir)
    result["limitations"] = [
        "Retrieval metrics use the answer_session_ids/evidence labels only at evaluation time.",
        "Answer accuracy is copied from runner records; no official LongMemEval judge is invoked.",
        "Legacy records without ranked_ids are evaluated only up to their stored selected depth.",
    ]
    target = Path(output) if output is not None else run_dir / "evaluation.json"
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(target)
    return result
