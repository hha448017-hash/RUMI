"""Paired comparisons for two LongMemEval JSONL runs."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np

from .evaluation import normalize_cutoffs


def read_records(records_path) -> dict[tuple[str, str], dict]:
    """Read records keyed by question and method, rejecting duplicate keys."""
    path = Path(records_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    rows = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}") from exc
            if not isinstance(row, dict) or not row.get("question_id") or not row.get("method"):
                raise ValueError(f"Record on line {line_number} is missing question_id or method")
            key = (str(row["question_id"]), str(row["method"]))
            if key in rows:
                raise ValueError(f"Duplicate question/method record: {key}")
            rows[key] = row
    return rows


def _ranking(row: dict) -> tuple[list[str], str]:
    ranked = row.get("ranked_ids")
    if isinstance(ranked, list):
        return [str(value) for value in ranked], "ranked"
    selected = row.get("selected_ids", [])
    return ([str(value) for value in selected] if isinstance(selected, list) else []), "selected"


def retrieval_value(row: dict, cutoff: int, metric: str):
    ranking, source = _ranking(row)
    if source == "selected" and cutoff > len(ranking):
        return None
    evidence_value = row.get("evidence_session_ids")
    if not isinstance(evidence_value, list):
        return None
    evidence = {str(value) for value in evidence_value}
    hits = len(set(ranking[:cutoff]) & evidence)
    if metric == "recall":
        return hits / max(1, len(evidence))
    if metric == "hit_rate":
        return float(hits > 0)
    raise ValueError(f"Unknown retrieval metric: {metric}")


def _bootstrap(values: Iterable[float], seed: int, samples: int = 2000) -> dict:
    values = np.asarray(list(values), dtype=float)
    if values.size == 0:
        return {"n": 0, "mean": None, "ci95": [None, None],
                "candidate_wins": 0, "candidate_losses": 0, "ties": 0}
    rng = np.random.default_rng(seed)
    means = np.empty(samples, dtype=float)
    for index in range(samples):
        means[index] = np.mean(values[rng.integers(0, values.size, values.size)])
    low, high = np.quantile(means, [0.025, 0.975])
    return {
        "n": int(values.size),
        "mean": float(np.mean(values)),
        "ci95": [float(low), float(high)],
        "candidate_wins": int(np.sum(values > 0)),
        "candidate_losses": int(np.sum(values < 0)),
        "ties": int(np.sum(values == 0)),
    }


def _bucket_comparison(pairs: list[tuple[dict, dict]], cutoffs: tuple[int, ...], seed: int) -> dict:
    result = {"n": len(pairs), "metrics": {}}
    for cutoff in cutoffs:
        for metric in ("recall", "hit_rate"):
            differences = []
            baseline_values = []
            candidate_values = []
            for baseline, candidate in pairs:
                left = retrieval_value(baseline, cutoff, metric)
                right = retrieval_value(candidate, cutoff, metric)
                if left is None or right is None:
                    continue
                baseline_values.append(left)
                candidate_values.append(right)
                differences.append(right - left)
            stats = _bootstrap(differences, seed + cutoff * 101 + (0 if metric == "recall" else 1), 2000)
            if differences:
                stats["baseline_mean"] = float(np.mean(baseline_values))
                stats["candidate_mean"] = float(np.mean(candidate_values))
            else:
                stats["baseline_mean"] = None
                stats["candidate_mean"] = None
            result["metrics"][f"evidence_{metric}_at_{cutoff}"] = stats
    return result


def compare_records(baseline_records, candidate_records,
                    cutoffs: Iterable[int] = (1, 5, 10, 20), seed: int = 42) -> dict:
    """Compare two runs paired by question ID and method.

    Differences are candidate minus baseline. Bootstrap resampling is paired
    at the question/method trajectory level, so adaptive records are not
    treated as independent per-step observations.
    """
    cutoffs = normalize_cutoffs(cutoffs)
    baseline = read_records(baseline_records)
    candidate = read_records(candidate_records)
    common = sorted(set(baseline) & set(candidate))
    only_baseline = sorted(set(baseline) - set(candidate))
    only_candidate = sorted(set(candidate) - set(baseline))
    methods = sorted({method for _, method in common})
    output = {
        "baseline_records": len(baseline),
        "candidate_records": len(candidate),
        "paired_records": len(common),
        "only_baseline": len(only_baseline),
        "only_candidate": len(only_candidate),
        "cutoffs": list(cutoffs),
        "difference_direction": "candidate minus baseline",
        "methods": {},
    }
    for method in methods:
        method_keys = [key for key in common if key[1] == method]
        pairs = [(baseline[key], candidate[key]) for key in method_keys]
        method_result = _bucket_comparison(pairs, cutoffs, seed + sum(map(ord, method)))
        question_types = sorted({str(baseline[key].get("question_type", "unknown")) for key in method_keys})
        method_result["by_question_type"] = {}
        for question_type in question_types:
            type_pairs = [pair for key, pair in zip(method_keys, pairs)
                          if str(baseline[key].get("question_type", "unknown")) == question_type]
            method_result["by_question_type"][question_type] = _bucket_comparison(
                type_pairs, cutoffs, seed + sum(map(ord, method + "::" + question_type)))
        output["methods"][method] = method_result
    return output


def compare_runs(baseline_run, candidate_run, output=None,
                 cutoffs: Iterable[int] = (1, 5, 10, 20), seed: int = 42) -> dict:
    baseline_run = Path(baseline_run)
    candidate_run = Path(candidate_run)
    result = compare_records(baseline_run / "records.jsonl", candidate_run / "records.jsonl", cutoffs, seed)
    result["baseline_run"] = str(baseline_run)
    result["candidate_run"] = str(candidate_run)
    result["limitations"] = [
        "Pairs are formed by question_id and method; unmatched records are reported and excluded.",
        "Confidence intervals are paired bootstrap intervals over questions, with a fixed seed.",
        "This compares retrieval evidence labels only; it is not a QA judge or a causal estimate.",
    ]
    if output is not None:
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".tmp")
        temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        temporary.replace(target)
    return result
