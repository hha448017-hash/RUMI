"""CLI for paired LongMemEval retrieval comparisons."""
from __future__ import annotations

import argparse
import json

from rumi.comparison import compare_runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True, help="Baseline run directory")
    parser.add_argument("--candidate", required=True, help="Candidate run directory")
    parser.add_argument("--output", required=True, help="Comparison JSON path")
    parser.add_argument("--cutoffs", default="1,5,10,20", help="Comma-separated retrieval cutoffs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    cutoffs = [int(value.strip()) for value in args.cutoffs.split(",") if value.strip()]
    result = compare_runs(args.baseline, args.candidate, args.output, cutoffs, args.seed)
    for method, value in result["methods"].items():
        r5 = value["metrics"]["evidence_recall_at_5"]
        qa = value["metrics"]["answer_accuracy"]
        print(f"{method}: paired={value['n']} R@5 candidate-baseline={r5['mean']} CI95={r5['ci95']} "
              f"QA candidate-baseline={qa['mean']} CI95={qa['ci95']}")
    print(json.dumps({"paired_records": result["paired_records"], "output": args.output}, ensure_ascii=False))


if __name__ == "__main__":
    main()
