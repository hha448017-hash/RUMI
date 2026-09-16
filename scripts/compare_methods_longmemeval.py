"""CLI for paired method comparisons within one LongMemEval run."""
from __future__ import annotations

import argparse
import json

from rumi.comparison import compare_run_methods


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="Run directory")
    parser.add_argument("--baseline-method", default="similarity")
    parser.add_argument("--candidate-methods", default="independent,hierarchical")
    parser.add_argument("--output", required=True)
    parser.add_argument("--cutoffs", default="1,5,10,20")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    cutoffs = [int(value.strip()) for value in args.cutoffs.split(",") if value.strip()]
    candidates = [value.strip() for value in args.candidate_methods.split(",") if value.strip()]
    result = compare_run_methods(args.run, args.baseline_method, candidates, args.output, cutoffs, args.seed)
    for method, comparison in result["comparisons"].items():
        for metric_name in ("evidence_recall_at_5", "answer_accuracy"):
            metric = comparison["metrics"][metric_name]
            print(f"{method} {metric_name}: diff={metric['mean']} CI95={metric['ci95']}")
    print(json.dumps({"run": args.run, "output": args.output}, ensure_ascii=False))


if __name__ == "__main__":
    main()
