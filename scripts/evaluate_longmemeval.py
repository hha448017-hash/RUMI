"""CLI for the streaming LongMemEval retrieval evaluator."""
from __future__ import annotations

import argparse
import json

from rumi.evaluation import evaluate_run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="Run directory containing records.jsonl")
    parser.add_argument("--output", default=None, help="Evaluation JSON path (default: <run>/evaluation.json)")
    parser.add_argument("--cutoffs", default="1,5,10,20", help="Comma-separated retrieval cutoffs")
    args = parser.parse_args()
    cutoffs = [int(value.strip()) for value in args.cutoffs.split(",") if value.strip()]
    result = evaluate_run(args.run, args.output, cutoffs)
    print(json.dumps(result["methods"], indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
