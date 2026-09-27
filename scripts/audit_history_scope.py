"""Streaming, evaluation-only audit; never fits a model or modifies old runs."""
import argparse
import hashlib
import json
from pathlib import Path
from collections import defaultdict
from rumi.longmemeval import _iter_json_array, BM25Index


def run(data, records, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    by_question = defaultdict(list)
    for line in Path(records).read_text().splitlines():
        row = json.loads(line)
        by_question[row["question_id"]].append(row)
    sums = defaultdict(lambda: defaultdict(float))
    audit = []
    for index, raw in enumerate(_iter_json_array(data), 1):
        ids = set(raw["haystack_session_ids"])
        labels = set(raw["answer_session_ids"])
        bm25 = BM25Index()
        for key, turns in zip(raw["haystack_session_ids"], raw["haystack_sessions"]):
            text = "\n".join(f"{turn.get('role', '')}: {turn.get('content', '')}" for turn in turns
                             if str(turn.get("content", "")).strip())
            if text:
                bm25.add(key, text)
        candidates = [key for key, _ in bm25.candidates(raw["question"], 20)]
        item = {"question_id": raw["question_id"], "independent_bm25_top5": candidates[:5],
                "independent_bm25_top20": candidates,
                "independent_recall5": len(set(candidates[:5]) & labels) / max(1, len(labels)),
                "independent_oracle_recall20": len(set(candidates) & labels) / max(1, len(labels))}
        for row in by_question.pop(raw["question_id"], []):
            s = sums[row["method"]]
            outside = set(row["selected_ids"]) - ids
            s["questions"] += 1
            s["selected_slots"] += len(row["selected_ids"])
            s["outside_selected_slots"] += len(outside)
            s["questions_with_outside_selection"] += bool(outside)
            s["outside_candidate_slots"] += len(set(row["candidate_ids"]) - ids)
            s["candidate_slots"] += len(row["candidate_ids"])
        audit.append(item)
        if index % 50 == 0:
            print(f"HISTORY_AUDIT questions={index}/500", flush=True)
    if by_question:
        raise ValueError("Run contains questions missing from dataset")
    summary = {"questions": len(audit), "methods": dict(sums),
               "independent_bm25_recall5": sum(x["independent_recall5"] for x in audit)/len(audit),
               "independent_bm25_oracle_recall20": sum(x["independent_oracle_recall20"] for x in audit)/len(audit),
               "records_sha256": hashlib.sha256(Path(records).read_bytes()).hexdigest(),
               "scope": "evaluation-only; label metrics never enter retrieval or fitting"}
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    (output / "questions.json").write_text(json.dumps(audit))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--records", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    run(a.data, a.records, a.output)
