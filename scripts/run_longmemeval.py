"""Chronological LongMemEval-S runner with evidence-only evaluation labels."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import yaml

from rumi.longmemeval import (HashTfidfEncoder, LongMemEvalDataset, add_sessions,
                              BM25Index, answer_match, new_methods)
from rumi.dense import BertDenseEncoder
from rumi.qwen import QwenClient, TransformersQwenClient


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/longmemeval.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.limit is not None:
        config["limit"] = args.limit
    if config["answer_mode"] not in ("retrieval_only", "qwen"):
        raise ValueError("answer_mode must be retrieval_only or qwen")
    if config["feedback_mode"] not in ("none", "answer_match"):
        raise ValueError("feedback_mode must be none or answer_match")
    if config["answer_mode"] == "qwen" and config["feedback_mode"] != "answer_match":
        raise ValueError("qwen mode requires feedback_mode=answer_match or an explicit none")
    if not 1 <= config["top_k"] <= config["candidate_count"]:
        raise ValueError("Require 1 <= top_k <= candidate_count")
    if config["feedback_mode"] == "answer_match" and config["answer_mode"] != "qwen":
        raise ValueError("answer_match feedback requires qwen answers")
    retrieval_backend = config.get("retrieval_backend", "hash_tfidf")
    if retrieval_backend not in ("hash_tfidf", "bm25", "bert_dense"):
        raise ValueError("retrieval_backend must be hash_tfidf, bm25, or bert_dense")
    progress_every = int(config.get("progress_every", 1))
    if progress_every < 1:
        raise ValueError("progress_every must be a positive integer")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    dataset = LongMemEvalDataset.load(config["data_path"], config.get("limit"))
    if retrieval_backend == "bert_dense":
        encoder = BertDenseEncoder(config["dense_model_path"], config.get("dense_max_length", 256),
                                   config.get("dense_batch_size", 8), config.get("dense_device"))
    else:
        encoder = HashTfidfEncoder(config["embedding_features"])
    methods = new_methods(config["n_groups"])
    bm25_indexes = ({name: BM25Index(config.get("bm25_k1", 1.2), config.get("bm25_b", .75))
                     for name in methods} if retrieval_backend == "bm25" else {})
    ordered_examples = dataset.chronological()
    records_path = out / "records.jsonl"
    progress_path = out / "progress.json"
    run_started = time.time()
    total_questions = len(ordered_examples)
    total_records = total_questions * len(methods)
    write_json(progress_path, {"status": "initializing", "completed_questions": 0,
                               "total_questions": total_questions, "completed_records": 0,
                               "total_records": total_records, "elapsed_seconds": 0.0})
    print(f"PROGRESS_FILE: {progress_path.resolve()}", flush=True)
    print(f"MONITOR_COMMAND: watch -n 10 'cat {progress_path.resolve()}'", flush=True)
    client = None
    if config["answer_mode"] == "qwen":
        qwen_config = {"base_url": config.get("qwen_base_url", "http://127.0.0.1:8000/v1"),
                       "served_model_name": config["qwen_model"],
                       "model_path": config.get("qwen_model_path", "/root/autodl-tmp/Qwen3-14B"),
                       "temperature": config["temperature"], "top_p": config["top_p"],
                       "max_tokens": config["max_tokens"], "seed": config["seed"],
                       "thinking": config["thinking"], "tools": [], "tool_choice": "none",
                       "timeout_seconds": 300}
        backend = config.get("qwen_backend", "vllm")
        client = TransformersQwenClient(qwen_config) if backend == "transformers" else QwenClient(qwen_config)
        client.health()
    random.seed(config["seed"])
    rng = np.random.default_rng(config["seed"])
    records = []
    records_handle = records_path.open("w", encoding="utf-8")
    for index, example in enumerate(ordered_examples):
        for method in methods.values():
            new_sessions = add_sessions(method, example.sessions, encoder)
            if retrieval_backend == "bm25":
                for session in new_sessions:
                    bm25_indexes[method.name].add(session.session_id, session.text)
        query = encoder.encode([example.question])[0]
        for method in methods.values():
            candidate_count = min(config["candidate_count"], len(method.bank.memories))
            if retrieval_backend == "bm25":
                candidates = bm25_indexes[method.name].candidates(example.question, candidate_count)
            else:
                candidates = method.bank.candidates(query, candidate_count)
            before = {key: method.utility.score(key) for key, _ in candidates} if method.utility else {}
            if method.name == "similarity":
                selected = method.bank.select_from_candidates(candidates,
                                                              min(config["top_k"], len(candidates)))
                ranked_ids = method.bank.rank_from_candidates(candidates)
            else:
                selected = method.bank.select_from_candidates(candidates,
                                                              min(config["top_k"], len(candidates)),
                                                              method.utility, config["utility_weight"])
                ranked_ids = method.bank.rank_from_candidates(candidates, method.utility,
                                                              config["utility_weight"])
            selected_set = set(selected)
            evidence_hit = len(selected_set & example.answer_session_ids)
            response = None
            correct = None
            observed = None
            if client:
                context = [{"id": key, "content": method.bank.memories[key].content} for key in selected]
                result = client.chat([{"role": "system", "content": "Answer using retrieved memory. If evidence is missing, say you do not know."},
                                      {"role": "user", "content": json.dumps({"question": example.question,
                                                                                 "memories": context}, ensure_ascii=False)}])
                response = result["choices"][0]["message"].get("content", "") or ""
                correct = answer_match(response, example.answer)
                if config["feedback_mode"] == "answer_match":
                    observed = int(correct)
                    if rng.random() < config["feedback_noise"]:
                        observed = 1 - observed
                    if method.utility:
                        for key in selected:
                            method.utility.update(key, observed)
            after = {key: method.utility.score(key) for key in selected} if method.utility else {}
            row = {"index": index, "question_id": example.question_id, "question_type": example.question_type,
                   "question_date": example.question_date, "method": method.name,
                   "retrieval_backend": retrieval_backend,
                   "memory_bank_size": len(method.bank.memories), "candidate_count": len(candidates),
                   "candidate_ids": [key for key, _ in candidates], "ranked_ids": ranked_ids,
                   "selected_ids": selected, "evidence_session_ids": sorted(example.answer_session_ids),
                   "evidence_hit_count": evidence_hit, "evidence_recall_at_k": evidence_hit / max(1, len(example.answer_session_ids)),
                   "reranked": int(method.name != "similarity" and selected != ranked_ids[:len(selected)]),
                   "utility_before": before, "utility_after": after,
                   "feedback_available": int(observed is not None), "observed_feedback": observed,
                   "answer_correct": correct, "response": response}
            records.append(row)
            records_handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            records_handle.flush()
            completed_records = len(records)
            completed_questions = completed_records // len(methods)
            write_json(progress_path, {"status": "running", "completed_questions": completed_questions,
                                       "total_questions": total_questions, "completed_records": completed_records,
                                       "total_records": total_records, "current_question": index + 1,
                                       "current_question_id": example.question_id, "current_method": method.name,
                                       "elapsed_seconds": round(time.time() - run_started, 3)})
            if completed_records % len(methods) == 0 and completed_questions % progress_every == 0:
                print(f"PROGRESS questions={completed_questions}/{total_questions} "
                      f"records={completed_records}/{total_records} "
                      f"elapsed={time.time() - run_started:.1f}s", flush=True)
    records_handle.close()
    limitations = [
        "Evidence labels are evaluation-only and never enter utility updates.",
        "Task-level feedback is propagated to all selected memories; this is an explicit noisy credit-assignment stress test.",
        "Answer matching is substring-based and should be supplemented by the official judge for paper reporting.",
    ]
    if retrieval_backend == "hash_tfidf":
        limitations.append("Hash-TFIDF is a deterministic lexical baseline, not a learned semantic encoder.")
    elif retrieval_backend == "bm25":
        limitations.append("BM25 is a deterministic lexical baseline; it is not a learned semantic encoder.")
    else:
        limitations.append("BERT mean pooling is a local dense baseline; it is not instruction-tuned retrieval.")
    summary = {"dataset": dataset.manifest(), "config": config, "questions": len(dataset.examples),
               "methods": {}, "limitations": limitations}
    for name in methods:
        subset = [r for r in records if r["method"] == name]
        def avg(key):
            values = [r[key] for r in subset if r[key] is not None]
            return float(np.mean(values)) if values else None
        summary["methods"][name] = {"questions": len(subset), "mean_evidence_recall_at_k": avg("evidence_recall_at_k"),
                                    "evidence_hit_rate": float(np.mean([r["evidence_hit_count"] > 0 for r in subset])),
                                    "rerank_rate": avg("reranked"), "answer_accuracy": avg("answer_correct"),
                                    "feedback_updates": int(sum(r["feedback_available"] for r in subset))}
    (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    write_json(out / "summary.json", summary)
    write_json(out / "dataset_manifest.json", dataset.manifest())
    write_json(progress_path, {"status": "completed", "completed_questions": total_questions,
                               "total_questions": total_questions, "completed_records": len(records),
                               "total_records": total_records, "elapsed_seconds": round(time.time() - run_started, 3)})
    print(json.dumps(summary["methods"], indent=2), flush=True)


if __name__ == "__main__":
    main()
