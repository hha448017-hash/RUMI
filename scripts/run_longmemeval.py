"""Chronological LongMemEval-S runner with controlled RUMI feedback.

The runner keeps retrieval and memory-utility evaluation separate. In BM25
mode one shared, append-only index produces one candidate pool per question;
all methods then rerank exactly that pool. Feedback is queued, optionally
corrupted, and split fractionally across selected memories before utility
updates are applied.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import yaml

from rumi.feedback import attribution_weights, corrupt_feedback, weighted_update
from rumi.longmemeval import (HashTfidfEncoder, LongMemEvalDataset, add_sessions,
                              BM25Index, answer_match, new_methods)
from rumi.dense import BertDenseEncoder
from rumi.qwen import QwenClient, TransformersQwenClient


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                     allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _candidate_pool_hash(candidates):
    payload = json.dumps([[str(key), float(score)] for key, score in candidates],
                         ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _effective_utility_weight(config, method):
    """Return the utility weight after optional observation-reliability gating."""
    weight = (config["m3_utility_weight"]
              if method.kind == "rumi" else config["utility_weight"])
    if (method.kind == "rumi"
            and config.get("m3_reliability_weighting", False)
            and method.utility is not None):
        fp = float(getattr(method.utility, "false_positive", 0.))
        fn = float(getattr(method.utility, "false_negative", 0.))
        weight *= max(0., 1. - fp - fn)
    return weight


def _apply_due_feedback(method, step):
    """Apply all feedback events whose delay has elapsed; return event count."""
    due, pending = [], []
    for event in method.pending_feedback:
        (due if int(event["due_step"]) <= int(step) else pending).append(event)
    method.pending_feedback = pending
    for event in due:
        weighted_update(method.utility, event["selected_ids"],
                        event["credit_weights"], event["observed_feedback"],
                        event.get("effective_mass", 1.))
    return len(due)


def _flush_feedback(method):
    """Flush delayed events after the final question for a complete posterior."""
    count = 0
    for event in method.pending_feedback:
        weighted_update(method.utility, event["selected_ids"],
                        event["credit_weights"], event["observed_feedback"],
                        event.get("effective_mass", 1.))
        count += 1
    method.pending_feedback = []
    return count


def _validate_config(config):
    if config["answer_mode"] not in ("retrieval_only", "qwen"):
        raise ValueError("answer_mode must be retrieval_only or qwen")
    if config["feedback_mode"] not in ("none", "answer_match"):
        raise ValueError("feedback_mode must be none or answer_match")
    if config["answer_mode"] == "qwen" and config["feedback_mode"] not in (
            "none", "answer_match"):
        raise ValueError("qwen mode requires feedback_mode=answer_match or none")
    if config["answer_mode"] == "qwen":
        required_qwen = ("qwen_model", "seed", "thinking")
        missing_qwen = [key for key in required_qwen if key not in config]
        if missing_qwen:
            raise ValueError(
                "Missing Qwen config fields: " + ", ".join(missing_qwen)
            )
        qwen_backend = config.get("qwen_backend", "vllm")
        if qwen_backend not in ("vllm", "transformers"):
            raise ValueError("qwen_backend must be vllm or transformers")
        max_tokens = int(config.get("max_tokens", 256))
        max_input_tokens = int(config.get("max_input_tokens", 16000))
        temperature = float(config.get("temperature", .6))
        top_p = float(config.get("top_p", .95))
        if max_tokens < 1 or max_input_tokens < 8:
            raise ValueError("Qwen token limits must be positive")
        if (not np.isfinite(temperature) or temperature < 0
                or not np.isfinite(top_p) or not 0 < top_p <= 1):
            raise ValueError("Invalid Qwen temperature or top_p")
        config["qwen_backend"] = qwen_backend
        config["max_tokens"] = max_tokens
        config["max_input_tokens"] = max_input_tokens
        config["temperature"] = temperature
        config["top_p"] = top_p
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
    delay = int(config.get("feedback_delay_steps", 0))
    if delay < 0:
        raise ValueError("feedback_delay_steps must be nonnegative")
    symmetric = float(config.get("feedback_noise", 0.))
    fp = float(config.get("feedback_false_positive", symmetric))
    fn = float(config.get("feedback_false_negative", symmetric))
    if not all(0 <= value <= 1 for value in (symmetric, fp, fn)):
        raise ValueError("feedback noise rates must lie in [0, 1]")
    forgetting = float(config.get("forgetting_rate", 0.))
    if not 0 <= forgetting <= 1:
        raise ValueError("forgetting_rate must lie in [0, 1]")
    temperature = float(config.get("credit_temperature", .5))
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("credit_temperature must be positive")
    bonus = float(config.get("cold_start_bonus", 0.))
    if not np.isfinite(bonus) or bonus < 0:
        raise ValueError("cold_start_bonus must be nonnegative")
    utility_mix = float(config.get("credit_utility_mix", .35))
    if not np.isfinite(utility_mix) or not 0 <= utility_mix <= 1:
        raise ValueError("credit_utility_mix must lie in [0, 1]")
    uniform_mix = float(config.get("credit_uniform_mix", 0.))
    if not np.isfinite(uniform_mix) or not 0 <= uniform_mix <= 1:
        raise ValueError("credit_uniform_mix must lie in [0, 1]")
    negative_mass = float(config.get("negative_credit_mass", 1.))
    positive_mass = float(config.get("positive_credit_mass", 1.))
    if (not np.isfinite(negative_mass) or negative_mass < 0
            or not np.isfinite(positive_mass) or positive_mass < 0):
        raise ValueError("credit masses must be finite and nonnegative")
    m3_weight = float(config.get("m3_utility_weight",
                                 config.get("utility_weight", 0.)))
    if not np.isfinite(m3_weight) or m3_weight < 0:
        raise ValueError("m3_utility_weight must be nonnegative")
    m3_bonus = float(config.get("m3_cold_start_bonus", bonus))
    if not np.isfinite(m3_bonus) or m3_bonus < 0:
        raise ValueError("m3_cold_start_bonus must be nonnegative")
    utility_fp = float(config.get("utility_false_positive", 0.))
    utility_fn = float(config.get("utility_false_negative", 0.))
    if (not all(np.isfinite(value) and 0 <= value <= 1
                for value in (utility_fp, utility_fn))
            or utility_fp + utility_fn >= 1):
        raise ValueError(
            "utility noise rates must lie in [0, 1] and sum to less than one"
        )
    config["feedback_delay_steps"] = delay
    config["feedback_false_positive"] = fp
    config["feedback_false_negative"] = fn
    config["forgetting_rate"] = forgetting
    config["credit_temperature"] = temperature
    config["cold_start_bonus"] = bonus
    config["credit_utility_mix"] = utility_mix
    config["credit_uniform_mix"] = uniform_mix
    config["negative_credit_mass"] = negative_mass
    config["positive_credit_mass"] = positive_mass
    config["m3_utility_weight"] = m3_weight
    config["m3_cold_start_bonus"] = m3_bonus
    config["utility_false_positive"] = utility_fp
    config["utility_false_negative"] = utility_fn
    config["m3_noise_aware"] = bool(config.get("m3_noise_aware", True))
    config["fixed_candidate_pool"] = bool(
        config.get("fixed_candidate_pool", retrieval_backend == "bm25"))
    return retrieval_backend, progress_every


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/longmemeval.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.limit is not None:
        config["limit"] = args.limit
    retrieval_backend, progress_every = _validate_config(config)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    dataset = LongMemEvalDataset.load(config["data_path"], config.get("limit"))
    dataset_manifest = dataset.manifest()
    if retrieval_backend == "bert_dense":
        encoder = BertDenseEncoder(
            config["dense_model_path"], config.get("dense_max_length", 256),
            config.get("dense_batch_size", 8), config.get("dense_device"))
    else:
        encoder = HashTfidfEncoder(config["embedding_features"])

    requested_methods = config.get("methods", config.get("method_names"))
    methods = new_methods(
        config["n_groups"], config.get("utility_concentration", 12.),
        config.get("utility_grid_size", 81), requested_methods,
        config.get("utility_false_positive", 0.),
        config.get("utility_false_negative", 0.),
        config.get("m3_noise_aware", True))
    # Intentionally one append-only index, not one index per method.
    shared_bm25 = (BM25Index(config.get("bm25_k1", 1.2),
                             config.get("bm25_b", .75))
                   if retrieval_backend == "bm25" else None)
    ordered_examples = dataset.chronological()
    # The manifest only needs the file digest and diagnostics. Release the
    # duplicate references held by ``dataset.examples`` while the runner
    # processes the chronological list one question at a time.
    dataset.examples = []
    records_path = out / "records.jsonl"
    progress_path = out / "progress.json"
    run_started = time.time()
    total_questions = len(ordered_examples)
    total_records = total_questions * len(methods)
    write_json(progress_path, {"status": "initializing", "completed_questions": 0,
                               "total_questions": total_questions,
                               "completed_records": 0,
                               "total_records": total_records,
                               "elapsed_seconds": 0.0})
    print(f"PROGRESS_FILE: {progress_path.resolve()}", flush=True)
    print(f"MONITOR_COMMAND: watch -n 10 'cat {progress_path.resolve()}'", flush=True)

    client = None
    if config["answer_mode"] == "qwen":
        qwen_config = {
            "base_url": config.get("qwen_base_url", "http://127.0.0.1:8000/v1"),
            "served_model_name": config["qwen_model"],
            "model_path": config.get("qwen_model_path", "/root/autodl-tmp/Qwen3-14B"),
            "temperature": config["temperature"], "top_p": config["top_p"],
            "max_tokens": config["max_tokens"],
            "max_input_tokens": config["max_input_tokens"],
            "seed": config["seed"],
            "thinking": config["thinking"], "tools": [], "tool_choice": "none",
            "timeout_seconds": 300,
        }
        backend = config.get("qwen_backend", "vllm")
        client = (TransformersQwenClient(qwen_config)
                  if backend == "transformers" else QwenClient(qwen_config))
        client.health()

    random.seed(config["seed"])
    rng = np.random.default_rng(config["seed"])
    records = []
    feedback_applied_total = {name: 0 for name in methods}
    records_handle = records_path.open("w", encoding="utf-8")
    try:
        for index, example in enumerate(ordered_examples):
            # Chronological ingestion. BM25 receives each session exactly once.
            for method in methods.values():
                new_sessions = add_sessions(method, example.sessions, encoder)
                if shared_bm25 is not None:
                    for session in new_sessions:
                        shared_bm25.add(session.session_id, session.text)

            # Retrieval-only BM25 never reads embeddings or memory text after
            # candidate construction. Dropping these large Python objects is
            # essential in the 2 GiB no-card container; Qwen mode keeps them.
            if shared_bm25 is not None and client is None:
                for method in methods.values():
                    for memory in method.bank.memories.values():
                        memory.embedding = []
                        memory.content = ""
                    method.bank._matrix = None
                    method.bank._norms = None

            applied_before_query = {}
            for method in methods.values():
                if method.utility is not None and config["forgetting_rate"]:
                    method.utility.decay(1. - config["forgetting_rate"])
                applied = _apply_due_feedback(method, index)
                applied_before_query[method.name] = applied
                feedback_applied_total[method.name] += applied

            query = encoder.encode([example.question])[0]
            candidate_count = min(config["candidate_count"],
                                  min(len(method.bank.memories)
                                      for method in methods.values()))
            if shared_bm25 is not None:
                candidates = shared_bm25.candidates(example.question,
                                                    candidate_count)
            else:
                first_method = next(iter(methods.values()))
                candidates = first_method.bank.candidates(query, candidate_count)
            pool_hash = _candidate_pool_hash(candidates)
            # Use a common random number for the feedback channel across M0--M3
            # on this question.  Otherwise the shared RNG gives each method a
            # different noise draw, adding avoidable paired-comparison variance.
            feedback_draw = (
                float(rng.random())
                if client and config["feedback_mode"] == "answer_match"
                else None
            )

            for method in methods.values():
                if shared_bm25 is None and not config["fixed_candidate_pool"]:
                    candidates_for_method = method.bank.candidates(query,
                                                                    candidate_count)
                else:
                    candidates_for_method = list(candidates)
                before = ({key: method.utility.score(key)
                           for key, _ in candidates_for_method}
                          if method.utility else {})
                top_k = min(config["top_k"], len(candidates_for_method))
                if method.kind == "similarity":
                    selected = method.bank.select_from_candidates(
                        candidates_for_method, top_k)
                    ranked_ids = method.bank.rank_from_candidates(candidates_for_method)
                else:
                    utility_weight = _effective_utility_weight(config, method)
                    cold_start_bonus = (
                        config["m3_cold_start_bonus"]
                        if method.kind == "rumi"
                        else config["cold_start_bonus"])
                    selected = method.bank.select_from_candidates(
                        candidates_for_method, top_k, method.utility,
                        utility_weight, cold_start_bonus,
                        bool(config.get("rank_fusion", False)))
                    ranked_ids = method.bank.rank_from_candidates(
                        candidates_for_method, method.utility,
                        utility_weight, cold_start_bonus,
                        bool(config.get("rank_fusion", False)))

                evidence_hit = len(set(selected) & example.answer_session_ids)
                response = None
                correct = None
                observed = None
                credit = {}
                scheduled = False
                applied_now = 0
                applied_before = applied_before_query.get(method.name, 0)
                if client:
                    context = [{"id": key, "content": method.bank.memories[key].content}
                               for key in selected]
                    result = client.chat([
                        {"role": "system", "content":
                         "Answer using retrieved memory. If evidence is missing, say you do not know."},
                        {"role": "user", "content": json.dumps(
                            {"question": example.question, "memories": context},
                            ensure_ascii=False)},
                    ])
                    response = result["choices"][0]["message"].get("content", "") or ""
                    correct = answer_match(response, example.answer)
                    if config["feedback_mode"] == "answer_match":
                        observed = corrupt_feedback(
                            int(correct), rng, config.get("feedback_noise", 0.),
                            config["feedback_false_positive"],
                            config["feedback_false_negative"],
                            random_value=feedback_draw)
                        credit = attribution_weights(
                            selected, candidates_for_method, method.utility,
                            config["credit_temperature"],
                            config["m3_cold_start_bonus"],
                            config["credit_utility_mix"],
                            observed_feedback=observed,
                            uniform_mix=config["credit_uniform_mix"])
                        method.pending_feedback.append({
                            "created_step": index,
                            "due_step": index + config["feedback_delay_steps"],
                            "selected_ids": list(selected),
                            "credit_weights": credit,
                            "observed_feedback": int(observed),
                            "effective_mass": (
                                config["negative_credit_mass"]
                                if observed == 0
                                else config["positive_credit_mass"]),
                        })
                        scheduled = True
                        if config["feedback_delay_steps"] == 0:
                            applied_now = _apply_due_feedback(method, index)
                            feedback_applied_total[method.name] += applied_now
                after = ({key: method.utility.score(key) for key in selected}
                         if method.utility else {})
                row = {
                    "index": index, "question_id": example.question_id,
                    "question_type": example.question_type,
                    "question_date": example.question_date,
                    "method": method.name, "method_kind": method.kind,
                    "retrieval_backend": retrieval_backend,
                    "fixed_candidate_pool": int(shared_bm25 is not None and
                                                 config["fixed_candidate_pool"]),
                    "candidate_pool_hash": pool_hash if shared_bm25 is not None else (
                        pool_hash if config["fixed_candidate_pool"] else None),
                    "memory_bank_size": len(method.bank.memories),
                    "candidate_count": len(candidates_for_method),
                    "candidate_ids": [key for key, _ in candidates_for_method],
                    "ranked_ids": ranked_ids, "selected_ids": selected,
                    "evidence_session_ids": sorted(example.answer_session_ids),
                    "evidence_hit_count": evidence_hit,
                    "evidence_recall_at_k": evidence_hit / max(1, len(example.answer_session_ids)),
                    "reranked": int(
                        method.kind != "similarity"
                        and selected != [key for key, _ in
                                         candidates_for_method[:len(selected)]]),
                    "rank_fusion": int(bool(config.get("rank_fusion", False))),
                    "utility_before": before, "utility_after": after,
                    "credit_weights": credit,
                    "feedback_available": int(observed is not None),
                    "observed_feedback": observed,
                    "feedback_scheduled": int(scheduled),
                    "feedback_effective_mass": (
                        (config["negative_credit_mass"]
                         if observed == 0
                         else config["positive_credit_mass"])
                        if observed is not None else None),
                    "feedback_applied_now": applied_now,
                    "feedback_applied_before_query": applied_before,
                    "feedback_delay_steps": config["feedback_delay_steps"],
                    "pending_feedback_count": len(method.pending_feedback),
                    "answer_correct": correct, "response": response,
                }
                records.append(row)
                records_handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                records_handle.flush()
                completed_records = len(records)
                completed_questions = completed_records // len(methods)
                write_json(progress_path, {
                    "status": "running", "completed_questions": completed_questions,
                    "total_questions": total_questions,
                    "completed_records": completed_records,
                    "total_records": total_records,
                    "current_question": index + 1,
                    "current_question_id": example.question_id,
                    "current_method": method.name,
                    "elapsed_seconds": round(time.time() - run_started, 3),
                })
                if (completed_records % len(methods) == 0
                        and completed_questions % progress_every == 0):
                    print(f"PROGRESS questions={completed_questions}/{total_questions} "
                          f"records={completed_records}/{total_records} "
                          f"elapsed={time.time() - run_started:.1f}s", flush=True)
            # Release the parsed sessions once their chronological turn is
            # fully ingested; this keeps long CPU retrieval runs bounded.
            ordered_examples[index] = None
            example = None
        flushed = {method.name: _flush_feedback(method)
                   for method in methods.values()}
        for name, count in flushed.items():
            feedback_applied_total[name] += count
    finally:
        records_handle.close()

    limitations = [
        "Evidence labels are evaluation-only and never enter utility updates.",
        "BM25 uses one shared append-only candidate pool per question for all methods.",
        "Credit weights are retrieval-time responsibilities and sum to one; a task label is not broadcast as a full observation.",
        "Delayed and corrupted feedback are explicit configurable channel assumptions.",
        "Forgetting decays utility evidence toward the prior; it does not delete memory text.",
        "Answer matching is substring-based and should be supplemented by the official judge for paper reporting.",
    ]
    if retrieval_backend == "hash_tfidf":
        limitations.append("Hash-TFIDF is a deterministic lexical baseline, not a learned semantic encoder.")
    elif retrieval_backend == "bm25":
        limitations.append("BM25 is a deterministic lexical baseline; it is not a learned semantic encoder.")
    else:
        limitations.append("BERT mean pooling is a local dense baseline; it is not instruction-tuned retrieval.")
    label_map = {name: method.kind for name, method in methods.items()}
    summary = {
        "dataset": dataset_manifest, "config": config,
        "questions": dataset_manifest["questions"], "methods": {},
        "method_mapping": label_map, "delayed_feedback_flushed": flushed,
        "limitations": limitations,
    }
    for name in methods:
        subset = [r for r in records if r["method"] == name]

        def avg(key):
            values = [r[key] for r in subset if r[key] is not None]
            return float(np.mean(values)) if values else None

        summary["methods"][name] = {
            "questions": len(subset),
            "mean_evidence_recall_at_k": avg("evidence_recall_at_k"),
            "evidence_hit_rate": float(np.mean(
                [r["evidence_hit_count"] > 0 for r in subset])) if subset else None,
            "rerank_rate": avg("reranked"),
            "answer_accuracy": avg("answer_correct"),
            "feedback_scheduled": int(sum(r["feedback_scheduled"] for r in subset)),
            "feedback_applied_now": int(sum(r["feedback_applied_now"] for r in subset)),
            "feedback_applied_total": int(feedback_applied_total[name]),
        }
    (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    write_json(out / "summary.json", summary)
    write_json(out / "dataset_manifest.json", dataset_manifest)
    write_json(progress_path, {
        "status": "completed", "completed_questions": total_questions,
        "total_questions": total_questions, "completed_records": len(records),
        "total_records": total_records,
        "elapsed_seconds": round(time.time() - run_started, 3),
    })
    print(json.dumps(summary["methods"], indent=2), flush=True)


if __name__ == "__main__":
    main()
