"""Controlled multi-memory agent environment for RUMI Phase 2.

Each task has a query, a candidate memory set, and a known latent utility for
each memory.  A selected set succeeds when at least one selected memory
provides support; the agent receives only one task-level binary feedback for
the whole set.  Updating every selected memory with that feedback is therefore
an explicit coarse credit-assignment stress test.
"""
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import logging
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import yaml

from .config import validate_experiment
from .experiment import json_write, git_info, make_models
from .memory import Memory, MemoryBank
from .metrics import paired_bootstrap, recovery
from .synthetic import generate


def _softmax(values, temperature):
    values = np.asarray(values, dtype=float)
    shifted = (values - values.max()) / temperature
    weights = np.exp(shifted)
    return weights / weights.sum()


def _success_probability(ids, candidate_scores, truth, id_to_position, scale):
    support = []
    for key in ids:
        position = id_to_position[key]
        support.append(min(.95, float(truth[position] * candidate_scores[position] * scale)))
    return float(1. - np.prod(1. - np.asarray(support, dtype=float))) if support else 0.


def _method_names(c, mode="controlled"):
    names = ["similarity", "independent", "hierarchical"]
    if c.get("include_noise_aware", False):
        names.append("noise_aware_hierarchical")
    if c.get("include_noise_estimated", False):
        names.append("estimated_noise_hierarchical")
    return names


def run(c, output, model_config=None):
    validate_experiment(c, online=False)
    if not 1 <= c["candidate_count"] <= c["n_memories"]:
        raise ValueError("Require 1 <= candidate_count <= n_memories")
    if not 1 <= c["top_k"] <= c["candidate_count"]:
        raise ValueError("Require 1 <= top_k <= candidate_count")
    temperature = float(c.get("relevance_temperature", .25))
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("relevance_temperature must be positive")
    scale = float(c.get("contribution_scale", 3.0))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("contribution_scale must be positive")

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.yaml").write_text(yaml.safe_dump(c, sort_keys=False), encoding="utf-8")
    if model_config:
        (output / "model.yaml").write_text(yaml.safe_dump(model_config, sort_keys=False), encoding="utf-8")

    logger = logging.getLogger(f"rumi.controlled.{output}")
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(output / "run.log", encoding="utf-8")
    logger.addHandler(handler)
    source_root = Path(__file__).parent
    environment = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "controlled_multi_memory",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {k: importlib.metadata.version(k) for k in ("numpy", "PyYAML")},
        "git": git_info(),
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(source_root.glob("*.py"))},
        "dataset_split": "synthetic/generated; no external benchmark or held-out tuning",
        "model_checkpoint": "not used: controlled CPU experiment",
        "credit_assignment": "one binary task feedback copied to every selected memory",
        "oracle_usage": "oracle utility used only to calculate expected regret; never used for selection or updates",
    }
    json_write(output / "environment.json", environment)

    methods_for_count = _method_names(c)
    total_units = len(c["conditions"]) * len(c["seeds"]) * len(methods_for_count)
    completed_units = 0
    started = time.time()
    progress_path = output / "progress.json"
    current = {"condition": None, "seed": None, "method": None}

    def update_progress(status, error=None):
        payload = {
            "status": status,
            "completed_units": completed_units,
            "total_units": total_units,
            "current_condition": current["condition"],
            "current_seed": current["seed"],
            "current_method": current["method"],
            "elapsed_seconds": round(time.time() - started, 3),
        }
        if error:
            payload["error"] = error
        json_write(progress_path, payload)

    update_progress("initializing")
    print(f"PROGRESS_FILE: {progress_path.resolve()}", flush=True)
    print(f"MONITOR_COMMAND: watch -n 10 'cat {progress_path.resolve()}'", flush=True)

    fields = [
        "condition", "seed", "method", "timestep", "query_id", "selected_ids",
        "selected_count", "oracle_ids", "task_success_probability",
        "oracle_success_probability", "expected_regret", "latent_success",
        "observed_feedback", "feedback_available", "reranked",
        "estimated_false_positive", "estimated_false_negative",
    ]
    aggregate = []
    per_memory = []
    try:
        with (output / "records.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for condition in c["conditions"]:
                for seed in c["seeds"]:
                    world = generate(c, condition, seed)
                    models = make_models(world, c, condition)
                    methods = {"similarity": None, **models}
                    rng = np.random.default_rng(seed + 200000)
                    schedule = rng.choice(c["n_memories"], c["timesteps"], p=world.reuse)
                    draws = rng.random((c["timesteps"], 3))

                    bank_template = MemoryBank()
                    for i, group in enumerate(world.groups):
                        bank_template.add(Memory(str(i), f"Synthetic memory {i}",
                                                 world.embeddings[i].tolist(), str(group)))

                    for method, model in methods.items():
                        current.update(condition=condition["name"], seed=seed, method=method)
                        update_progress("running")
                        bank = MemoryBank()
                        for i, group in enumerate(world.groups):
                            bank.add(Memory(str(i), f"Synthetic memory {i}",
                                            world.embeddings[i].tolist(), str(group)))
                        successes, expected_successes, expected_regrets, changes = [], [], [], []
                        for timestep, query_id in enumerate(schedule):
                            query = world.embeddings[int(query_id)]
                            candidates = bank.candidates(query, c["candidate_count"])
                            candidate_ids = [key for key, _ in candidates]
                            candidate_sims = np.asarray([score for _, score in candidates], dtype=float)
                            relevance = _softmax(candidate_sims, temperature)
                            id_to_position = {key: pos for pos, key in enumerate(candidate_ids)}
                            # Convert candidate-local relevance to a global vector for
                            # compact probability calculations below.
                            candidate_relevance = np.zeros(c["n_memories"], dtype=float)
                            for pos, key in enumerate(candidate_ids):
                                candidate_relevance[int(key)] = relevance[pos]
                            oracle_order = sorted(candidate_ids,
                                                  key=lambda key: (-world.truth[int(key)] * candidate_relevance[int(key)], key))
                            oracle_ids = oracle_order[:c["top_k"]]
                            oracle_probability = _success_probability(
                                oracle_ids, candidate_relevance, world.truth,
                                {str(i): i for i in range(c["n_memories"])}, scale)

                            if method == "similarity":
                                selected = bank.select_from_candidates(candidates, c["top_k"])
                            else:
                                selected = bank.select_from_candidates(
                                    candidates, c["top_k"], model, c["utility_weight"])
                            selected_probability = _success_probability(
                                selected, candidate_relevance, world.truth,
                                {str(i): i for i in range(c["n_memories"])}, scale)
                            latent = int(draws[timestep, 0] < selected_probability)
                            rate = condition["false_negative"] if latent else condition["false_positive"]
                            observed = 1 - latent if draws[timestep, 1] < rate else latent
                            available = bool(draws[timestep, 2] < c["feedback_probability"])
                            if model and available:
                                # Deliberately coarse assignment: all selected
                                # memories receive the same task-level feedback.
                                for key in selected:
                                    model.update(key, observed)
                            rates = model.noise_rates() if model and hasattr(model, "noise_rates") else (None, None)
                            writer.writerow({
                                "condition": condition["name"], "seed": seed, "method": method,
                                "timestep": timestep, "query_id": int(query_id),
                                "selected_ids": json.dumps(selected), "selected_count": len(selected),
                                "oracle_ids": json.dumps(oracle_ids),
                                "task_success_probability": selected_probability,
                                "oracle_success_probability": oracle_probability,
                                "expected_regret": oracle_probability - selected_probability,
                                "latent_success": latent,
                                "observed_feedback": observed if available else "",
                                "feedback_available": int(available),
                                "reranked": int(selected != candidate_ids[:c["top_k"]]),
                                "estimated_false_positive": rates[0],
                                "estimated_false_negative": rates[1],
                            })
                            successes.append(latent)
                            expected_successes.append(selected_probability)
                            expected_regrets.append(oracle_probability - selected_probability)
                            changes.append(int(selected != candidate_ids[:c["top_k"]]))

                        estimates = [model.estimate(str(i)) if model else None
                                     for i in range(c["n_memories"])]
                        scores = [e.mean if e else .5 for e in estimates]
                        counts = [e.feedback_count if e else 0 for e in estimates]
                        recovery_metrics = recovery(world.truth, scores, counts,
                                                    c["sparse_threshold"]) if model else {}
                        result = dict(
                            condition=condition["name"], seed=seed, method=method,
                            task_success=float(np.mean(successes)),
                            expected_success=float(np.mean(expected_successes)),
                            oracle_expected_success=float(np.mean([
                                # Oracle probabilities are stored in the records;
                                # recomputing from the final rows is unnecessary.
                                x + y for x, y in zip(expected_successes, expected_regrets)
                            ])),
                            expected_regret=float(np.mean(expected_regrets)),
                            rerank_rate=float(np.mean(changes)),
                            selected_unique=int(len({key for key in bank.memories
                                                     if bank.memories[key].retrieval_count > 0})),
                            max_exposure_share=float(max(m.retrieval_count for m in bank.memories.values())
                                                    / max(1, sum(m.retrieval_count for m in bank.memories.values()))),
                        )
                        result.update(recovery_metrics)
                        aggregate.append(result)
                        for i, estimate in enumerate(estimates):
                            per_memory.append({
                                "condition": condition["name"], "seed": seed, "method": method,
                                "memory_id": str(i), "group_id": int(world.groups[i]),
                                "true_utility": float(world.truth[i]),
                                "estimate": estimate.mean if estimate else None,
                                "variance": estimate.variance if estimate else None,
                                "feedback_count": estimate.feedback_count if estimate else 0,
                                "retrieval_count": bank.memories[str(i)].retrieval_count,
                            })
                        logger.info("condition=%s seed=%s method=%s metrics=%s",
                                    condition["name"], seed, method, result)
                        completed_units += 1
                        update_progress("running")
                        print(f"PROGRESS units={completed_units}/{total_units} "
                              f"condition={condition['name']} seed={seed} method={method}",
                              flush=True)

        pairs = [("independent", "similarity"),
                 ("hierarchical", "similarity"),
                 ("hierarchical", "independent")]
        if c.get("include_noise_aware", False):
            pairs += [("noise_aware_hierarchical", "similarity"),
                      ("noise_aware_hierarchical", "hierarchical")]
        if c.get("include_noise_estimated", False):
            pairs += [("estimated_noise_hierarchical", "similarity"),
                      ("estimated_noise_hierarchical", "hierarchical")]
        comparisons = []
        for condition in c["conditions"]:
            for left, right in pairs:
                for metric in ("task_success", "expected_regret"):
                    values = {(r["method"], r["seed"]): r[metric]
                              for r in aggregate if r["condition"] == condition["name"]}
                    differences = [values[(left, seed)] - values[(right, seed)]
                                   for seed in c["seeds"]
                                   if (left, seed) in values and (right, seed) in values]
                    if differences:
                        comparisons.append({
                            "condition": condition["name"],
                            "comparison": f"{left} minus {right}",
                            "metric": metric,
                            **paired_bootstrap(differences, c["bootstrap_samples"]),
                        })
        summary = {
            "mode": "controlled_multi_memory",
            "per_seed": aggregate,
            "paired_comparisons": comparisons,
            "limitations": [
                "Synthetic controlled environment; not evidence of real LLM task gains.",
                "Oracle utility is used only for expected regret calculation.",
                "One task-level feedback label is copied to every selected memory; this deliberately stresses credit assignment.",
                "Task success is an independent-support model with fixed contribution scale and relevance temperature.",
                "Known-rate noise correction is an online fractional latent-count approximation.",
                "Estimated noise rates require informative priors because binary feedback alone is not identifiable.",
            ],
        }
        json_write(output / "summary.json", summary)
        json_write(output / "memory_estimates.json", per_memory)
        logger.info("Completed successfully")
        current.update(condition=None, seed=None, method=None)
        update_progress("completed")
        return summary
    except Exception as exc:
        update_progress("failed", f"{type(exc).__name__}: {exc}")
        logger.exception("Run failed")
        raise
    finally:
        handler.close()
        logger.removeHandler(handler)
