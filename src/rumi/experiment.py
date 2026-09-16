import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import logging
from pathlib import Path
import platform
import subprocess
import numpy as np
import yaml
from .config import validate_experiment
from .memory import Memory, MemoryBank
from .metrics import recovery, paired_bootstrap
from .synthetic import generate, feedback
from .utility import (IndependentUtility, HierarchicalUtility,
                       EstimatedNoiseHierarchicalUtility,
                       NoiseAwareHierarchicalUtility)


def json_write(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def git_info():
    def command(*args):
        result = subprocess.run(["git", *args], capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None
    return {"commit": command("rev-parse", "HEAD"), "status": command("status", "--porcelain")}


def make_models(world, c, condition=None):
    groups = {str(i): str(g) for i, g in enumerate(world.groups)}
    models = {"independent": IndependentUtility(groups, c["prior_alpha"], c["prior_beta"]),
              "hierarchical": HierarchicalUtility(groups, c["group_concentration"], c["grid_size"])}
    if c.get("include_noise_aware", False):
        if condition is None:
            raise ValueError("A condition is required for the noise-aware estimator")
        models["noise_aware_hierarchical"] = NoiseAwareHierarchicalUtility(
            groups, c["group_concentration"], c["grid_size"],
            condition["false_positive"], condition["false_negative"])
    if c.get("include_noise_estimated", False):
        models["estimated_noise_hierarchical"] = EstimatedNoiseHierarchicalUtility(
            groups, c["group_concentration"], c["grid_size"],
            c.get("noise_prior_alpha", 1.), c.get("noise_prior_beta", 9.),
            c.get("noise_max_rate_sum", .9))
    return models


def run(c, output, mode="static", model_config=None):
    validate_experiment(c, online=mode == "online")
    if mode not in ("static", "online"):
        raise ValueError("Unknown mode")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output/"config.yaml").write_text(yaml.safe_dump(c, sort_keys=False), encoding="utf-8")
    if model_config:
        (output/"model.yaml").write_text(yaml.safe_dump(model_config, sort_keys=False), encoding="utf-8")
    logger = logging.getLogger(f"rumi.{output}")
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(output/"run.log", encoding="utf-8")
    logger.addHandler(handler)
    source_root = Path(__file__).parent
    source_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(source_root.glob("*.py"))}
    environment = {"started_utc": datetime.now(timezone.utc).isoformat(), "mode": mode,
                   "python": platform.python_version(), "platform": platform.platform(),
                   "packages": {k: importlib.metadata.version(k) for k in ("numpy", "PyYAML")},
                   "git": git_info(), "source_sha256": source_hashes,
                   "dataset_split": "synthetic/generated; no external benchmark or held-out tuning",
                   "model_checkpoint": "not used: synthetic experiment", "task_order": "records.csv timestep",
                   "noise_aware_estimator": "known rates with online latent-count correction"
                   if c.get("include_noise_aware", False) else "not included"}
    json_write(output/"environment.json", environment)
    aggregate = []
    per_memory = []
    progress_path = output / "progress.json"
    method_count = (2 + int(c.get("include_noise_aware", False))
                    + int(c.get("include_noise_estimated", False))
                    + (1 if mode == "online" else 0))
    total_units = len(c["conditions"]) * len(c["seeds"]) * method_count
    completed_units = 0
    started = datetime.now(timezone.utc)
    current = {"condition": None, "seed": None, "method": None}

    def update_progress(status, error=None):
        payload = {
            "status": status,
            "completed_units": completed_units,
            "total_units": total_units,
            "current_condition": current["condition"],
            "current_seed": current["seed"],
            "current_method": current["method"],
            "elapsed_seconds": round((datetime.now(timezone.utc) - started).total_seconds(), 3),
        }
        if error:
            payload["error"] = error
        json_write(progress_path, payload)

    update_progress("initializing")
    print(f"PROGRESS_FILE: {progress_path.resolve()}", flush=True)
    print(f"MONITOR_COMMAND: watch -n 10 'cat {progress_path.resolve()}'", flush=True)
    fields = ["condition", "seed", "method", "timestep", "memory_id", "latent_success", "observed_feedback",
              "feedback_available", "estimate_before", "estimate_after", "feedback_count", "reranked", "query_id",
              "estimated_false_positive", "estimated_false_negative"]
    try:
        with (output/"records.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for condition in c["conditions"]:
                for seed in c["seeds"]:
                    world = generate(c, condition, seed)
                    models = make_models(world, c, condition)
                    methods = {"similarity": None, **models} if mode == "online" else models
                    # Replay identical exogenous randomness for paired methods. No
                    # estimator sees latent_success, true utility, or noise rates.
                    rng = np.random.default_rng(seed+100000)
                    schedule = rng.choice(c["n_memories"], c["timesteps"], p=world.reuse)
                    draws = rng.random((c["timesteps"], 3))
                    for method, model in methods.items():
                        bank = MemoryBank()
                        for i, g in enumerate(world.groups):
                            bank.add(Memory(str(i), f"Synthetic memory {i}", world.embeddings[i].tolist(), str(g)))
                        successes, changes = [], []
                        current.update(condition=condition["name"], seed=seed, method=method)
                        update_progress("running")
                        for t, query_id in enumerate(schedule):
                            if mode == "online":
                                q = world.embeddings[query_id]
                                original = bank.candidates(q, 1)[0][0]
                                key = bank.retrieve(q, c["candidate_count"], 1, model, c["utility_weight"])[0]
                                reranked = int(key != original)
                            else:
                                key, reranked = str(query_id), 0
                                bank.memories[key].retrieval_count += 1
                            before = model.score(key) if model else .5
                            latent, observed = feedback(world.truth[int(key)], draws[t, 0], draws[t, 1], condition)
                            available = bool(draws[t, 2] < c["feedback_probability"])
                            if model and available:
                                model.update(key, observed)
                            after = model.estimate(key) if model else None
                            rates = model.noise_rates() if model and hasattr(model, "noise_rates") else (None, None)
                            writer.writerow(dict(condition=condition["name"], seed=seed, method=method, timestep=t,
                                                 memory_id=key, latent_success=latent, observed_feedback=observed if available else "",
                                                 feedback_available=int(available), estimate_before=before,
                                                 estimate_after=after.mean if after else .5,
                                                 feedback_count=after.feedback_count if after else "",
                                                 reranked=reranked, query_id=int(query_id),
                                                 estimated_false_positive=rates[0],
                                                 estimated_false_negative=rates[1]))
                            successes.append(latent)
                            changes.append(reranked)
                        estimates = [model.estimate(str(i)) if model else None for i in range(c["n_memories"])]
                        scores = [e.mean if e else .5 for e in estimates]
                        counts = [e.feedback_count if e else 0 for e in estimates]
                        result = recovery(world.truth, scores, counts, c["sparse_threshold"]) if model else {}
                        result.update(condition=condition["name"], seed=seed, method=method,
                                      task_success=float(np.mean(successes)), rerank_rate=float(np.mean(changes)))
                        aggregate.append(result)
                        for i, e in enumerate(estimates):
                            per_memory.append(dict(condition=condition["name"], seed=seed, method=method, memory_id=str(i),
                                                   group_id=int(world.groups[i]), true_utility=float(world.truth[i]),
                                                   estimate=scores[i], variance=e.variance if e else None,
                                                   feedback_count=counts[i], retrieval_count=bank.memories[str(i)].retrieval_count))
                        logger.info("condition=%s seed=%s method=%s metrics=%s", condition["name"], seed, method, result)
                        completed_units += 1
                        update_progress("running")
                        print(f"PROGRESS units={completed_units}/{total_units} condition={condition['name']} "
                              f"seed={seed} method={method}", flush=True)
        comparisons = []
        pairs = [("hierarchical", "independent")]
        if c.get("include_noise_aware", False):
            pairs += [("noise_aware_hierarchical", "independent"),
                      ("noise_aware_hierarchical", "hierarchical")]
        if c.get("include_noise_estimated", False):
            pairs += [("estimated_noise_hierarchical", "independent"),
                      ("estimated_noise_hierarchical", "hierarchical")]
        if mode == "online":
            pairs += [("independent", "similarity"), ("hierarchical", "similarity")]
        for condition in c["conditions"]:
            for left, right in pairs:
                for metric in (["task_success"] if mode == "online" else ["mae", "sparse_mae"]):
                    values = {(r["method"], r["seed"]): r.get(metric) for r in aggregate if r["condition"] == condition["name"]}
                    differences = [values[left, s]-values[right, s] for s in c["seeds"]
                                   if values.get((left, s)) is not None and values.get((right, s)) is not None]
                    if differences:
                        comparisons.append(dict(condition=condition["name"], comparison=f"{left} minus {right}", metric=metric,
                                                **paired_bootstrap(differences, c["bootstrap_samples"])))
        limitations = ["Synthetic data only; not evidence of real LLM task gains.",
                       "Fixed concentration; grouped generator matches estimator family.",
                       "Online world uses one selected memory, memory-specific success probability, and no task difficulty."]
        if c.get("include_noise_aware", False):
            limitations.append("Noise-aware estimator uses known rates and online fractional latent counts (an explicit approximation, not an exact noisy Beta-binomial posterior).")
        else:
            limitations.append("Noise condition tests naive estimators only; noise correction is not included in this run.")
        if c.get("include_noise_estimated", False):
            limitations.append("Estimated-noise rates use informative Beta priors and online EM; binary feedback alone cannot identify noise without assumptions.")
        if len(c["seeds"]) < 20:
            limitations.append("Fewer than 20 seeds: bootstrap intervals are exploratory.")
        summary = {"mode": mode, "per_seed": aggregate, "paired_comparisons": comparisons,
                   "limitations": limitations}
        json_write(output/"summary.json", summary)
        json_write(output/"memory_estimates.json", per_memory)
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
