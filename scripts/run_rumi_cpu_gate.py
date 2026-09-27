"""Cheap synthetic gate for the upgraded RUMI feedback mechanism.

This is intentionally not a LongMemEval result. It is a paired, CPU-only
mechanism test: every method receives the same pre-generated candidate pool,
the same noisy/delayed feedback channel, and the same random seeds.
The explicit gpu_weighted protocol matches the GPU runner's fractional
feedback updates; legacy_broadcast retains the historical mechanism baseline.
This simulation does not model LLM sensitivity to context order.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import yaml

from rumi.feedback import attribution_weights, corrupt_feedback, weighted_update
from rumi.memory import Memory, MemoryBank
from rumi.metrics import paired_bootstrap
from rumi.utility import (IndependentUtility, HierarchicalUtility, RumiUtility)
from rumi.set_utility import SetFeedbackUtility


def _write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                     allow_nan=False), encoding="utf-8")


def _apply_due(queue, model, step, weighted):
    pending = []
    applied = 0
    for event in queue:
        if event["due"] <= step:
            if isinstance(model, SetFeedbackUtility):
                model.update_set(event["selected"], event["relevance"], event["observed"])
            elif weighted:
                weighted_update(model, event["selected"], event["weights"],
                                event["observed"],
                                event.get("effective_mass", 1.))
            else:
                for key in event["selected"]:
                    model.update(key, event["observed"])
            applied += 1
        else:
            pending.append(event)
    return pending, applied


def _run_condition(config, condition, seed):
    protocol = config.get("feedback_protocol", "legacy_broadcast")
    if protocol not in ("legacy_broadcast", "gpu_weighted"):
        raise ValueError("Unknown feedback_protocol")
    gpu_weighted = protocol == "gpu_weighted"
    rank_fusion_margin = float(config.get("rank_fusion_margin", 0.))
    if not np.isfinite(rank_fusion_margin) or rank_fusion_margin < 0:
        raise ValueError("rank_fusion_margin must be finite and nonnegative")
    preserve_selected_order = bool(
        config.get("m3_preserve_selected_order",
                   config.get("rank_fusion_preserve_selected_order", False)))
    rng = np.random.default_rng(seed)
    n = int(condition.get("n_memories", config["n_memories"]))
    steps = int(config["timesteps"])
    candidate_count = int(config["candidate_count"])
    top_k = int(config["top_k"])
    groups = {str(i): str(i % int(config["n_groups"])) for i in range(n)}
    group_means = rng.uniform(config.get("group_mean_low", .08),
                              config.get("group_mean_high", .60),
                              int(config["n_groups"]))
    raw_individual = rng.uniform(config.get("truth_low", .03),
                                 config.get("truth_high", .70), n)
    group_signal = float(condition.get("group_signal", config.get("group_signal", 0.)))
    truth = np.clip((1. - group_signal) * raw_individual
                    + group_signal * group_means[np.arange(n) % int(config["n_groups"])],
                    .05, .95)
    # The candidate pool is generated once and replayed by all four methods.
    pools = []
    draws = rng.random((steps, 4))
    for _ in range(steps):
        ids = rng.choice(n, candidate_count, replace=False)
        scores = rng.uniform(.10, .90, candidate_count)
        scores = np.clip(.80 * scores + .20 * truth[ids], 0., 1.)
        pairs = sorted([(str(i), float(s)) for i, s in zip(ids, scores)],
                       key=lambda item: (-item[1], item[0]))
        pools.append(pairs)
    oracle = []
    for pairs in pools:
        oracle.append(sorted(pairs, key=lambda x: (-truth[int(x[0])] * x[1], x[0]))[:top_k])

    methods = {
        "M0": None,
        "M1": IndependentUtility(groups),
        "M2": HierarchicalUtility(groups, config["group_concentration"],
                                   config["grid_size"]),
        "M3": (
            RumiUtility(groups, config["group_concentration"],
                        config["grid_size"], condition.get("assumed_false_positive", condition["false_positive"]),
                        condition.get("assumed_false_negative", condition["false_negative"]))
            if config.get("m3_noise_aware", True)
            else HierarchicalUtility(groups, config["group_concentration"],
                                     config["grid_size"])
        ),
    }
    if config.get("m3_feedback_model", "legacy") == "set_likelihood":
        methods["M3"] = SetFeedbackUtility(
            groups, config["grid_size"],
            condition.get("assumed_false_positive", condition["false_positive"]),
            condition.get("assumed_false_negative", condition["false_negative"]))
    if config.get("only_m3", False):
        methods = {"M3": methods["M3"]}
    banks = {}
    for name in methods:
        bank = MemoryBank()
        for i in range(n):
            embedding = np.zeros(2, dtype=float)
            embedding[i % 2] = 1.
            bank.add(Memory(str(i), f"synthetic memory {i}", embedding.tolist(),
                            groups[str(i)]))
        banks[name] = bank
    queues = {name: [] for name in methods}
    expected = {name: [] for name in methods}
    realized = {name: [] for name in methods}
    regrets = {name: [] for name in methods}
    exposures = {name: 0 for name in methods}
    for step, candidates in enumerate(pools):
        for name, model in methods.items():
            if model is not None and config["forgetting_rate"]:
                model.decay(1. - config["forgetting_rate"])
            queues[name], _ = _apply_due(queues[name], model, step,
                                         gpu_weighted or name == "M3") if model else (queues[name], 0)
            if model is None:
                ranked = [key for key, _ in candidates]
            else:
                utility_weight = (config.get("m3_utility_weight",
                                              config["utility_weight"])
                                   if name == "M3"
                                   else config["utility_weight"])
                if (name == "M3"
                        and config.get("m3_reliability_weighting", False)):
                    fp = float(getattr(model, "false_positive", 0.))
                    fn = float(getattr(model, "false_negative", 0.))
                    utility_weight *= max(0., 1. - fp - fn)
                cold_start_bonus = (config.get("m3_cold_start_bonus",
                                                config["cold_start_bonus"])
                                    if name == "M3" else
                                    (config["cold_start_bonus"] if gpu_weighted else 0.))
                ranked = banks[name].rank_from_candidates(
                    candidates, model, utility_weight, cold_start_bonus,
                    bool(config.get("rank_fusion", False)),
                    rank_fusion_margin)
            selected = ranked[:top_k]
            if name == "M3" and config.get("m3_selector") == "posterior_predictive":
                if not isinstance(model, SetFeedbackUtility):
                    raise ValueError("posterior_predictive requires the set-likelihood model")
                relevance = (dict(candidates) if condition.get("relevance_mode", "score") == "score"
                             else {key: .95 - .9 * pos / max(1, len(candidates) - 1)
                                   for pos, (key, _) in enumerate(candidates)})
                # Under the stated independent-support model, maximizing the
                # probability of any support selects the k largest r_i E[p_i].
                # An unseen uniform prior preserves retriever ordering exactly.
                ranked = model.rank_expected_support(candidates, relevance)
                selected = ranked[:top_k]
            if preserve_selected_order and name == "M3":
                selected_set = set(selected)
                selected = [key for key, _ in candidates
                            if key in selected_set]
            for key in selected:
                banks[name].memories[key].retrieval_count += 1
            support = [min(.95, truth[int(key)] * dict(candidates)[key])
                       for key in selected]
            success_probability = (float(np.prod(support))
                                   if condition.get("task_rule") == "all" else
                                   1. - float(np.prod(1. - np.asarray(support))))
            latent = int(draws[step, 0] < success_probability)
            observed = corrupt_feedback(
                latent, np.random.default_rng(int(seed * 100000 + step)),
                false_positive=condition["false_positive"],
                false_negative=condition["false_negative"])
            available = bool(draws[step, 1] < config["feedback_probability"])
            if model is not None and available:
                weights = (attribution_weights(
                    selected, candidates, model, config["credit_temperature"],
                    config.get("m3_cold_start_bonus", config["cold_start_bonus"]), config.get("credit_utility_mix", .35),
                    observed_feedback=observed,
                    uniform_mix=config.get("credit_uniform_mix", 0.))
                    if gpu_weighted or name == "M3" else
                           {key: 1. / len(selected) for key in selected})
                queues[name].append({
                    "due": step + condition["feedback_delay_steps"],
                    "selected": selected, "weights": weights,
                    "relevance": (dict(candidates) if condition.get("relevance_mode", "score") == "score"
                                  else {key: .95 - .9 * pos / max(1, len(candidates) - 1)
                                        for pos, (key, _) in enumerate(candidates)}),
                    "observed": observed,
                    "effective_mass": (
                        config.get("negative_credit_mass", 1.)
                        if observed == 0
                        else config.get("positive_credit_mass", 1.)),
                })
                # Match the GPU runner: zero-delay feedback is applied after
                # this answer, before the next step's forgetting operation.
                if gpu_weighted and condition["feedback_delay_steps"] == 0:
                    queues[name], _ = _apply_due(queues[name], model, step, True)
            expected[name].append(success_probability)
            realized[name].append(latent)
            oracle_support = np.asarray([min(.95, truth[int(key)] * score)
                                         for key, score in oracle[step]])
            oracle_probability = (float(np.prod(oracle_support))
                                  if condition.get("task_rule") == "all" else
                                  1. - float(np.prod(1. - oracle_support)))
            regrets[name].append(oracle_probability - success_probability)
            exposures[name] += len(selected)
    # Delayed observations after the last timestep still contribute to the
    # final estimator, but cannot alter the already-recorded online outcomes.
    for name, model in methods.items():
        if model is not None:
            for event in queues[name]:
                if isinstance(model, SetFeedbackUtility):
                    model.update_set(event["selected"], event["relevance"], event["observed"])
                elif gpu_weighted or name == "M3":
                    weighted_update(model, event["selected"], event["weights"],
                                    event["observed"],
                                event.get("effective_mass", 1.))
                else:
                    for key in event["selected"]:
                        model.update(key, event["observed"])
    result = {}
    for name, model in methods.items():
        if model is None:
            estimate_mae = None
        else:
            estimate_mae = float(np.mean([
                abs(model.score(str(i)) - truth[i]) for i in range(n)]))
        result[name] = {
            "condition": condition["name"], "seed": seed, "method": name,
            "task_success": float(np.mean(realized[name])),
            "expected_success": float(np.mean(expected[name])),
            "expected_regret": float(np.mean(regrets[name])),
            "estimate_mae": estimate_mae,
            "feedback_delay_steps": condition["feedback_delay_steps"],
            "feedback_probability": config["feedback_probability"],
            "exposures": exposures[name],
        }
    return result


def run(config, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    _write(output / "config.json", config)
    conditions = config["conditions"]
    seeds = config["seeds"]
    total = len(conditions) * len(seeds) * 4
    progress = output / "progress.json"
    started = time.time()
    _write(progress, {"status": "initializing", "completed_units": 0,
                      "total_units": total})
    print(f"PROGRESS_FILE: {progress.resolve()}", flush=True)
    print(f"MONITOR_COMMAND: watch -n 10 'cat {progress.resolve()}'", flush=True)
    results = []
    completed = 0
    for condition in conditions:
        for seed in seeds:
            per_seed = _run_condition(config, condition, int(seed))
            results.extend(per_seed.values())
            completed += 4
            _write(progress, {"status": "running", "completed_units": completed,
                              "total_units": total,
                              "current_condition": condition["name"],
                              "current_seed": seed,
                              "elapsed_seconds": round(time.time() - started, 3)})
            print(f"PROGRESS units={completed}/{total} condition={condition['name']} seed={seed}",
                  flush=True)
    comparisons = []
    for condition in conditions:
        for candidate, baseline_for_task in (("M1", "M0"), ("M2", "M0"),
                                              ("M3", "M0"), ("M3", "M2")):
            for metric in ("expected_success", "expected_regret", "estimate_mae"):
                baseline = (baseline_for_task if metric != "estimate_mae"
                            else ("M1" if baseline_for_task == "M0" else "M2"))
                if candidate == baseline:
                    continue
                values = {(row["method"], row["seed"]): row[metric]
                          for row in results
                          if row["condition"] == condition["name"]}
                if any(values.get((candidate, seed)) is None
                       or values.get((baseline, seed)) is None for seed in seeds):
                    continue
                diffs = [values[candidate, seed] - values[baseline, seed]
                         for seed in seeds]
                comparisons.append({"condition": condition["name"],
                                    "comparison": f"{candidate} minus {baseline}",
                                    "metric": metric,
                                    **paired_bootstrap(diffs, config["bootstrap_samples"])})
    summary = {
        "mode": "cpu_mechanism_gate", "per_seed": results,
        "feedback_protocol": config.get("feedback_protocol", "legacy_broadcast"),
        "rank_fusion_margin": float(config.get("rank_fusion_margin", 0.)),
        "rank_fusion_preserve_selected_order": bool(
            config.get("rank_fusion_preserve_selected_order", False)),
        "m3_preserve_selected_order": bool(
            config.get("m3_preserve_selected_order",
                       config.get("rank_fusion_preserve_selected_order", False))),
        "paired_comparisons": comparisons,
        "limitations": [
            "Synthetic candidate pools are a mechanism gate, not LongMemEval or LLM evidence.",
            "Feedback protocol is explicit: legacy_broadcast or gpu_weighted; compare only matched protocols.",
            "M3 uses retrieval-time responsibilities, known channel rates, delayed feedback, forgetting, and cold-start exploration.",
        ],
    }
    _write(output / "summary.json", summary)
    with (output / "records.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = sorted(results[0])
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    _write(progress, {"status": "completed", "completed_units": completed,
                      "total_units": total,
                      "elapsed_seconds": round(time.time() - started, 3)})
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/rumi-cpu-gate.yaml")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    run(config, args.output)


if __name__ == "__main__":
    main()
