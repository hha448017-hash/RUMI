"""Frozen paired evaluation; independent seeds, multiplicity-corrected CIs."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import signal
import numpy as np
from scripts.run_rumi_cpu_gate import _run_condition


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def run(config_path, output):
    config_path, output = Path(config_path), Path(output)
    cfg = json.loads(config_path.read_text())
    if len(cfg["seeds"]) != len(set(cfg["seeds"])) or len(cfg["seeds"]) < 2:
        raise ValueError("Independent seed list must contain at least two unique values")
    names = [condition["name"] for condition in cfg["conditions"]]
    if not names or len(names) != len(set(names)):
        raise ValueError("Conditions must have unique names")
    output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    fingerprints = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for folder in ("src", "scripts", "tests")
                    for p in sorted((root / folder).rglob("*.py"))}
    write(output / "frozen_manifest.json", {"config": cfg,
          "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
          "sources": fingerprints})
    rows = []
    total = len(cfg["seeds"]) * len(cfg["conditions"])
    start = time.time()
    try:
        with (output / "records.jsonl").open("x") as handle:
            for cond in cfg["conditions"]:
                for seed in cfg["seeds"]:
                    original = _run_condition(cfg, cond, seed)
                    proposal = _run_condition(dict(cfg, m3_feedback_model="set_likelihood", only_m3=True,
                                                    m3_selector=cfg.get("proposal_selector", "legacy_rank_fusion")), cond, seed)
                    row = {"seed": seed, "condition": cond["name"],
                           "methods": {**original, "old_M3": original["M3"], "M3": proposal["M3"]}}
                    rows.append(row)
                    handle.write(json.dumps(row) + "\n")
                    handle.flush()
                    write(output / "progress.json", {"status": "running", "completed": len(rows),
                          "total": total, "elapsed_seconds": round(time.time()-start, 2)})
                    print(f"CPU_ACCEPTANCE {len(rows)}/{total} condition={cond['name']} seed={seed}", flush=True)
        comparisons = {}
        thresholds = cfg["acceptance"]
        rng = np.random.default_rng(99173)
        indices = rng.integers(len(cfg["seeds"]), size=(thresholds["bootstrap_samples"], len(cfg["seeds"])))
        alpha = thresholds["familywise_alpha"] / len(thresholds["comparisons"])
        for baseline in thresholds["comparisons"]:
            diffs = np.asarray([np.mean([r["methods"]["M3"]["expected_success"] -
                                        r["methods"][baseline]["expected_success"]
                                        for r in rows if r["seed"] == seed]) for seed in cfg["seeds"]])
            ci = np.quantile(diffs[indices].mean(axis=1), [alpha/2, 1-alpha/2])
            condition_deltas = {cond["name"]: float(np.mean([
                r["methods"]["M3"]["expected_success"] - r["methods"][baseline]["expected_success"]
                for r in rows if r["condition"] == cond["name"]])) for cond in cfg["conditions"]}
            comparisons[baseline] = {"mean_delta": float(diffs.mean()), "adjusted_ci": ci.tolist(),
                                     "per_condition_delta": condition_deltas,
                                     "pass": bool(diffs.mean() >= thresholds["minimum_gain"] and ci[0] > 0
                                                  and min(condition_deltas.values()) >= thresholds["worst_condition_tolerance"])}
        passed = all(value["pass"] for value in comparisons.values())
        write(output / "summary.json", {"synthetic_gate_passed": passed, "gpu_authorized": False,
              "comparisons": comparisons, "independent_seeds": len(cfg["seeds"]),
              "limitations": ["Noisy-OR simulation is not a reader or LongMemEval accuracy evaluation.",
                              "Set model assumes calibrated relevance; misspecification is stress-tested.",
                              "Standard LongMemEval protocol review remains required."]})
        write(output / "progress.json", {"status": "completed", "completed": total, "total": total,
              "elapsed_seconds": round(time.time()-start, 2), "synthetic_gate_passed": passed})
    except Exception as exc:
        write(output / "progress.json", {"status": "interrupted" if isinstance(exc, InterruptedError) else "failed", "completed": len(rows), "total": total,
              "error": f"{type(exc).__name__}: {exc}"})
        raise


if __name__ == "__main__":
    def interrupted(signum, frame):
        raise InterruptedError(f"Received signal {signum}; completed rows retained")
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    run(a.config, a.output)
