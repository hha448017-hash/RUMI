from pathlib import Path
import yaml


def load_config(path):
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Configuration must be a mapping")
    return data


def validate_experiment(c, online=False):
    for name in ("n_memories", "n_groups", "timesteps", "embedding_dim", "grid_size", "bootstrap_samples"):
        if not isinstance(c[name], int) or c[name] < 1:
            raise ValueError(f"Invalid {name}")
    if c["n_groups"] > c["n_memories"] or c["grid_size"] < 11:
        raise ValueError("Invalid groups or grid size")
    if not c["seeds"] or len(set(c["seeds"])) != len(c["seeds"]):
        raise ValueError("Seeds must be nonempty and unique")
    if not 0 <= c["feedback_probability"] <= 1 or c["group_concentration"] <= 0 or c["reuse_exponent"] < 0:
        raise ValueError("Invalid generative parameters")
    names = [x["name"] for x in c["conditions"]]
    if not names or len(set(names)) != len(names):
        raise ValueError("Condition names must be nonempty and unique")
    for cond in c["conditions"]:
        if cond["structure"] not in ("grouped", "none", "shuffled"):
            raise ValueError("Unknown structure")
        if not all(0 <= cond[k] <= 1 for k in ("false_positive", "false_negative")):
            raise ValueError("Noise rates must lie in [0,1]")
    if online and (c["top_k"] != 1 or not 1 <= c["candidate_count"] <= c["n_memories"]):
        raise ValueError("Phase-one online environment requires top_k=1 for identifiable credit")
