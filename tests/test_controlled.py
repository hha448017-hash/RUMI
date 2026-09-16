import csv
import json

from rumi.config import load_config
from rumi.controlled import run


def test_controlled_multi_memory_artifacts(tmp_path):
    c = load_config("configs/controlled-phase2.yaml")
    c.update(seeds=[1, 2], n_memories=20, n_groups=4, timesteps=10,
             candidate_count=5, top_k=3, bootstrap_samples=20)
    c["conditions"] = c["conditions"][:1]
    out = tmp_path / "controlled"
    summary = run(c, out)
    rows = list(csv.DictReader((out / "records.csv").open()))
    assert len(rows) == 2 * 5 * 10
    assert {r["method"] for r in rows} == {
        "similarity", "independent", "hierarchical",
        "noise_aware_hierarchical", "estimated_noise_hierarchical",
    }
    assert json.loads((out / "progress.json").read_text())["status"] == "completed"
    assert all(r["expected_regret"] >= -1e-12 for r in summary["per_seed"])
