import csv
import json
import numpy as np
import pytest
from rumi.config import load_config
from rumi.experiment import run
from rumi.metrics import recovery, paired_bootstrap
from rumi.synthetic import generate, feedback


def small():
    c = load_config("configs/synthetic.yaml")
    c.update(seeds=[1, 2], n_memories=20, n_groups=4, timesteps=30, bootstrap_samples=50)
    c["conditions"] = c["conditions"][:1]
    return c


def test_reproducibility_and_artifacts(tmp_path):
    c = small()
    a = run(c, tmp_path/"a")
    b = run(c, tmp_path/"b")
    assert a == b
    assert (tmp_path/"a"/"records.csv").read_bytes() == (tmp_path/"b"/"records.csv").read_bytes()
    for name in ("config.yaml", "summary.json", "environment.json", "run.log", "memory_estimates.json"):
        assert (tmp_path/"a"/name).exists()
    with pytest.raises(FileExistsError):
        run(c, tmp_path/"a")


def test_missing_feedback_not_failure(tmp_path):
    c = small()
    c["feedback_probability"] = 0
    result = run(c, tmp_path/"zero")
    assert all(r["unseen_n"] == 20 for r in result["per_seed"])


def test_online_chronology(tmp_path):
    c = small()
    c.update(candidate_count=5, top_k=1, utility_weight=.3, feedback_probability=1.)
    run(c, tmp_path/"online", "online")
    with (tmp_path/"online"/"records.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2*3*30
    assert set(r["method"] for r in rows) == {"similarity", "independent", "hierarchical"}
    independent = [r for r in rows if r["method"] == "independent" and r["seed"] == "1"]
    counts = {}
    for row in independent:
        key = row["memory_id"]
        s, n = counts.get(key, (0, 0))
        assert float(row["estimate_before"]) == pytest.approx((1+s)/(2+n))
        counts[key] = (s+int(row["observed_feedback"]), n+1)


def test_generator_and_noise():
    c = small()
    w1 = generate(c, c["conditions"][0], 4)
    w2 = generate(c, c["conditions"][0], 4)
    assert np.array_equal(w1.truth, w2.truth)
    assert feedback(.8, .1, .5, {"false_negative": 1., "false_positive": 0.}) == (1, 0)


def test_metrics_ties_and_bootstrap():
    out = recovery([.1, .3, .7, .9], [.5]*4, [0]*4, 3)
    assert out["spearman"] is None
    assert out["top_recall"] == .25
    assert paired_bootstrap([0., 0.])["ci95"] == [0., 0.]
