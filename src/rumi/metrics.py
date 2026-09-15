import numpy as np


def ranks(x):
    x = np.asarray(x)
    order = np.argsort(x, kind="stable")
    out = np.empty(len(x), dtype=float)
    i = 0
    while i < len(x):
        j = i+1
        while j < len(x) and x[order[j]] == x[order[i]]:
            j += 1
        out[order[i:j]] = (i+j-1)/2
        i = j
    return out


def recovery(truth, predicted, counts, sparse_threshold):
    truth, predicted, counts = map(np.asarray, (truth, predicted, counts))
    err = predicted-truth
    r1, r2 = ranks(truth), ranks(predicted)
    corr = float(np.corrcoef(r1, r2)[0, 1]) if np.std(r1) and np.std(r2) else None
    sparse = counts <= sparse_threshold
    k = max(1, len(truth)//10)
    # Fractional recall at tied prediction boundaries prevents arbitrary ID gains.
    def recall(bottom=False):
        target = np.argsort(truth if bottom else -truth)[:k]
        value = predicted if bottom else -predicted
        cutoff = np.sort(value)[k-1]
        strict, tied = value < cutoff, value == cutoff
        prob = (k-int(strict.sum())) / int(tied.sum())
        return float(np.mean(strict[target] + prob*tied[target]))
    return {"mae": float(np.abs(err).mean()), "rmse": float(np.sqrt(np.mean(err**2))),
            "spearman": corr, "sparse_mae": float(np.abs(err[sparse]).mean()) if sparse.any() else None,
            "sparse_n": int(sparse.sum()), "unseen_n": int((counts == 0).sum()),
            "top_recall": recall(), "bottom_recall": recall(True)}


def paired_bootstrap(differences, samples=2000, seed=0):
    values = np.asarray(differences, dtype=float)
    rng = np.random.default_rng(seed)
    if not len(values):
        raise ValueError("No pairs")
    means = rng.choice(values, size=(samples, len(values)), replace=True).mean(axis=1)
    return {"mean_difference": float(values.mean()), "ci95": np.quantile(means, [.025, .975]).tolist(),
            "n_seeds": len(values), "resampling_unit": "independent seed (not adaptive task)"}
