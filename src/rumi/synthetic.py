"""Generator owns truth; estimators receive only assigned group IDs and feedback."""
from dataclasses import dataclass
import numpy as np


@dataclass
class World:
    groups: np.ndarray
    truth: np.ndarray
    embeddings: np.ndarray
    reuse: np.ndarray


def generate(c, condition, seed):
    rng = np.random.default_rng(seed)
    n, g = c["n_memories"], c["n_groups"]
    groups = np.arange(n) % g
    rng.shuffle(groups)
    means = rng.uniform(.1, .9, g)
    k = c["group_concentration"]
    truth = rng.beta(k*means[groups], k*(1-means[groups]))
    if condition["structure"] == "none":
        truth = rng.beta(.7, .7, n)
    elif condition["structure"] == "shuffled":
        rng.shuffle(groups)
    # Embedding similarity is separate from true utility; groups are oracle labels
    # in the grouped setting. Learned semantic grouping is not claimed here.
    embeddings = rng.normal(size=(n, c["embedding_dim"]))
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    ranks = rng.permutation(np.arange(1, n+1))
    reuse = ranks.astype(float)**(-c["reuse_exponent"])
    return World(groups, truth, embeddings, reuse/reuse.sum())


def feedback(truth, success_uniform, noise_uniform, condition):
    latent = int(success_uniform < truth)
    rate = condition["false_negative"] if latent else condition["false_positive"]
    return latent, (1-latent if noise_uniform < rate else latent)
