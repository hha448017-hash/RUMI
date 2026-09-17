from dataclasses import dataclass, field, asdict
import json
from pathlib import Path
import numpy as np


@dataclass
class Memory:
    memory_id: str
    content: str
    embedding: list[float]
    group_id: str
    creation_time: int = 0
    retrieval_count: int = 0
    metadata: dict = field(default_factory=dict)


class MemoryBank:
    def __init__(self):
        self.memories = {}
        self.dimension = None
        self._ids = []
        self._matrix = None
        self._norms = None

    def add(self, memory):
        v = np.asarray(memory.embedding, dtype=float)
        if memory.memory_id in self.memories:
            raise ValueError("Duplicate memory ID")
        if v.ndim != 1 or not len(v) or not np.all(np.isfinite(v)) or np.linalg.norm(v) == 0:
            raise ValueError("Embedding must be a finite, nonzero vector")
        if self.dimension is not None and self.dimension != len(v):
            raise ValueError("Inconsistent embedding dimensions")
        self.dimension = len(v)
        self.memories[memory.memory_id] = memory
        self._ids.append(memory.memory_id)
        self._matrix = v[None, :] if self._matrix is None else np.vstack((self._matrix, v))
        self._norms = np.linalg.norm(self._matrix, axis=1)

    def candidates(self, query_embedding, count):
        q = np.asarray(query_embedding, dtype=float)
        if count < 1 or q.shape != (self.dimension,) or not np.all(np.isfinite(q)) or np.linalg.norm(q) == 0:
            raise ValueError("Invalid query or candidate count")
        q_norm = np.linalg.norm(q)
        scores = (self._matrix @ q) / np.maximum(self._norms * q_norm, 1e-12)
        ids = np.asarray(self._ids, dtype=str)
        order = np.lexsort((ids, -scores))[:count]
        return [(self._ids[int(i)], float(scores[int(i)])) for i in order]

    def select_from_candidates(self, candidates, top_k, utility=None, weight=0.,
                               cold_start_bonus=0., rank_fusion=False):
        if (not 1 <= top_k <= len(candidates) or not np.isfinite(weight)
                or weight < 0 or not np.isfinite(cold_start_bonus)
                or cold_start_bonus < 0):
            raise ValueError("Invalid top_k, utility weight, or cold-start bonus")
        ranked = self.rank_from_candidates(candidates, utility, weight,
                                           cold_start_bonus, rank_fusion)
        for key in ranked[:top_k]:
            self.memories[key].retrieval_count += 1
        return ranked[:top_k]

    def rank_from_candidates(self, candidates, utility=None, weight=0.,
                             cold_start_bonus=0., rank_fusion=False):
        """Return the full deterministic utility-adjusted candidate ranking."""
        if (not candidates or not np.isfinite(weight) or weight < 0
                or not np.isfinite(cold_start_bonus) or cold_start_bonus < 0):
            raise ValueError("Invalid candidates, utility weight, or cold-start bonus")
        scored = []
        candidate_count = len(candidates)
        for position, (key, sim) in enumerate(candidates):
            utility_term = 0.
            exposure = 0.
            confidence = 0.
            if utility:
                estimate = utility.estimate(key)
                exposure = max(0., float(estimate.feedback_count))
                confidence = (utility.confidence(key)
                              if hasattr(utility, "confidence")
                              else exposure / (exposure + 2.))
                utility_term = weight * (2 * estimate.mean - 1) * confidence
            # UCB-like cold-start bonus: an unseen memory receives the largest
            # bonus, which decays smoothly as evidence accumulates.
            cold_term = 0.
            if utility and cold_start_bonus:
                cold_term = (cold_start_bonus * (1. - confidence)
                             / np.sqrt(1. + exposure))
            if rank_fusion:
                # BM25 scores are query- and corpus-dependent.  Use only the
                # deterministic within-pool rank as the retrieval prior, so
                # the utility term has a comparable scale across questions.
                lexical_term = 1. - position / max(1, candidate_count - 1)
                score = lexical_term + utility_term + cold_term
            else:
                score = float(sim) + utility_term + cold_term
            scored.append((key, float(score), position))
        if rank_fusion:
            order = sorted(scored, key=lambda x: (-x[1], x[2], x[0]))
        else:
            order = sorted(scored, key=lambda x: (-x[1], x[0]))
        return [key for key, _, _ in order]

    def retrieve(self, query_embedding, candidate_count, top_k, utility=None,
                 weight=0., cold_start_bonus=0., rank_fusion=False):
        if (not 1 <= top_k <= candidate_count or not np.isfinite(weight)
                or weight < 0 or not np.isfinite(cold_start_bonus)
                or cold_start_bonus < 0):
            raise ValueError("Require 1 <= top_k <= candidate_count and nonnegative weight")
        candidates = self.candidates(query_embedding, candidate_count)
        return self.select_from_candidates(candidates, top_k, utility, weight,
                                           cold_start_bonus, rank_fusion)

    def save(self, path):
        Path(path).write_text(json.dumps([asdict(m) for m in self.memories.values()], ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        bank = cls()
        for record in json.loads(Path(path).read_text(encoding="utf-8")):
            bank.add(Memory(**record))
        return bank
