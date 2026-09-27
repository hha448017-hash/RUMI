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
                               cold_start_bonus=0., rank_fusion=False,
                               rank_fusion_margin=0.,
                               preserve_selected_order=False):
        if (not 1 <= top_k <= len(candidates) or not np.isfinite(weight)
                or weight < 0 or not np.isfinite(cold_start_bonus)
                or cold_start_bonus < 0 or not np.isfinite(rank_fusion_margin)
                or rank_fusion_margin < 0):
            raise ValueError("Invalid top_k, utility weight, or cold-start bonus")
        ranked = self.rank_from_candidates(candidates, utility, weight,
                                           cold_start_bonus, rank_fusion,
                                           rank_fusion_margin)
        selected = ranked[:top_k]
        if preserve_selected_order:
            selected_set = set(selected)
            selected = [key for key, _ in candidates if key in selected_set]
        for key in selected:
            self.memories[key].retrieval_count += 1
        return selected

    def rank_from_candidates(self, candidates, utility=None, weight=0.,
                             cold_start_bonus=0., rank_fusion=False,
                             rank_fusion_margin=0.):
        """Return the full deterministic utility-adjusted candidate ranking."""
        if (not candidates or not np.isfinite(weight) or weight < 0
                or not np.isfinite(cold_start_bonus) or cold_start_bonus < 0
                or not np.isfinite(rank_fusion_margin)
                or rank_fusion_margin < 0):
            raise ValueError("Invalid candidates, utility weight, or cold-start bonus")
        candidate_keys = [key for key, _ in candidates]
        if len(set(candidate_keys)) != len(candidate_keys):
            raise ValueError("Candidate memory IDs must be unique")
        scored = []
        candidate_count = len(candidates)
        for position, (key, sim) in enumerate(candidates):
            if not np.isfinite(float(sim)):
                raise ValueError("Candidate scores must be finite")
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
                # Use deterministic within-pool rank as the lexical prior.
                lexical_term = 1. - position / max(1, candidate_count - 1)
                score = lexical_term + utility_term + cold_term
            else:
                score = float(sim) + utility_term + cold_term
            scored.append((key, float(score), position))
        if rank_fusion:
            # A raw score sort lets tiny, uncertain utility differences swap
            # adjacent BM25 items. With a positive margin, a swap is allowed
            # only when the right item beats the current left item by more than
            # the margin. Insertion order preserves lexical order on ties.
            order_ids = [key for key, _, _ in sorted(
                scored, key=lambda x: (x[2], x[0]))]
            score_by_id = {key: score for key, score, _ in scored}
            for index in range(1, len(order_ids)):
                cursor = index
                while cursor > 0:
                    right = order_ids[cursor]
                    left = order_ids[cursor - 1]
                    if score_by_id[right] > score_by_id[left] + rank_fusion_margin:
                        order_ids[cursor - 1], order_ids[cursor] = right, left
                        cursor -= 1
                    else:
                        break
            return order_ids
        order = sorted(scored, key=lambda x: (-x[1], x[0]))
        return [key for key, _, _ in order]

    def retrieve(self, query_embedding, candidate_count, top_k, utility=None,
                 weight=0., cold_start_bonus=0., rank_fusion=False,
                 rank_fusion_margin=0., preserve_selected_order=False):
        if (not 1 <= top_k <= candidate_count or not np.isfinite(weight)
                or weight < 0 or not np.isfinite(cold_start_bonus)
                or cold_start_bonus < 0 or not np.isfinite(rank_fusion_margin)
                or rank_fusion_margin < 0):
            raise ValueError("Require 1 <= top_k <= candidate_count and nonnegative weight")
        candidates = self.candidates(query_embedding, candidate_count)
        return self.select_from_candidates(candidates, top_k, utility, weight,
                                           cold_start_bonus, rank_fusion,
                                           rank_fusion_margin,
                                           preserve_selected_order)

    def save(self, path):
        Path(path).write_text(json.dumps([asdict(m) for m in self.memories.values()], ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        bank = cls()
        for record in json.loads(Path(path).read_text(encoding="utf-8")):
            bank.add(Memory(**record))
        return bank
