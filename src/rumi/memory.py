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

    def candidates(self, query_embedding, count):
        q = np.asarray(query_embedding, dtype=float)
        if count < 1 or q.shape != (self.dimension,) or not np.all(np.isfinite(q)) or np.linalg.norm(q) == 0:
            raise ValueError("Invalid query or candidate count")
        scores = []
        for key, memory in self.memories.items():
            v = np.asarray(memory.embedding)
            score = float(v @ q / (np.linalg.norm(v)*np.linalg.norm(q)))
            scores.append((key, score))
        return sorted(scores, key=lambda x: (-x[1], x[0]))[:count]

    def retrieve(self, query_embedding, candidate_count, top_k, utility=None, weight=0.):
        if not 1 <= top_k <= candidate_count or not np.isfinite(weight) or weight < 0:
            raise ValueError("Require 1 <= top_k <= candidate_count and nonnegative weight")
        candidates = self.candidates(query_embedding, candidate_count)
        # Utility normalization: p in [0,1] -> 2p-1 in [-1,1], same as cosine.
        scored = [(key, sim + (weight*(2*utility.score(key)-1) if utility else 0.))
                  for key, sim in candidates]
        selected = sorted(scored, key=lambda x: (-x[1], x[0]))[:top_k]
        for key, _ in selected:
            self.memories[key].retrieval_count += 1
        return [key for key, _ in selected]

    def save(self, path):
        Path(path).write_text(json.dumps([asdict(m) for m in self.memories.values()], ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        bank = cls()
        for record in json.loads(Path(path).read_text(encoding="utf-8")):
            bank.add(Memory(**record))
        return bank
