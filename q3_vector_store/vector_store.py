from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class SearchResult:
    id: str
    score: float
    metadata: dict


class VectorStore:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.vectors = {}
        self.meta = {}

    def __len__(self) -> int:
        return len(self.vectors)

    def validate(self, vector) -> np.ndarray:
        v = np.asarray(vector, dtype=np.float32)
        if v.shape != (self.dim,):
            raise ValueError(f"dim mismatch: got {v.shape}, expected ({self.dim},)")
        return v

    def add(self, id: str, vector, metadata: dict | None = None) -> None:
        self.vectors[id] = self.validate(vector)
        self.meta[id] = metadata or {}

    def add_batch(self, items) -> None:
        for id_, vec, meta in items:
            self.add(id_, vec, meta)

    def delete(self, id: str) -> bool:
        existed = id in self.vectors
        self.vectors.pop(id, None)
        self.meta.pop(id, None)
        return existed

    def search(self, query, k: int = 5, filters: dict | None = None) -> list[SearchResult]:
        if not self.vectors:
            return []
        q = self.validate(query)
        ids = list(self.vectors)
        m = np.stack([self.vectors[i] for i in ids])
        qn = float(np.linalg.norm(q))
        mn = np.linalg.norm(m, axis=1)
        scores = np.zeros(len(ids), dtype=np.float32)
        mask = (mn > 0) & (qn > 0)
        if mask.any():
            scores[mask] = (m[mask] @ q) / (mn[mask] * qn)

        candidates = []
        for i, id_ in enumerate(ids):
            if filters is not None and not all(
                self.meta[id_].get(k_) == v_ for k_, v_ in filters.items()
            ):
                continue
            candidates.append((float(scores[i]), id_))

        candidates.sort(key=lambda t: (-t[0], t[1]))
        return [SearchResult(id_, s, self.meta[id_]) for s, id_ in candidates[:k]]

    def save(self, path: str) -> None:
        Path(path).write_bytes(
            pickle.dumps({"dim": self.dim, "vectors": self.vectors, "metadata": self.meta})
        )

    @classmethod
    def load(cls, path: str) -> VectorStore:
        data = pickle.loads(Path(path).read_bytes())
        store = cls(dim=data["dim"])
        store.vectors = data["vectors"]
        store.meta = data["metadata"]
        return store
