from __future__ import annotations

from pathlib import Path

import numpy as np

from logger import get_logger
from q3_vector_store.vector_store import VectorStore

log = get_logger(__name__)


def main() -> None:
    rng = np.random.default_rng(42)
    store = VectorStore(dim=8)
    for i in range(50):
        vec = rng.standard_normal(8).astype(np.float32)
        meta = {
            "category": "a" if rng.random() < 0.5 else "b",
            "year": int(rng.choice([2023, 2024])),
        }
        store.add(f"doc_{i}", vec, meta)
    log.info(f"inserted {len(store)} vectors")

    query = rng.standard_normal(8).astype(np.float32)

    unfiltered = store.search(query, k=5)
    log.info(f"top-5 unfiltered: {[(r.id, round(r.score, 3)) for r in unfiltered]}")

    filtered = store.search(query, k=5, filters={"category": "a"})
    log.info(f"top-5 category=a: {[(r.id, round(r.score, 3)) for r in filtered]}")
    assert all(r.metadata["category"] == "a" for r in filtered)

    path = Path(__file__).parent / ".demo_index.pkl"
    store.save(path)
    log.info(f"saved to {path}")

    reloaded = VectorStore.load(path)
    reloaded_top = reloaded.search(query, k=5)
    assert [r.id for r in reloaded_top] == [r.id for r in unfiltered]
    assert [round(r.score, 6) for r in reloaded_top] == [round(r.score, 6) for r in unfiltered]
    log.info("round-trip OK")


if __name__ == "__main__":
    main()
