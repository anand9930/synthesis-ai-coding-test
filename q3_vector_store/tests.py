from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from q3_vector_store.vector_store import SearchResult, VectorStore


def test_empty_search_returns_empty() -> None:
    store = VectorStore(dim=4)
    assert store.search(np.array([1.0, 0.0, 0.0, 0.0])) == []


def test_k_greater_than_size_returns_all() -> None:
    store = VectorStore(dim=3)
    store.add("a", [1.0, 0.0, 0.0])
    store.add("b", [0.0, 1.0, 0.0])
    results = store.search([1.0, 0.0, 0.0], k=10)
    assert len(results) == 2
    assert results[0].id == "a"
    assert results[0].score == pytest.approx(1.0)


def test_dim_mismatch_raises_on_add() -> None:
    store = VectorStore(dim=4)
    with pytest.raises(ValueError, match="dim mismatch"):
        store.add("x", [1.0, 2.0])


def test_dim_mismatch_raises_on_search() -> None:
    store = VectorStore(dim=4)
    store.add("x", [1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="dim mismatch"):
        store.search([1.0, 0.0])


def test_zero_query_scores_zero() -> None:
    store = VectorStore(dim=3)
    store.add("a", [1.0, 0.0, 0.0])
    store.add("b", [0.0, 1.0, 0.0])
    results = store.search([0.0, 0.0, 0.0], k=2)
    assert all(r.score == 0.0 for r in results)


def test_zero_stored_vector_scores_zero() -> None:
    store = VectorStore(dim=3)
    store.add("zero", [0.0, 0.0, 0.0])
    store.add("nonzero", [1.0, 0.0, 0.0])
    results = store.search([1.0, 0.0, 0.0], k=2)
    by_id = {r.id: r.score for r in results}
    assert by_id["zero"] == 0.0
    assert by_id["nonzero"] == pytest.approx(1.0)


def test_readd_updates_in_place() -> None:
    store = VectorStore(dim=3)
    store.add("x", [1.0, 0.0, 0.0], {"v": 1})
    store.add("x", [0.0, 1.0, 0.0], {"v": 2})
    results = store.search([0.0, 1.0, 0.0], k=1)
    assert results[0].id == "x"
    assert results[0].score == pytest.approx(1.0)
    assert results[0].metadata == {"v": 2}


def test_filter_and_match() -> None:
    store = VectorStore(dim=2)
    store.add("a", [1.0, 0.0], {"cat": "x", "year": 2023})
    store.add("b", [1.0, 0.0], {"cat": "y", "year": 2024})
    store.add("c", [1.0, 0.0], {"cat": "x", "year": 2024})
    results = store.search([1.0, 0.0], k=5, filters={"cat": "x", "year": 2024})
    assert [r.id for r in results] == ["c"]


def test_delete_returns_existed() -> None:
    store = VectorStore(dim=2)
    store.add("a", [1.0, 0.0])
    assert store.delete("a") is True
    assert store.delete("a") is False


def test_add_batch() -> None:
    store = VectorStore(dim=2)
    store.add_batch(
        [
            ("a", [1.0, 0.0], None),
            ("b", [0.0, 1.0], {"tag": "y"}),
        ]
    )
    assert len(store.search([1.0, 0.0], k=10)) == 2


def test_save_load_roundtrip(tmp_path: Path) -> None:
    store = VectorStore(dim=3)
    store.add("a", [1.0, 0.0, 0.0], {"cat": "x"})
    store.add("b", [0.0, 1.0, 0.0], {"cat": "y"})
    path = tmp_path / "idx.pkl"
    store.save(path)

    reloaded = VectorStore.load(path)
    assert reloaded.dim == 3
    r1 = store.search([1.0, 0.0, 0.0], k=2)
    r2 = reloaded.search([1.0, 0.0, 0.0], k=2)
    assert [(r.id, r.score, r.metadata) for r in r1] == [
        (r.id, r.score, r.metadata) for r in r2
    ]


def test_search_result_is_dataclass() -> None:
    r = SearchResult(id="x", score=0.5, metadata={"k": 1})
    assert r.id == "x"
    assert r.score == 0.5
    assert r.metadata == {"k": 1}


def test_add_batch_dim_mismatch_raises() -> None:
    store = VectorStore(dim=3)
    with pytest.raises(ValueError, match="dim mismatch"):
        store.add_batch([("a", [1.0, 2.0], None)])


def test_delete_then_search_misses_id() -> None:
    store = VectorStore(dim=2)
    store.add("a", [1.0, 0.0])
    store.add("b", [0.0, 1.0])
    assert store.delete("a") is True
    results = store.search([1.0, 0.0], k=5)
    assert [r.id for r in results] == ["b"]


def test_readd_with_none_metadata_wipes_prior() -> None:
    store = VectorStore(dim=2)
    store.add("x", [1.0, 0.0], {"v": 1})
    store.add("x", [1.0, 0.0])
    results = store.search([1.0, 0.0], k=1)
    assert results[0].metadata == {}


def test_empty_filters_match_all() -> None:
    store = VectorStore(dim=2)
    store.add("a", [1.0, 0.0], {"cat": "x"})
    store.add("b", [0.0, 1.0], {"cat": "y"})
    store.add("c", [1.0, 1.0], {"cat": "z"})
    results = store.search([1.0, 0.0], k=5, filters={})
    assert {r.id for r in results} == {"a", "b", "c"}


def test_filter_missing_key_excludes() -> None:
    store = VectorStore(dim=2)
    store.add("a", [1.0, 0.0], {"a": 1})
    results = store.search([1.0, 0.0], k=5, filters={"b": 2})
    assert results == []
