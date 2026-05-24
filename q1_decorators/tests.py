from __future__ import annotations

import logging
import threading

import pytest

from q1_decorators import solution
from q1_decorators.solution import cache_with_ttl, retry, timed


def test_timed_logs_format(caplog: pytest.LogCaptureFixture) -> None:
    @timed
    def add(a: int, b: int) -> int:
        return a + b

    with caplog.at_level(logging.INFO, logger="q1_decorators.solution"):
        assert add(2, 3) == 5
    msgs = [r.getMessage() for r in caplog.records]
    assert any("add took" in m and "ms" in m for m in msgs)


def test_timed_preserves_metadata() -> None:
    @timed
    def greet(name: str) -> str:
        """Say hi"""
        return f"hi {name}"

    assert greet.__name__ == "greet"
    assert greet.__doc__ == "Say hi"


def test_retry_succeeds_after_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(solution.time, "sleep", lambda s: sleeps.append(s))
    calls = {"n": 0}

    @retry(max_attempts=3, backoff=2.0)
    def flaky() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("boom")
        return "ok"

    assert flaky() == "ok"
    assert calls["n"] == 3
    assert sleeps == [2.0, 4.0]


def test_retry_exhaustion_reraises(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(solution.time, "sleep", lambda s: sleeps.append(s))

    @retry(max_attempts=3, backoff=2.0)
    def always_fails() -> None:
        raise ValueError("nope")

    with pytest.raises(ValueError, match="nope"):
        always_fails()
    assert sleeps == [2.0, 4.0]


def test_retry_skips_non_listed_exceptions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(solution.time, "sleep", lambda s: None)

    @retry(max_attempts=3, exceptions=(ValueError,))
    def raises_key() -> None:
        raise KeyError("x")

    with pytest.raises(KeyError):
        raises_key()


def test_cache_hit_and_ttl_expiry(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [1000.0]
    monkeypatch.setattr(solution.time, "time", lambda: now[0])
    calls = {"n": 0}

    @cache_with_ttl(ttl_seconds=10)
    def compute(x: int) -> int:
        calls["n"] += 1
        return x * 2

    assert compute(3) == 6
    assert compute(3) == 6
    assert calls["n"] == 1
    now[0] += 11
    assert compute(3) == 6
    assert calls["n"] == 2


def test_cache_thread_safety() -> None:
    calls = {"n": 0}
    call_lock = threading.Lock()

    @cache_with_ttl(ttl_seconds=60, max_size=128)
    def work(x: int) -> int:
        with call_lock:
            calls["n"] += 1
        return x

    def hammer() -> None:
        for _ in range(100):
            work(7)

    threads = [threading.Thread(target=hammer) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    # Cache should collapse most calls; a handful of misses during warmup is fine.
    assert calls["n"] <= 16


def test_unhashable_arg_raises_typeerror() -> None:
    @cache_with_ttl()
    def echo(x: object) -> object:
        return x

    with pytest.raises(TypeError):
        echo([1, 2, 3])


def test_fetch_user_returns_dict() -> None:
    out = solution.fetch_user(42)
    assert out == {"id": 42, "name": "user_42"}
    # Second call should hit the cache (we can't directly assert without a counter,
    # but at least the result must be identical).
    assert solution.fetch_user(42) == out
