from __future__ import annotations

import functools
import threading
import time

from logger import get_logger

log = get_logger(__name__)


def timed(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            ms = (time.perf_counter() - start) * 1000
            log.info(f"{func.__name__} took {ms:.3f} ms")

    return wrapper


def retry(max_attempts=3, backoff=2.0, exceptions=(Exception,)):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions:
                    if attempt == max_attempts:
                        raise
                    time.sleep(backoff * 2 ** (attempt - 1))

        return wrapper

    return decorator


def cache_with_ttl(ttl_seconds=60, max_size=128):
    def decorator(func):
        cache = {}
        lock = threading.Lock()

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            key = (args, tuple(sorted(kwargs.items())))

            with lock:
                if key in cache:
                    value, expires = cache[key]
                    if expires > time.time():
                        del cache[key]
                        cache[key] = (value, expires)
                        return value
                    del cache[key]

            value = func(*args, **kwargs)

            with lock:
                now = time.time()
                for k in list(cache):
                    if cache[k][1] <= now:
                        del cache[k]
                    else:
                        break
                if len(cache) >= max_size:
                    del cache[next(iter(cache))]
                cache[key] = (value, now + ttl_seconds)

            return value

        return wrapper

    return decorator


# cache outermost so timing/retry only run on misses; timed innermost measures the real call.
@cache_with_ttl()
@retry()
@timed
def fetch_user(user_id: int) -> dict:
    return {"id": user_id, "name": f"user_{user_id}"}
