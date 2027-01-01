"""Tiny in-memory TTL cache (O6) for stable external data.

Weather, GK facts and identical web-search queries are re-requested often within
minutes; caching cuts external API calls (and the LLM re-triggering they cause).
"""

from __future__ import annotations

import copy
import os
import threading
import time
from typing import Any, Callable


class TTLCache:
    """Thread-safe TTL cache with a bounded number of entries."""

    def __init__(self, maxsize: int = 256, default_ttl_seconds: float = 300.0) -> None:
        self._lock = threading.Lock()
        self._store: dict[Any, tuple[float, Any]] = {}
        self._maxsize = maxsize
        self._default_ttl = default_ttl_seconds
        self.hits = 0
        self.misses = 0

    def get(self, key: Any) -> Any | None:
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self.misses += 1
                return None
            expires, value = entry
            if expires <= time.monotonic():
                self._store.pop(key, None)
                self.misses += 1
                return None
            self.hits += 1
            return copy.deepcopy(value)

    def set(self, key: Any, value: Any, *, ttl_seconds: float | None = None) -> None:
        ttl = self._default_ttl if ttl_seconds is None else max(0.0, ttl_seconds)
        with self._lock:
            if key not in self._store and len(self._store) >= self._maxsize:
                # Evict the soonest-expiring entry to keep the cache bounded.
                oldest = min(self._store, key=lambda k: self._store[k][0])
                self._store.pop(oldest, None)
            self._store[key] = (time.monotonic() + ttl, copy.deepcopy(value))

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self.hits = 0
            self.misses = 0

    def get_or_set(self, key: Any, producer: Callable[[], Any], *, ttl_seconds: float | None = None) -> Any:
        cached = self.get(key)
        if cached is not None:
            return cached
        value = producer()
        self.set(key, value, ttl_seconds=ttl_seconds)
        return value


def ttl_minutes_from_env(key: str, default_minutes: int) -> float:
    """Read a cache TTL from the environment; 0 (or negative) disables caching."""
    raw = os.getenv(key, "").strip()
    if not raw:
        return float(default_minutes) * 60.0
    try:
        return max(0, int(raw)) * 60.0
    except ValueError:
        return float(default_minutes) * 60.0


def get_cache(name: str) -> TTLCache:
    """Return a named process-wide cache (e.g. 'weather', 'search')."""
    return _CACHES.setdefault(name, TTLCache())


_CACHES: dict[str, TTLCache] = {}
