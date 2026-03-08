"""
Caching layer for embeddings and query results.

Uses diskcache for persistent caching with TTL expiration.
Falls back to in-memory LRU cache if diskcache is unavailable.

Why cache matters:
- Embedding the same chunk twice wastes compute and API calls
- Repeated queries hit the same retrieval path
- In production, caching cuts latency by 60-80% on repeat queries
"""

import hashlib
import json
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from config.logging_config import get_logger
from config.settings import settings

logger = get_logger(__name__)


class CacheBackend:
    """Abstract cache interface."""

    def get(self, key: str) -> Any | None:
        raise NotImplementedError

    def set(self, key: str, value: Any, ttl: int | None = None) -> None:
        raise NotImplementedError

    def delete(self, key: str) -> None:
        raise NotImplementedError

    def clear(self) -> None:
        raise NotImplementedError

    @property
    def size(self) -> int:
        return 0


class DiskCacheBackend(CacheBackend):
    """Persistent disk-based cache using diskcache."""

    def __init__(self, cache_dir: Path | None = None):
        from diskcache import Cache

        cache_dir = cache_dir or settings.paths.cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache = Cache(
            str(cache_dir),
            size_limit=settings.cache.max_size_mb * 1024 * 1024,
        )
        logger.info(f"Initialized disk cache at {cache_dir}")

    def get(self, key: str) -> Any | None:
        return self._cache.get(key)

    def set(self, key: str, value: Any, ttl: int | None = None) -> None:
        ttl = ttl or settings.cache.ttl_seconds
        self._cache.set(key, value, expire=ttl)

    def delete(self, key: str) -> None:
        self._cache.delete(key)

    def clear(self) -> None:
        self._cache.clear()

    @property
    def size(self) -> int:
        return len(self._cache)


class InMemoryCacheBackend(CacheBackend):
    """Simple in-memory cache with TTL support."""

    def __init__(self, max_size: int = 1000):
        self._store: dict[str, tuple[Any, float]] = {}
        self._max_size = max_size

    def get(self, key: str) -> Any | None:
        if key in self._store:
            value, expiry = self._store[key]
            if expiry == 0 or time.time() < expiry:
                return value
            del self._store[key]
        return None

    def set(self, key: str, value: Any, ttl: int | None = None) -> None:
        if len(self._store) >= self._max_size:
            # Evict oldest entry
            oldest = min(self._store, key=lambda k: self._store[k][1])
            del self._store[oldest]

        expiry = time.time() + (ttl or settings.cache.ttl_seconds) if ttl != 0 else 0
        self._store[key] = (value, expiry)

    def delete(self, key: str) -> None:
        self._store.pop(key, None)

    def clear(self) -> None:
        self._store.clear()

    @property
    def size(self) -> int:
        return len(self._store)


class QueryCache:
    """
    Application-level cache for the RAG pipeline.

    Caches:
    - Embedding vectors (avoid re-embedding identical text)
    - Query results (avoid re-retrieving for repeated questions)
    - LLM responses (avoid re-generating for identical context+query)
    """

    def __init__(self):
        if settings.cache.enabled:
            try:
                self._backend = DiskCacheBackend()
            except ImportError:
                logger.warning("diskcache not available, using in-memory cache")
                self._backend = InMemoryCacheBackend()
        else:
            self._backend = InMemoryCacheBackend(max_size=0)

        self._hits = 0
        self._misses = 0

    def _make_key(self, prefix: str, content: str) -> str:
        """Generate a cache key from prefix and content."""
        content_hash = hashlib.sha256(content.encode()).hexdigest()[:16]
        return f"{prefix}:{content_hash}"

    def get_embedding(self, text: str) -> list[float] | None:
        """Get cached embedding vector."""
        key = self._make_key("emb", text)
        result = self._backend.get(key)
        if result is not None:
            self._hits += 1
            return result
        self._misses += 1
        return None

    def set_embedding(self, text: str, embedding: list[float]) -> None:
        """Cache an embedding vector."""
        key = self._make_key("emb", text)
        self._backend.set(key, embedding, ttl=86400)  # 24h for embeddings

    def get_query_result(self, query: str) -> str | None:
        """Get cached query response."""
        key = self._make_key("query", query)
        result = self._backend.get(key)
        if result is not None:
            self._hits += 1
            return result
        self._misses += 1
        return None

    def set_query_result(self, query: str, response: str) -> None:
        """Cache a query response."""
        key = self._make_key("query", query)
        self._backend.set(key, response)

    def clear(self) -> None:
        """Clear all cached data."""
        self._backend.clear()
        self._hits = 0
        self._misses = 0

    @property
    def hit_rate(self) -> float:
        """Cache hit rate as a percentage."""
        total = self._hits + self._misses
        return (self._hits / total * 100) if total > 0 else 0.0

    @property
    def stats(self) -> dict[str, Any]:
        """Cache statistics."""
        return {
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": f"{self.hit_rate:.1f}%",
            "size": self._backend.size,
            "enabled": settings.cache.enabled,
        }


# Module-level singleton
cache = QueryCache()
