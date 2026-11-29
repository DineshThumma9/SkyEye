"""Index backend registry & cache."""

from __future__ import annotations

import atexit
import threading
from pathlib import Path

from .base import FrameIndex
from .sqlite_index import DEFAULT_DB_PATH, SQLiteFrameIndex
from .lancedb_index import LanceDBFrameIndex

INDEX_BACKENDS: dict[str, type[FrameIndex]] = {
    SQLiteFrameIndex.name: SQLiteFrameIndex,
    LanceDBFrameIndex.name: LanceDBFrameIndex,
}

_CACHE: dict[tuple[str, str], FrameIndex] = {}
_LOCK = threading.Lock()


def available_index_backends() -> list[str]:
    return sorted(INDEX_BACKENDS)


def get_index(
    backend: str = "sqlite",
    db_path: str | Path = DEFAULT_DB_PATH,
) -> FrameIndex:
    key = backend.lower()
    if key not in INDEX_BACKENDS:
        raise ValueError(
            f"unknown index backend {backend!r}; "
            f"available: {', '.join(available_index_backends())}"
        )
    cache_key = (key, str(db_path))
    with _LOCK:
        if cache_key not in _CACHE:
            _CACHE[cache_key] = INDEX_BACKENDS[key](db_path=db_path)
        return _CACHE[cache_key]


def clear_index_cache() -> None:
    with _LOCK:
        for idx in _CACHE.values():
            idx.close()
        _CACHE.clear()


atexit.register(clear_index_cache)
