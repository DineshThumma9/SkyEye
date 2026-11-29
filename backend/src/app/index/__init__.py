"""Centralized, swappable frame + telemetry + semantic index."""

from .base import FrameIndex, FrameRecord
from .embedder import Embedder, OllamaEmbedder, available_embedders, get_embedder
from .registry import (
    INDEX_BACKENDS,
    available_index_backends,
    clear_index_cache,
    get_index,
)
from .sqlite_index import DEFAULT_DB_PATH, SQLiteFrameIndex

__all__ = [
    "DEFAULT_DB_PATH",
    "Embedder",
    "FrameIndex",
    "FrameRecord",
    "INDEX_BACKENDS",
    "OllamaEmbedder",
    "SQLiteFrameIndex",
    "available_embedders",
    "available_index_backends",
    "clear_index_cache",
    "get_embedder",
    "get_index",
]
