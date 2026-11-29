"""Centralized, swappable frame + telemetry + semantic index."""

from .base import FrameIndex, FrameRecord
from .embedder import (
    Embedder,
    HuggingFaceEmbedder,
    HuggingFaceImageEmbedder,
    ImageEmbedder,
    OllamaEmbedder,
    OllamaImageEmbedder,
    available_embedders,
    available_image_embedders,
    get_embedder,
    get_image_embedder,
)
from .registry import (
    INDEX_BACKENDS,
    available_index_backends,
    clear_index_cache,
    get_index,
)
from .sqlite_index import DEFAULT_DB_PATH, SQLiteFrameIndex
from .lancedb_index import LanceDBFrameIndex

__all__ = [
    "DEFAULT_DB_PATH",
    "Embedder",
    "FrameIndex",
    "FrameRecord",
    "HuggingFaceEmbedder",
    "HuggingFaceImageEmbedder",
    "INDEX_BACKENDS",
    "ImageEmbedder",
    "LanceDBFrameIndex",
    "OllamaEmbedder",
    "OllamaImageEmbedder",
    "SQLiteFrameIndex",
    "available_embedders",
    "available_image_embedders",
    "available_index_backends",
    "clear_index_cache",
    "get_embedder",
    "get_image_embedder",
    "get_index",
]
