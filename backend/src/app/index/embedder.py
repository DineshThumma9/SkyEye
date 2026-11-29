"""Swappable text-embedding interface for semantic frame indexing."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Embedder(ABC):
    """Base interface for embedding frame descriptions/metadata."""

    name: str = "base"
    default_model: str = ""

    def __init__(self, model_id: str | None = None) -> None:
        self.model_id = model_id or self.default_model

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an (N, D) float32 array of L2-normalized embeddings."""

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (arr / norms).astype(np.float32)


class OllamaEmbedder(Embedder):
    """Local Ollama embedder (defaults to embeddinggemma-2:740m)."""

    name = "ollama"
    default_model = "embeddinggemma-2:740m"

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        import ollama

        resp = ollama.embed(model=self.model_id, input=texts)
        embeddings = resp.get("embeddings") or []
        return _l2_normalize(np.asarray(embeddings, dtype=np.float32))


EMBEDDERS: dict[str, type[Embedder]] = {
    OllamaEmbedder.name: OllamaEmbedder,
}


def available_embedders() -> list[str]:
    return sorted(EMBEDDERS)


def get_embedder(
    backend: str = "ollama",
    model_id: str | None = None,
) -> Embedder:
    key = backend.lower()
    if key not in EMBEDDERS:
        raise ValueError(
            f"unknown embedder {backend!r}; available: {', '.join(available_embedders())}"
        )
    return EMBEDDERS[key](model_id=model_id)
