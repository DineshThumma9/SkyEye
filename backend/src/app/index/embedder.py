"""Swappable text-embedding interface for semantic frame indexing."""

from __future__ import annotations

import base64
import io
from abc import ABC, abstractmethod

import numpy as np
from PIL import Image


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


class HuggingFaceEmbedder(Embedder):
    """Local SentenceTransformer embedder (works on Kaggle and offline)."""

    name = "huggingface"
    default_model = "google/embeddinggemma-2"

    def __init__(self, model_id: str | None = None) -> None:
        super().__init__(model_id)
        self._model = None

    def _get_model(self):
        if self._model is None:
            import torch
            from sentence_transformers import SentenceTransformer

            dtype = (
                torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
            )
            self._model = SentenceTransformer(
                self.model_id, model_kwargs={"torch_dtype": dtype}
            )
        return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        vecs = self._get_model().encode(
            list(texts), normalize_embeddings=True, batch_size=32
        )
        return np.asarray(vecs, dtype=np.float32)


EMBEDDERS: dict[str, type[Embedder]] = {
    OllamaEmbedder.name: OllamaEmbedder,
    HuggingFaceEmbedder.name: HuggingFaceEmbedder,
}


def available_embedders() -> list[str]:
    return sorted(EMBEDDERS)


_EMBEDDER_CACHE: dict[tuple[str, str], Embedder] = {}


def get_embedder(
    backend: str = "ollama",
    model_id: str | None = None,
) -> Embedder:
    key = backend.lower()
    if key not in EMBEDDERS:
        raise ValueError(
            f"unknown embedder {backend!r}; available: {', '.join(available_embedders())}"
        )
    cache_key = (key, model_id or "")
    if cache_key not in _EMBEDDER_CACHE:
        _EMBEDDER_CACHE[cache_key] = EMBEDDERS[key](model_id=model_id)
    return _EMBEDDER_CACHE[cache_key]


class ImageEmbedder(ABC):
    """Base interface for swappable image/multimodal embedding models."""

    name: str = "base"
    default_model: str = ""

    def __init__(self, model_id: str | None = None) -> None:
        self.model_id = model_id or self.default_model

    @abstractmethod
    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        """Return an (N, D) float32 array of L2-normalized image embeddings."""

    def embed_image(self, image: Image.Image) -> np.ndarray:
        return self.embed_images([image])[0]


class OllamaImageEmbedder(ImageEmbedder):
    """Local Ollama multimodal image embedder (defaults to embeddinggemma-2:740m)."""

    name = "ollama"
    default_model = "embeddinggemma-2:740m"

    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        if not images:
            return np.empty((0, 0), dtype=np.float32)
        import ollama

        data_uris: list[str] = []
        for img in images:
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="JPEG", quality=90)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            data_uris.append(f"data:image/jpeg;base64,{b64}")

        resp = ollama.embed(model=self.model_id, input=data_uris)
        embeddings = resp.get("embeddings") or []
        return _l2_normalize(np.asarray(embeddings, dtype=np.float32))


class HuggingFaceImageEmbedder(ImageEmbedder):
    """Multimodal embeddings from the same local SentenceTransformer."""

    name = "huggingface"
    default_model = "google/embeddinggemma-2"

    def __init__(self, model_id: str | None = None) -> None:
        super().__init__(model_id)
        self._model = None

    def _get_model(self):
        if self._model is None:
            import torch
            from sentence_transformers import SentenceTransformer

            dtype = (
                torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
            )
            self._model = SentenceTransformer(
                self.model_id, model_kwargs={"torch_dtype": dtype}
            )
        return self._model

    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        if not images:
            return np.empty((0, 0), dtype=np.float32)
        vecs = []
        for image in images:
            vec = self._get_model().encode(
                {"image": image}, normalize_embeddings=True
            )
            vecs.append(np.asarray(vec, dtype=np.float32).reshape(-1))
        return _l2_normalize(np.stack(vecs))


IMAGE_EMBEDDERS: dict[str, type[ImageEmbedder]] = {
    OllamaImageEmbedder.name: OllamaImageEmbedder,
    HuggingFaceImageEmbedder.name: HuggingFaceImageEmbedder,
}


def available_image_embedders() -> list[str]:
    return sorted(IMAGE_EMBEDDERS)


_IMAGE_EMBEDDER_CACHE: dict[tuple[str, str], ImageEmbedder] = {}


def get_image_embedder(
    backend: str = "ollama",
    model_id: str | None = None,
) -> ImageEmbedder:
    key = backend.lower()
    if key not in IMAGE_EMBEDDERS:
        raise ValueError(
            f"unknown image embedder {backend!r}; "
            f"available: {', '.join(available_image_embedders())}"
        )
    cache_key = (key, model_id or "")
    if cache_key not in _IMAGE_EMBEDDER_CACHE:
        _IMAGE_EMBEDDER_CACHE[cache_key] = IMAGE_EMBEDDERS[key](model_id=model_id)
    return _IMAGE_EMBEDDER_CACHE[cache_key]
