"""Shared interface for swappable captioning backends."""

from __future__ import annotations

import gc
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import torch
from PIL import Image

DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


@dataclass
class CaptionResult:
    """Backend-agnostic caption output."""

    caption: str
    backend: str
    model: str
    task: str | None = None
    objects: list[dict[str, Any]] = field(default_factory=list)
    raw: str | None = None


def resolve_device(device: str | None = None) -> str:
    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_dtype(name: str | None, default: str) -> torch.dtype:
    key = (name or default).lower()
    if key not in DTYPES:
        raise ValueError(f"unknown dtype {key!r}; choose from {sorted(DTYPES)}")
    return DTYPES[key]


def load_pretrained_local_first(cls, model_id: str, **kwargs):
    """Load from local HF cache without network HEAD checks; download only if missing."""
    if "local_files_only" in kwargs:
        return cls.from_pretrained(model_id, **kwargs)
    try:
        return cls.from_pretrained(model_id, local_files_only=True, **kwargs)
    except OSError:
        return cls.from_pretrained(model_id, **kwargs)


def from_pretrained_compat(cls, model_id: str, dtype: torch.dtype, **kwargs):
    """Load weights on both transformers 4.x (`torch_dtype`) and 5.x (`dtype`)."""
    kwargs.setdefault("low_cpu_mem_usage", True)
    try:
        return load_pretrained_local_first(cls, model_id, dtype=dtype, **kwargs)
    except TypeError:
        return load_pretrained_local_first(cls, model_id, torch_dtype=dtype, **kwargs)


def move_inputs(inputs, device: str):
    if hasattr(inputs, "to"):
        return inputs.to(device)
    return {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}


class Captioner(ABC):
    """One model behind a stable caption interface.

    Subclasses are lazy: nothing is loaded until the first `caption()` call.
    """

    name: str = "base"
    default_model: str = ""
    default_dtype: str = "float32"
    supports_ask: bool = False

    def __init__(
        self,
        model_id: str | None = None,
        device: str | None = None,
        dtype: str | None = None,
    ) -> None:
        self.model_id = model_id or self.default_model
        self.device = resolve_device(device)
        self.dtype_name = (dtype or self.default_dtype).lower()
        self.dtype = resolve_dtype(self.dtype_name, self.default_dtype)
        self.processor = None
        self.model = None

    @abstractmethod
    def load(self) -> None:
        """Instantiate `self.processor` / `self.model`."""

    @abstractmethod
    def caption(
        self,
        image: Image.Image,
        task: str | None = None,
        max_new_tokens: int | None = None,
    ) -> CaptionResult:
        """Caption one PIL image."""

    def ask(
        self,
        image: Image.Image,
        question: str,
        max_new_tokens: int | None = None,
    ) -> CaptionResult:
        """Answer an open-ended question about one image.

        Only VLM backends implement this; caption-only models raise.
        """
        raise NotImplementedError(
            f"{self.name} does not support open-ended questions; "
            "use smolvlm, qwen2vl, or moondream2"
        )

    def ensure_loaded(self) -> None:
        if self.model is None:
            self.load()

    def close(self) -> None:
        self.model = None
        self.processor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def describe(self) -> str:
        return f"{self.name} ({self.model_id}, dtype={self.dtype_name}, device={self.device})"
