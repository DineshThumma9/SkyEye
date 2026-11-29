"""Backend registry: the only place that knows concrete model classes."""

from __future__ import annotations

from .base import Captioner
from .blip import BlipCaptioner
from .florence2 import Florence2Captioner
from .moondream import MoondreamCaptioner
from .ollama import OllamaCaptioner
from .qwen2vl import Qwen2VLCaptioner
from .remote_vlm import (
    GeminiVLMCaptioner,
    GroqVLMCaptioner,
    NvidiaVLMCaptioner,
    OpenRouterVLMCaptioner,
)
from .smolvlm import SmolVLM2Captioner, SmolVLM500MCaptioner

BACKENDS: dict[str, type[Captioner]] = {
    BlipCaptioner.name: BlipCaptioner,
    Florence2Captioner.name: Florence2Captioner,
    GeminiVLMCaptioner.name: GeminiVLMCaptioner,
    GroqVLMCaptioner.name: GroqVLMCaptioner,
    MoondreamCaptioner.name: MoondreamCaptioner,
    NvidiaVLMCaptioner.name: NvidiaVLMCaptioner,
    OllamaCaptioner.name: OllamaCaptioner,
    OpenRouterVLMCaptioner.name: OpenRouterVLMCaptioner,
    Qwen2VLCaptioner.name: Qwen2VLCaptioner,
    SmolVLM500MCaptioner.name: SmolVLM500MCaptioner,
    SmolVLM2Captioner.name: SmolVLM2Captioner,
}


def available_backends() -> list[str]:
    return sorted(BACKENDS)


def create_captioner(backend: str = "blip", **kwargs) -> Captioner:
    key = backend.lower()
    if key not in BACKENDS:
        raise ValueError(
            f"unknown caption backend {backend!r}; "
            f"available: {', '.join(available_backends())}"
        )
    return BACKENDS[key](**kwargs)
