"""Ollama local VLM backend (GGUF quantized models such as qwen2.5vl:7b)."""

from __future__ import annotations

import io
from typing import Any

from PIL import Image

from .base import CaptionResult, Captioner

DEFAULT_PROMPT = (
    "Describe this image in one detailed sentence. "
    "Only mention objects that are clearly visible."
)


class OllamaCaptioner(Captioner):
    """Caption and answer questions using a local Ollama vision model."""

    name = "ollama"
    default_model = "qwen2.5vl:7b"
    default_dtype = "float32"
    supports_ask = True

    def load(self) -> None:
        import ollama

        self._client = ollama
        self.model = ollama

    def _run(
        self,
        image: Image.Image,
        prompt: str,
        max_new_tokens: int | None = None,
    ) -> CaptionResult:
        self.ensure_loaded()
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="JPEG", quality=92)

        options: dict[str, Any] = {"temperature": 0}
        if max_new_tokens is not None:
            options["num_predict"] = max_new_tokens

        resp = self._client.chat(
            model=self.model_id,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                    "images": [buf.getvalue()],
                }
            ],
            options=options,
        )
        text = resp["message"]["content"].strip()
        return CaptionResult(
            caption=text,
            backend=self.name,
            model=self.model_id,
            task=prompt,
            raw=text,
        )

    def caption(
        self,
        image: Image.Image,
        task: str | None = None,
        max_new_tokens: int | None = None,
    ) -> CaptionResult:
        return self._run(image, task or DEFAULT_PROMPT, max_new_tokens)

    def ask(
        self,
        image: Image.Image,
        question: str,
        max_new_tokens: int | None = None,
    ) -> CaptionResult:
        return self._run(image, question, max_new_tokens)
