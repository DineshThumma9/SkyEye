"""Remote API-backed VLM backends (Gemini, OpenRouter, Groq Vision)."""

from __future__ import annotations

import base64
import io
from abc import abstractmethod
from typing import Any

from PIL import Image

from .base import CaptionResult, Captioner

DEFAULT_PROMPT = (
    "Describe this image in one detailed sentence. "
    "Only mention objects that are clearly visible."
)


def _jpeg_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=92)
    return buf.getvalue()


class _RemoteVLMCaptioner(Captioner):
    """Shared caption/ask flow for remote multimodal APIs."""

    default_dtype = "float32"
    supports_ask = True

    def __init__(
        self,
        model_id: str | None = None,
        device: str | None = None,
        dtype: str | None = None,
    ) -> None:
        super().__init__(model_id=model_id, device=device or "remote", dtype=dtype)
        self._client: Any = None

    @abstractmethod
    def _infer(
        self,
        image: Image.Image,
        prompt: str,
        max_new_tokens: int | None = None,
    ) -> str:
        """Send `image` + `prompt` to the remote API and return response text."""

    def _run(
        self,
        image: Image.Image,
        prompt: str,
        max_new_tokens: int | None = None,
    ) -> CaptionResult:
        self.ensure_loaded()
        text = self._infer(image, prompt, max_new_tokens).strip()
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


class GeminiVLMCaptioner(_RemoteVLMCaptioner):
    """Google Gemini Vision backend via `google-genai`."""

    name = "gemini"
    default_model = "gemini-2.5-flash"

    def load(self) -> None:
        from google import genai
        from ..config import settings

        if not settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not set in backend/.env")
        self._client = genai.Client(api_key=settings.gemini_api_key)
        self.model = self._client

    def _infer(
        self,
        image: Image.Image,
        prompt: str,
        max_new_tokens: int | None = None,
    ) -> str:
        from google.genai import types

        cfg_kwargs: dict[str, Any] = {"temperature": 0.0}
        if max_new_tokens is not None:
            cfg_kwargs["max_output_tokens"] = max_new_tokens
        resp = self._client.models.generate_content(
            model=self.model_id,
            contents=[
                types.Part.from_bytes(data=_jpeg_bytes(image), mime_type="image/jpeg"),
                prompt,
            ],
            config=types.GenerateContentConfig(**cfg_kwargs),
        )
        return resp.text or ""


class _OpenAIVisionBase(_RemoteVLMCaptioner):
    """Shared chat.completions vision call for OpenAI-compatible APIs."""

    def _infer(
        self,
        image: Image.Image,
        prompt: str,
        max_new_tokens: int | None = None,
    ) -> str:
        b64 = base64.b64encode(_jpeg_bytes(image)).decode("ascii")
        kwargs: dict[str, Any] = {
            "model": self.model_id,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                        },
                    ],
                }
            ],
        }
        if max_new_tokens is not None:
            kwargs["max_tokens"] = max_new_tokens
        resp = self._client.chat.completions.create(**kwargs)
        return resp.choices[0].message.content or ""


class OpenRouterVLMCaptioner(_OpenAIVisionBase):
    """OpenRouter Vision backend via OpenAI-compatible client."""

    name = "openrouter"
    default_model = "google/gemini-2.0-flash-001"

    def load(self) -> None:
        from openai import OpenAI
        from ..config import settings

        if not settings.openrouter_api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set in backend/.env")
        self._client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=settings.openrouter_api_key,
        )
        self.model = self._client


class GroqVLMCaptioner(_OpenAIVisionBase):
    """Groq Vision backend via `groq` client."""

    name = "groq"
    default_model = "meta-llama/llama-4-scout-17b-16e-instruct"

    def load(self) -> None:
        from groq import Groq
        from ..config import settings

        if not settings.groq_api_key:
            raise RuntimeError("GROQ_API_KEY is not set in backend/.env")
        self._client = Groq(api_key=settings.groq_api_key)
        self.model = self._client


class NvidiaVLMCaptioner(_OpenAIVisionBase):
    """NVIDIA NIM Vision backend via OpenAI-compatible client."""

    name = "nvidia"
    default_model = "meta/llama-3.2-11b-vision-instruct"

    def load(self) -> None:
        from openai import OpenAI
        from ..config import settings

        if not settings.nvidia_api_key:
            raise RuntimeError("NVIDIA_API_KEY is not set in backend/.env")
        self._client = OpenAI(
            base_url="https://integrate.api.nvidia.com/v1",
            api_key=settings.nvidia_api_key,
        )
        self.model = self._client
