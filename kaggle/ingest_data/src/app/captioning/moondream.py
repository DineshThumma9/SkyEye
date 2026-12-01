"""Moondream2 backend: caption, visual query, detect, point."""

from __future__ import annotations

import torch
from PIL import Image

from .base import CaptionResult, Captioner, from_pretrained_compat

DEFAULT_REVISION = "2025-06-21"
CAPTION_LENGTHS = ("short", "normal", "long")


class MoondreamCaptioner(Captioner):
    name = "moondream2"
    default_model = "vikhyatk/moondream2"
    default_dtype = "bfloat16"
    supports_ask = True

    def __init__(
        self,
        model_id: str | None = None,
        device: str | None = None,
        dtype: str | None = None,
        revision: str | None = None,
    ) -> None:
        super().__init__(model_id, device, dtype)
        self.revision = revision or DEFAULT_REVISION

    def load(self) -> None:
        from transformers import AutoModelForCausalLM

        self.model = from_pretrained_compat(
            AutoModelForCausalLM,
            self.model_id,
            self.dtype,
            trust_remote_code=True,
            revision=self.revision,
        )
        self.model.to(self.device)
        self.model.eval()

    def caption(
        self,
        image: Image.Image,
        task: str | None = None,
        max_new_tokens: int | None = None,
    ) -> CaptionResult:
        self.ensure_loaded()
        length = task if task in CAPTION_LENGTHS else "normal"
        with torch.inference_mode():
            result = self.model.caption(image, length=length)
        return CaptionResult(
            caption=result["caption"].strip(),
            backend=self.name,
            model=f"{self.model_id}@{self.revision}",
            task=length,
            raw=str(result),
        )

    def ask(
        self,
        image: Image.Image,
        question: str,
        max_new_tokens: int | None = None,
    ) -> CaptionResult:
        self.ensure_loaded()
        with torch.inference_mode():
            result = self.model.query(image, question)
        return CaptionResult(
            caption=result["answer"].strip(),
            backend=self.name,
            model=f"{self.model_id}@{self.revision}",
            task=question,
            raw=str(result),
        )
