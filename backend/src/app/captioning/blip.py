"""BLIP captioning backend (baseline)."""

from __future__ import annotations

import torch
from PIL import Image

from .base import (
    CaptionResult,
    Captioner,
    from_pretrained_compat,
    load_pretrained_local_first,
    move_inputs,
)


class BlipCaptioner(Captioner):
    name = "blip"
    default_model = "Salesforce/blip-image-captioning-base"
    default_dtype = "float32"

    def load(self) -> None:
        from transformers import BlipForConditionalGeneration, BlipProcessor

        self.processor = load_pretrained_local_first(BlipProcessor, self.model_id)
        self.model = from_pretrained_compat(
            BlipForConditionalGeneration, self.model_id, self.dtype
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
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = move_inputs(inputs, self.device)
        with torch.inference_mode():
            output = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens or 30
            )
        text = self.processor.decode(output[0], skip_special_tokens=True).strip()
        return CaptionResult(caption=text, backend=self.name, model=self.model_id)
