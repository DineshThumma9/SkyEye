"""Qwen2-VL-2B backend: instruction-following VLM with strong OCR."""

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

DEFAULT_PROMPT = (
    "Describe this image in one detailed sentence. "
    "Only mention objects that are clearly visible."
)


class Qwen2VLCaptioner(Captioner):
    name = "qwen2vl"
    default_model = "Qwen/Qwen2-VL-2B-Instruct"
    default_dtype = "bfloat16"
    supports_ask = True

    def load(self) -> None:
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        self.processor = load_pretrained_local_first(AutoProcessor, self.model_id)
        self.model = from_pretrained_compat(
            Qwen2VLForConditionalGeneration, self.model_id, self.dtype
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
        prompt = task or DEFAULT_PROMPT
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text], images=[image], padding=True, return_tensors="pt"
        )
        inputs = move_inputs(inputs, self.device)
        with torch.inference_mode():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens or 64,
                do_sample=False,
            )
        new_tokens = generated[:, inputs["input_ids"].shape[1] :]
        caption = self.processor.batch_decode(
            new_tokens, skip_special_tokens=True
        )[0].strip()
        return CaptionResult(
            caption=caption,
            backend=self.name,
            model=self.model_id,
            task=prompt,
        )

    def ask(
        self,
        image: Image.Image,
        question: str,
        max_new_tokens: int | None = None,
    ) -> CaptionResult:
        return self.caption(image, task=question, max_new_tokens=max_new_tokens)
