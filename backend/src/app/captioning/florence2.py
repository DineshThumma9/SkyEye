"""Florence-2 backend: caption, object detection, OCR, region captions."""

from __future__ import annotations

import json

import torch
from PIL import Image

from .base import (
    CaptionResult,
    Captioner,
    from_pretrained_compat,
    load_pretrained_local_first,
    move_inputs,
)

DEFAULT_TASK = "<MORE_DETAILED_CAPTION>"

SUPPORTED_TASKS = (
    "<CAPTION>",
    "<DETAILED_CAPTION>",
    "<MORE_DETAILED_CAPTION>",
    "<OD>",
    "<DENSE_REGION_CAPTION>",
    "<REGION_PROPOSAL>",
    "<OCR>",
    "<OCR_WITH_REGION>",
    "<CAPTION_TO_PHRASE_GROUNDING>",
    "<OPEN_VOCABULARY_DETECTION>",
    "<REGION_TO_CATEGORY>",
    "<REGION_TO_DESCRIPTION>",
    "<REGION_TO_OCR>",
)


class Florence2Captioner(Captioner):
    name = "florence2"
    default_model = "microsoft/Florence-2-base"
    default_dtype = "float32"

    def load(self) -> None:
        from transformers import AutoModelForCausalLM, AutoProcessor

        self.processor = load_pretrained_local_first(
            AutoProcessor, self.model_id, trust_remote_code=True
        )
        self.model = from_pretrained_compat(
            AutoModelForCausalLM,
            self.model_id,
            self.dtype,
            trust_remote_code=True,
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
        prompt = task or DEFAULT_TASK

        inputs = self.processor(text=prompt, images=image, return_tensors="pt")
        inputs = move_inputs(inputs, self.device)
        with torch.inference_mode():
            generated = self.model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=max_new_tokens or 1024,
                num_beams=3,
                do_sample=False,
            )
        text = self.processor.batch_decode(generated, skip_special_tokens=False)[0]

        try:
            parsed = self.processor.post_process_generation(
                text, task=prompt, image_size=(image.width, image.height)
            )
        except Exception:
            parsed = {prompt: text.replace(prompt, "").strip()}

        result = parsed.get(prompt, parsed)
        objects: list[dict] = []
        if isinstance(result, dict) and "labels" in result and "bboxes" in result:
            objects = [
                {"label": label, "bbox": bbox}
                for label, bbox in zip(result["labels"], result["bboxes"])
            ]
            caption = ", ".join(result["labels"])
        elif isinstance(result, str):
            caption = result
        else:
            caption = json.dumps(result, ensure_ascii=False)

        return CaptionResult(
            caption=caption.strip(),
            backend=self.name,
            model=self.model_id,
            task=prompt,
            objects=objects,
            raw=text,
        )
