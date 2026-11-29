"""SmolVLM backends: small instruction-following VLMs for caption and Q&A.

Two generations are exposed:

- `smolvlm`  -> SmolVLM-500M-Instruct (Idefics3 architecture, works on 4.49)
- `smolvlm2` -> SmolVLM2-500M-Video-Instruct (`smolvlm` architecture, 4.50+)

SmolVLM2's config type is not present in transformers 4.49, which is the
version Florence-2 needs, so `smolvlm2` reports that conflict explicitly.
"""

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


class SmolVLMCaptioner(Captioner):
    """Shared SmolVLM inference path; subclasses pick model + name."""

    default_dtype = "float32"
    supports_ask = True

    def load(self) -> None:
        from transformers import AutoProcessor

        try:
            from transformers import AutoModelForImageTextToText as AutoVLM
        except ImportError:  # transformers < 4.49
            from transformers import AutoModelForVision2Seq as AutoVLM

        self.processor = load_pretrained_local_first(AutoProcessor, self.model_id)
        self.model = from_pretrained_compat(AutoVLM, self.model_id, self.dtype)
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
            messages, add_generation_prompt=True
        )
        inputs = self.processor(text=text, images=[image], return_tensors="pt")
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


class SmolVLM500MCaptioner(SmolVLMCaptioner):
    name = "smolvlm"
    default_model = "HuggingFaceTB/SmolVLM-500M-Instruct"


class SmolVLM2Captioner(SmolVLMCaptioner):
    name = "smolvlm2"
    default_model = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
    min_transformers = "4.50"

    def load(self) -> None:
        import transformers
        from packaging.version import Version

        if Version(transformers.__version__) < Version(self.min_transformers):
            raise RuntimeError(
                f"{self.model_id} needs transformers>={self.min_transformers}, "
                f"but {transformers.__version__} is installed. "
                "Florence-2 requires <4.50, so use --backend smolvlm on this "
                "environment, or run SmolVLM2 in a separate transformers 5.x venv."
            )
        super().load()
