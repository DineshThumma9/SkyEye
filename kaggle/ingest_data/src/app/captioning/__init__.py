"""Swappable captioning and VLM backends.

Usage:
    from captioning import get_captioner

    captioner = get_captioner("blip")
    result = captioner.caption(image)
    print(result.caption)

    vlm = get_captioner("smolvlm")
    answer = vlm.ask(image, "Is there a laptop on the desk?")
    print(answer.caption)
"""

from .base import CaptionResult, Captioner
from .cache import clear_captioners, get_captioner
from .registry import BACKENDS, available_backends, create_captioner

__all__ = [
    "BACKENDS",
    "CaptionResult",
    "Captioner",
    "available_backends",
    "clear_captioners",
    "create_captioner",
    "get_captioner",
]
