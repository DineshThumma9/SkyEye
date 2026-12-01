"""Process-wide model cache: one loaded captioner per backend/model/dtype."""

from __future__ import annotations

from .base import Captioner
from .registry import create_captioner

_CAPTIONERS: dict[str, Captioner] = {}


def get_captioner(
    backend: str = "blip",
    model_id: str | None = None,
    dtype: str | None = None,
) -> Captioner:
    key = f"{backend}:{model_id or ''}:{dtype or ''}"
    if key not in _CAPTIONERS:
        _CAPTIONERS[key] = create_captioner(
            backend, model_id=model_id, dtype=dtype
        )
    return _CAPTIONERS[key]


def clear_captioners() -> None:
    """Free every loaded model (useful between benchmark runs)."""
    for captioner in _CAPTIONERS.values():
        captioner.close()
    _CAPTIONERS.clear()
