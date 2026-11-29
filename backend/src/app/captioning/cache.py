"""Process-wide model cache: one loaded captioner per backend/model/dtype."""

from __future__ import annotations

import threading

from .base import Captioner
from .registry import create_captioner

_CAPTIONERS: dict[str, Captioner] = {}
_LOCK = threading.Lock()


def get_captioner(
    backend: str = "blip",
    model_id: str | None = None,
    dtype: str | None = None,
) -> Captioner:
    key = f"{backend}:{model_id or ''}:{dtype or ''}"
    with _LOCK:
        if key not in _CAPTIONERS:
            _CAPTIONERS[key] = create_captioner(
                backend, model_id=model_id, dtype=dtype
            )
        return _CAPTIONERS[key]


def clear_captioners() -> None:
    """Free every loaded model (useful between benchmark runs)."""
    with _LOCK:
        for captioner in _CAPTIONERS.values():
            captioner.close()
        _CAPTIONERS.clear()
