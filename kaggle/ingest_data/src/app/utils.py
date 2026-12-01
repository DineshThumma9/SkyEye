"""Small shared helpers for timestamps and image sizing."""

from __future__ import annotations

from pathlib import Path

from PIL import Image


def resolve_path(path: str | Path, base_dir: Path) -> Path:
    """Resolve `path` relative to `base_dir` unless already absolute."""
    p = Path(path)
    return p if p.is_absolute() else base_dir / p


def format_ts(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:05.2f}"


def parse_timestamp(value: str | float | int) -> float:
    """Accept seconds (`75`), `mm:ss` (`1:15`), or `hh:mm:ss` (`00:01:15.5`)."""
    if isinstance(value, (int, float)):
        return float(value)

    text = value.strip()
    if not text:
        raise ValueError("empty timestamp")

    parts = text.split(":")
    try:
        if len(parts) == 1:
            return float(parts[0])
        if len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    except ValueError as exc:
        raise ValueError(f"invalid timestamp {value!r}") from exc

    raise ValueError(f"invalid timestamp {value!r}; use seconds, mm:ss, or hh:mm:ss")


def resize_max_side(image: Image.Image, max_side: int | None) -> Image.Image:
    """Downscale so the longest side is `max_side`; leave smaller images alone."""
    if not max_side or max(image.size) <= max_side:
        return image
    resized = image.copy()
    resized.thumbnail((max_side, max_side), Image.LANCZOS)
    return resized
