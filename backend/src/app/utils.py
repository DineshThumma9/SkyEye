"""Small shared helpers for timestamps and image sizing."""

from __future__ import annotations

from pathlib import Path

from PIL import Image


def resolve_path(path: str | Path, base_dir: Path) -> Path:
    """Resolve `path` relative to `base_dir` unless already absolute."""
    p = Path(path)
    return p if p.is_absolute() else base_dir / p


def safe_resolve(path: str | Path, base_dir: Path, *allowed_roots: Path) -> Path:
    """Resolve *path* and verify it falls under one of the *allowed_roots*.

    Raises ``ValueError`` with a descriptive message if the resolved path
    escapes every allowed root (absolute paths, ``../`` traversal, symlinks
    pointing outside, etc.). Callers should convert this to HTTP 400.

    Parameters
    ----------
    path:
        Caller-supplied path (relative or absolute).
    base_dir:
        Base used to resolve relative paths (typically ``BACKEND_DIR``).
    *allowed_roots:
        One or more directories the resolved path must sit inside (e.g.
        ``DATA_DIR``, ``DATASET_DIR``).
    """
    resolved = resolve_path(path, base_dir).resolve()
    for root in allowed_roots:
        try:
            resolved.relative_to(root.resolve())
            return resolved
        except ValueError:
            continue
    allowed = " or ".join(str(r) for r in allowed_roots)
    raise ValueError(f"path {path!r} is outside allowed directories ({allowed})")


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


VIDEO_EXTS = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"})


def resolve_video(name_or_path: str) -> Path:
    """Resolve a full path, relative path, filename, or video stem across dataset and uploads."""
    from .config import BACKEND_DIR, DATA_DIR, DATASET_DIR

    uploads_dir = DATA_DIR / "uploads"
    raw = Path(name_or_path).expanduser()
    candidates = [
        raw,
        BACKEND_DIR / raw,
        DATASET_DIR / raw,
        DATASET_DIR / "videos" / raw,
        uploads_dir / raw,
    ]
    if raw.suffix == "":
        for root in (DATASET_DIR, DATASET_DIR / "videos", uploads_dir):
            candidates.extend(
                root / f"{name_or_path}{ext}" for ext in sorted(VIDEO_EXTS)
            )

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    matches = sorted(
        {
            path
            for root in (DATASET_DIR, uploads_dir)
            if root.exists()
            for path in root.rglob(f"{raw.name}*")
            if path.is_file() and path.suffix.lower() in VIDEO_EXTS
        }
    )
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        names = ", ".join(p.name for p in matches)
        raise ValueError(f"ambiguous video name {name_or_path!r}; matches: {names}")
    raise FileNotFoundError(f"video not found: {name_or_path!r}")
