"""LangChain tools over the frame index and VLM."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.tools import tool

from ..config import BACKEND_DIR, DATASET_DIR, settings
from ..index import get_embedder, get_index

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def _store():
    return get_index(settings.default_index_backend)


def _video_path(name: str) -> Path:
    """Resolve a video filename, stem, or relative path under backend/dataset."""
    raw = Path(name).expanduser()
    candidates = [
        raw,
        BACKEND_DIR / raw,
        DATASET_DIR / raw,
        DATASET_DIR / "videos" / raw,
    ]
    if raw.suffix == "":
        for root in (DATASET_DIR, DATASET_DIR / "videos"):
            candidates.extend(root / f"{name}{ext}" for ext in sorted(VIDEO_EXTS))

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    matches = [
        path
        for path in DATASET_DIR.rglob(f"{raw.name}*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTS
    ]
    if matches:
        return sorted(matches)[0]
    raise FileNotFoundError(f"video not found: {name!r}")


def _slim(row: dict[str, Any]) -> dict[str, Any]:
    """Keep tool output small enough for the model context."""
    telemetry = row.get("telemetry") or {}
    objects = row.get("objects") or []
    data = {
        "video": row.get("video"),
        "timestamp": row.get("timestamp"),
        "timestamp_sec": row.get("timestamp_sec"),
        "zone": telemetry.get("zone"),
        "caption": row.get("caption"),
        "objects": [
            obj.get("label")
            for obj in objects
            if isinstance(obj, dict) and obj.get("label")
        ],
        "score": row.get("score"),
        "trigger": row.get("trigger"),
    }
    return {
        key: value
        for key, value in data.items()
        if value is not None and value != "" and value != []
    }


def _limit(value: int, default: int = 8, maximum: int = 20) -> int:
    try:
        return max(1, min(int(value), maximum))
    except (TypeError, ValueError):
        return default


@tool
def list_videos() -> list[dict[str, Any]]:
    """List indexed videos and how many frames each one has.

    Use this first when you need to know what footage is available. Videos with
    zero indexed frames are omitted because they cannot be queried yet.
    """
    store = _store()
    videos: list[dict[str, Any]] = []
    for path in sorted(DATASET_DIR.rglob("*")):
        if not (path.is_file() and path.suffix.lower() in VIDEO_EXTS):
            continue
        count = store.count(path.name)
        if count:
            videos.append(
                {
                    "video": str(path.relative_to(DATASET_DIR)),
                    "indexed_frames": count,
                }
            )
    if not videos:
        return [{"error": "no indexed videos found; run captioning first"}]
    return videos


@tool
def search_frames(
    query: str,
    video: str | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
    zone: str | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Search indexed frames by meaning and keywords.

    Use for questions about objects, people, vehicles, locations, or activities,
    e.g. "blue truck near the garage" or "person at the main gate". Returns
    matching frames with timestamp, zone, caption, objects, and a relevance score.
    """
    try:
        store = _store()
        video_name = _video_path(video).name if video else None
        top_k = _limit(top_k, default=5, maximum=10)
        query_vec = None
        try:
            query_vec = (
                get_embedder(
                    settings.default_embedder_backend, settings.default_embed_model
                )
                .embed_one(query)
                .tolist()
            )
        except Exception:
            query_vec = None
        rows = store.query_hybrid(
            query=query,
            query_embedding=query_vec,
            top_k=top_k,
            video=video_name,
            start_sec=start_sec,
            end_sec=end_sec,
            zone=zone,
        )
        return [_slim(row) for row in rows]
    except Exception as exc:
        return [{"error": f"search_frames failed: {exc}"}]


@tool
def get_timeline(
    video: str | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
    zone: str | None = None,
    limit: int = 12,
) -> list[dict[str, Any]]:
    """Return indexed frames in chronological order for a video or time window.

    Use for summaries and questions like "what happened between 00:10 and 00:45?"
    Results are ordered by video, then timestamp.
    """
    try:
        store = _store()
        video_name = _video_path(video).name if video else None
        rows = store.query_time(
            start_sec=start_sec,
            end_sec=end_sec,
            video=video_name,
            zone=zone,
            limit=_limit(limit, default=12, maximum=30),
        )
        return [_slim(row) for row in rows]
    except Exception as exc:
        return [{"error": f"get_timeline failed: {exc}"}]


@tool
def find_object(
    label: str,
    video: str | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
    limit: int = 12,
) -> list[dict[str, Any]]:
    """Find frames containing a specific object label (person, truck, car, etc.).

    Use for exact object queries such as "show all truck events".
    """
    try:
        store = _store()
        video_name = _video_path(video).name if video else None
        rows = store.query_object(
            label=label,
            video=video_name,
            start_sec=start_sec,
            end_sec=end_sec,
            limit=_limit(limit, default=12, maximum=30),
        )
        return [_slim(row) for row in rows]
    except Exception as exc:
        return [{"error": f"find_object failed: {exc}"}]


@tool
def inspect_frame(
    video: str,
    timestamp: str | float,
    question: str,
) -> dict[str, Any]:
    """Ask the VLM a question about one specific frame.

    Slow (seconds to minutes on CPU). Use only when the indexed caption is
    insufficient or the question needs visual detail that the caption lacks.
    `timestamp` accepts seconds (12.5) or mm:ss ("00:12").
    """
    try:
        from ..vlm import ask_at

        path = _video_path(video)
        return ask_at(
            video_path=path,
            question=question,
            timestamp=timestamp,
            backend=settings.agent_inspect_backend,
            max_side=settings.default_max_side,
        )
    except Exception as exc:
        return {"error": f"inspect_frame failed: {exc}"}


TOOLS = [list_videos, search_frames, get_timeline, find_object, inspect_frame]
