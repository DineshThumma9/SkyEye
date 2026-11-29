"""LangChain tools over the frame index and VLM."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.tools import tool

from ..config import BACKEND_DIR, DATA_DIR, DATASET_DIR, settings
from ..events import get_event_store
from ..index import get_embedder, get_index

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
UPLOADS_DIR = DATA_DIR / "uploads"


def _store():
    return get_index(settings.default_index_backend)


def _event_store():
    return get_event_store()


def _video_path(name: str) -> Path:
    """Resolve a video filename, stem, or relative path under dataset or uploads."""
    raw = Path(name).expanduser()
    candidates = [
        raw,
        BACKEND_DIR / raw,
        DATASET_DIR / raw,
        DATASET_DIR / "videos" / raw,
        UPLOADS_DIR / raw,
    ]
    if raw.suffix == "":
        for root in (DATASET_DIR, DATASET_DIR / "videos", UPLOADS_DIR):
            candidates.extend(root / f"{name}{ext}" for ext in sorted(VIDEO_EXTS))

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    matches = sorted(
        {
            path
            for root in (DATASET_DIR, UPLOADS_DIR)
            if root.exists()
            for path in root.rglob(f"{raw.name}*")
            if path.is_file() and path.suffix.lower() in VIDEO_EXTS
        }
    )
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        names = ", ".join(p.name for p in matches)
        raise ValueError(f"ambiguous video name {name!r}; matches: {names}")
    raise FileNotFoundError(f"video not found: {name!r}")


def _indexed_video_counts(store) -> dict[str, int]:
    """Return {video_name: indexed_frame_count} from the index store."""
    counts: dict[str, int] = {}
    for row in store.query_time(limit=5000):
        video_name = row.get("video")
        if video_name:
            counts[video_name] = counts.get(video_name, 0) + 1
    return counts


def _resolve_video_name(name: str, store) -> str:
    """Resolve a video name against DATASET_DIR or already-indexed videos."""
    try:
        return _video_path(name).name
    except FileNotFoundError:
        pass

    indexed = sorted(_indexed_video_counts(store))
    if name in indexed:
        return name
    stem_matches = [v for v in indexed if Path(v).stem == Path(name).stem]
    if len(stem_matches) == 1:
        return stem_matches[0]
    prefix_matches = [v for v in indexed if v.startswith(name)]
    if len(prefix_matches) == 1:
        return prefix_matches[0]
    if len(prefix_matches) > 1 or len(stem_matches) > 1:
        matches = stem_matches if len(stem_matches) > 1 else prefix_matches
        raise ValueError(f"ambiguous video name {name!r}; matches: {', '.join(matches)}")
    raise FileNotFoundError(f"indexed video not found: {name!r}")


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


_MIN_VECTOR_SCORE = 0.25


@tool
def list_videos() -> list[dict[str, Any]]:
    """List indexed videos and how many frames each one has.

    Use this first when you need to know what footage is available. Includes
    all indexed videos, whether or not the source video file is on disk.
    """
    store = _store()
    counts = _indexed_video_counts(store)
    if not counts:
        return [{"error": "no indexed videos found; run captioning first"}]

    on_disk = {
        path.name: str(path.relative_to(DATASET_DIR))
        for path in DATASET_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTS
    }
    return [
        {
            "video": on_disk.get(name, name),
            "indexed_frames": count,
            "has_video_file": name in on_disk,
        }
        for name, count in sorted(counts.items())
    ]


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

    Use for questions about objects, people, vehicles, or activities,
    e.g. "yellow truck on road" or "person standing near building". Returns
    matching frames with timestamp, zone (if present), caption, objects, and score.
    """
    try:
        store = _store()
        video_name = _resolve_video_name(video, store) if video else None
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
        filtered = [
            row
            for row in rows
            if row.get("bm25_score") is not None
            or row.get("vector_score") is None
            or float(row["vector_score"]) >= _MIN_VECTOR_SCORE
        ]
        if not filtered:
            return [{"message": f"no matching frames found for {query!r}"}]
        return [_slim(row) for row in filtered]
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
        video_name = _resolve_video_name(video, store) if video else None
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
        video_name = _resolve_video_name(video, store) if video else None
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


@tool
def get_events(
    video: str | None = None,
    zone: str | None = None,
    object_label: str | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Query structured object/activity events logged during video ingest.

    Use for questions about detected objects, activity timelines, or zone logs.
    """
    try:
        store = _store()
        video_name = _resolve_video_name(video, store) if video else None
        rows = _event_store().query_events(
            video=video_name,
            zone=zone,
            object_label=object_label,
            start_sec=start_sec,
            end_sec=end_sec,
            limit=_limit(limit, default=20, maximum=50),
        )
        if not rows:
            return [{"message": "no matching events logged"}]
        return rows
    except Exception as exc:
        return [{"error": f"get_events failed: {exc}"}]


@tool
def get_alerts(
    video: str | None = None,
    severity: str | None = None,
    rule: str | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Query real-time security/behavior alerts triggered during video ingest.

    Use first when asked about alerts, suspicious activity, loitering, or repeat sightings.
    """
    try:
        store = _store()
        video_name = _resolve_video_name(video, store) if video else None
        rows = _event_store().query_alerts(
            video=video_name,
            severity=severity,
            rule=rule,
            limit=_limit(limit, default=20, maximum=50),
        )
        if not rows:
            return [{"message": "no alerts triggered"}]
        return rows
    except Exception as exc:
        return [{"error": f"get_alerts failed: {exc}"}]


@tool
def summarize_video(video: str) -> dict[str, Any]:
    """Return compact video-level stats (captions, events, alerts) for summarization.

    Use when asked to summarize a video in one sentence or give an overview.
    """
    try:
        store = _store()
        video_name = _resolve_video_name(video, store)
        frames = store.query_time(video=video_name, limit=30)
        events = _event_store().query_events(video=video_name, limit=50)
        alerts = _event_store().query_alerts(video=video_name, limit=20)
        object_counts: dict[str, int] = {}
        for ev in events:
            lbl = ev.get("object_label")
            if lbl:
                object_counts[lbl] = object_counts.get(lbl, 0) + 1
        return {
            "video": video_name,
            "indexed_frames": len(frames),
            "object_counts": object_counts,
            "alerts": [al.get("message") for al in alerts],
            "sample_captions": [
                {
                    "timestamp": f.get("timestamp"),
                    "zone": (f.get("telemetry") or {}).get("zone"),
                    "caption": f.get("caption"),
                }
                for f in frames[:12]
            ],
        }
    except Exception as exc:
        return {"error": f"summarize_video failed: {exc}"}


TOOLS = [
    list_videos,
    search_frames,
    get_timeline,
    find_object,
    get_events,
    get_alerts,
    summarize_video,
    inspect_frame,
]
