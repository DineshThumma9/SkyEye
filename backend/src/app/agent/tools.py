"""LangChain tools over the frame index and VLM."""

from __future__ import annotations

import threading
from collections import OrderedDict
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

from ..config import DATASET_DIR, settings
from ..events import get_event_store
from ..index import get_embedder, get_index
from ..utils import VIDEO_EXTS, resolve_video


def _store():
    return get_index(settings.default_index_backend)


def _event_store():
    return get_event_store()


def _indexed_video_counts(store) -> dict[str, int]:
    """Return {video_name: indexed_frame_count} from the index store.

    Delegates to the store's aggregation so the result is not capped by a
    fixed query limit (the old 5,000-row scan dropped newer videos).
    """
    return store.video_counts()


def _resolve_video_name(name: str, store) -> str:
    """Resolve a video name against DATASET_DIR or already-indexed videos."""
    try:
        return resolve_video(name).name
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
        "lat": telemetry.get("lat"),
        "lon": telemetry.get("lon"),
        "altitude": telemetry.get("altitude"),
        "distance_m": row.get("distance_m"),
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


_INSPECT_CACHE: OrderedDict[tuple[str, float, str, str], dict[str, Any]] = OrderedDict()
_INSPECT_LOCK = threading.Lock()
_INSPECT_CACHE_MAX = 128
_INSPECT_BACKEND: ContextVar[str | None] = ContextVar("inspect_backend", default=None)


@tool
def inspect_frame(
    video: str,
    timestamp: str | float,
    question: str,
) -> dict[str, Any]:
    """Ask the VLM a question about one specific frame.

    Slow (seconds to minutes on CPU). Use only when the indexed caption is
    insufficient or the question needs visual detail that the caption lacks.
    Call at most once per (video, timestamp).
    `timestamp` accepts seconds (12.5) or mm:ss ("00:12").
    """
    try:
        from ..utils import parse_timestamp
        from ..vlm import ask_at

        path = resolve_video(video)
        backend = _INSPECT_BACKEND.get() or settings.agent_inspect_backend
        ts_sec = round(parse_timestamp(timestamp), 2)
        cache_key = (
            path.name,
            ts_sec,
            question.strip().lower(),
            backend,
        )
        with _INSPECT_LOCK:
            cached = _INSPECT_CACHE.get(cache_key)
            if cached is not None:
                _INSPECT_CACHE.move_to_end(cache_key)
                return cached

        print(
            f"[agent] inspect_frame: video={path.name} ts={timestamp} "
            f"backend={backend} question={question!r}",
            flush=True,
        )
        res = ask_at(
            video_path=path,
            question=question,
            timestamp=timestamp,
            backend=backend,
            max_side=settings.default_max_side,
        )
        print(
            f"[agent] inspect_frame done in {res.get('latency_ms', '?')} ms "
            f"(unclear={res.get('unclear')})",
            flush=True,
        )
        with _INSPECT_LOCK:
            _INSPECT_CACHE[cache_key] = res
            if len(_INSPECT_CACHE) > _INSPECT_CACHE_MAX:
                _INSPECT_CACHE.popitem(last=False)
        return res
    except Exception as exc:
        print(f"[agent] inspect_frame failed: {exc}", flush=True)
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


_SUMMARY_SAMPLE_SIZE = 12
_SUMMARY_PAGE_SIZE = 200


def _sample_captions(store, video_name: str, total: int) -> list[dict[str, Any]]:
    """Return evenly-spaced caption samples spanning the whole video.

    Frame positions are derived from the true indexed count and pages are
    walked in bounded chunks, so a long clip is summarised from start to end
    without pulling every frame into memory (the old ``[:12]`` of a 30-frame
    query only ever showed the first seconds).
    """
    sample_n = min(_SUMMARY_SAMPLE_SIZE, total)
    if sample_n <= 0:
        return []
    wanted = (
        {round(i * (total - 1) / (sample_n - 1)) for i in range(sample_n)}
        if sample_n > 1
        else {0}
    )

    sampled: list[dict[str, Any]] = []
    seen = 0
    start_sec: float | None = None
    while seen < total and len(sampled) < sample_n:
        rows = store.query_time(
            video=video_name, start_sec=start_sec, limit=_SUMMARY_PAGE_SIZE
        )
        if not rows:
            break
        for row in rows:
            if seen in wanted:
                sampled.append(row)
            seen += 1
        # Step just past the last timestamp so the next page never re-reads it.
        next_start = float(rows[-1]["timestamp_sec"]) + 1e-6
        if start_sec is not None and next_start <= start_sec:
            break  # cursor is not advancing; avoid an infinite loop
        start_sec = next_start
    return sampled


@tool
def summarize_video(video: str) -> dict[str, Any]:
    """Return compact video-level stats (captions, events, alerts) for summarization.

    Use when asked to summarize a video in one sentence or give an overview.
    """
    try:
        store = _store()
        video_name = _resolve_video_name(video, store)
        total = store.count(video_name)
        events = _event_store().query_events(video=video_name, limit=50)
        alerts = _event_store().query_alerts(video=video_name, limit=20)
        object_counts: dict[str, int] = {}
        for ev in events:
            lbl = ev.get("object_label")
            if lbl:
                object_counts[lbl] = object_counts.get(lbl, 0) + 1
        return {
            "video": video_name,
            "indexed_frames": total,
            "object_counts": object_counts,
            "alerts": [al.get("message") for al in alerts],
            "sample_captions": [
                {
                    "timestamp": f.get("timestamp"),
                    "zone": (f.get("telemetry") or {}).get("zone"),
                    "caption": f.get("caption"),
                }
                for f in _sample_captions(store, video_name, total)
            ],
        }
    except Exception as exc:
        return {"error": f"summarize_video failed: {exc}"}


@tool
def search_nearby(
    lat: float,
    lon: float,
    radius_m: float = 50.0,
    video: str | None = None,
    object_label: str | None = None,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Find indexed frames recorded within `radius_m` meters of (lat, lon).

    Use for spatial/proximity questions like "what was detected within 30m of
    (18.5204, 73.8567)?". Returns frames sorted by distance in meters.
    """
    try:
        store = _store()
        if not hasattr(store, "query_nearby"):
            return [{"message": f"spatial search not supported on backend {store.name!r}"}]
        video_name = _resolve_video_name(video, store) if video else None
        rows = store.query_nearby(
            lat=lat,
            lon=lon,
            radius_m=radius_m,
            video=video_name,
            object_label=object_label,
            limit=_limit(limit, default=10, maximum=25),
        )
        if not rows:
            return [{
                "message": (
                    f"no frames found within {radius_m}m of ({lat}, {lon}); "
                    "footage may be unmapped or outside this radius"
                )
            }]
        return [_slim(r) for r in rows]
    except Exception as exc:
        return [{"error": f"search_nearby failed: {exc}"}]


TOOLS = [
    list_videos,
    search_frames,
    search_nearby,
    get_timeline,
    find_object,
    get_events,
    get_alerts,
    summarize_video,
    inspect_frame,
]
