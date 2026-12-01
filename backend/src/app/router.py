
from __future__ import annotations

import asyncio
import json
import logging
import mimetypes
import re
import uuid
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse

from .agent import available_providers, chat as agent_chat
from .captioning import available_backends
from .events import get_event_store
from .config import (
    ASK_BACKENDS,
    BACKEND_DIR,
    CAPTIONS_DIR,
    DATA_DIR,
    DATASET_DIR,
    DEFAULT_ASK_BACKEND,
    DEFAULT_BACKEND,
    DEFAULT_INDEX_BACKEND,
    settings,
)
from .jobs import JobConflict, manager
from .index import (
    available_embedders,
    available_image_embedders,
    available_index_backends,
    get_embedder,
    get_index,
)
from .models import (
    AskImageRequest,
    AskRequest,
    CaptionJobRequest,
    CaptionRequest,
    ChatRequest,
    IndexSearchRequest,
)
from .service import caption_video
from .telemetry import load_telemetry
from .utils import resolve_path, safe_resolve
from .vlm import ask_at, ask_image, ask_search



router = APIRouter()

@router.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "caption_backends": available_backends(),
        "ask_backends": ASK_BACKENDS,
        "index_backends": available_index_backends(),
        "embedders": available_embedders(),
        "image_embedders": available_image_embedders(),
    }


@router.get("/models")
def models_endpoint() -> dict:
    """Capabilities the frontend model selectors can choose from."""
    return {
        "caption_backends": available_backends(),
        "ask_backends": ASK_BACKENDS,
        "embedder_backends": available_embedders(),
        "image_embedder_backends": available_image_embedders(),
        "index_backends": available_index_backends(),
        "llm_providers": available_providers(),
        "defaults": {
            "caption": DEFAULT_BACKEND,
            "ask": DEFAULT_ASK_BACKEND,
            "embedder": settings.default_embedder_backend,
            "embed_model": settings.default_embed_model,
            "image_embedder": settings.default_image_embedder_backend,
            "image_embed_model": settings.default_image_embed_model,
            "index": DEFAULT_INDEX_BACKEND,
            "llm": settings.agent_provider,
        },
    }


UPLOADS_DIR = DATA_DIR / "uploads"
VIDEO_SUFFIXES = {".mp4", ".webm", ".mov", ".m4v", ".mkv", ".avi", ".mpg", ".mpeg"}
TELEMETRY_SUFFIXES = {".json", ".jsonl"}


def _unique_upload_path(filename: str | None, suffix: str) -> Path:
    """Create a collision-free upload path inside UPLOADS_DIR."""
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    raw_stem = Path(filename or "upload").stem
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_stem).strip("._") or "upload"
    destination = UPLOADS_DIR / f"{safe_stem}{suffix}"
    counter = 1
    while destination.exists():
        destination = UPLOADS_DIR / f"{safe_stem}_{counter}{suffix}"
        counter += 1
    return destination


@router.post("/videos/upload")
async def upload_video(file: UploadFile = File(...)) -> dict:
    """Store an uploaded clip on the server so jobs can read it by path."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in VIDEO_SUFFIXES:
        raise HTTPException(status_code=400, detail="unsupported video type")
    video_id = uuid.uuid4().hex
    destination = _unique_upload_path(file.filename, suffix)
    with destination.open("wb") as handle:
        while chunk := await file.read(1024 * 1024):
            handle.write(chunk)
    return {
        "video_id": video_id,
        "video_path": str(destination.relative_to(BACKEND_DIR)),
        "filename": destination.name,
        "size": destination.stat().st_size,
    }


@router.post("/telemetry/upload")
async def upload_telemetry(file: UploadFile = File(...)) -> dict:
    """Validate and store a drone telemetry JSON/JSONL file for caption jobs."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in TELEMETRY_SUFFIXES:
        raise HTTPException(
            status_code=400,
            detail="unsupported telemetry type (use .json or .jsonl)",
        )
    telemetry_id = uuid.uuid4().hex
    destination = _unique_upload_path(file.filename, suffix)
    with destination.open("wb") as handle:
        while chunk := await file.read(1024 * 1024):
            handle.write(chunk)
    try:
        points = load_telemetry(destination)
    except (json.JSONDecodeError, KeyError, TypeError, ValueError, UnicodeDecodeError) as exc:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"invalid telemetry file: {exc}") from exc
    if not points:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="telemetry file contains no points")
    return {
        "telemetry_id": telemetry_id,
        "telemetry_path": str(destination.relative_to(BACKEND_DIR)),
        "filename": destination.name,
        "size": destination.stat().st_size,
        "point_count": len(points),
        "min_ts": round(points[0].timestamp_sec, 3),
        "max_ts": round(points[-1].timestamp_sec, 3),
        "has_zones": any(p.zone for p in points),
    }


@router.get("/videos/file")
def video_file(name: str) -> FileResponse:
    """Serve a known dataset/upload clip so the UI can preview it."""
    filename = Path(name).name
    for root in (UPLOADS_DIR, DATASET_DIR, DATASET_DIR / "videos"):
        if not root.exists():
            continue
        for path in root.rglob(filename):
            if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES:
                media_type = mimetypes.guess_type(path.name)[0] or "video/mp4"
                return FileResponse(path, media_type=media_type, filename=path.name)
    raise HTTPException(status_code=404, detail="video not found")


@router.post("/caption/jobs")
def create_caption_job(req: CaptionJobRequest) -> dict:
    try:
        path = safe_resolve(req.video_path, BACKEND_DIR, DATA_DIR, DATASET_DIR)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not path.is_file():
        raise HTTPException(status_code=400, detail="video not found on server")
    params = req.model_dump()
    params["video_path"] = path
    if req.telemetry_path:
        try:
            tel_path = safe_resolve(req.telemetry_path, BACKEND_DIR, DATA_DIR, DATASET_DIR)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not tel_path.is_file():
            raise HTTPException(status_code=400, detail="telemetry file not found on server")
        params["telemetry_path"] = tel_path
    try:
        job = manager.create(params)
    except JobConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"job_id": job.id, "status": job.status}


@router.get("/caption/jobs/{job_id}")
def get_caption_job(job_id: str) -> dict:
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return manager.snapshot(job)


@router.post("/caption/jobs/{job_id}/cancel")
def cancel_caption_job(job_id: str) -> dict:
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    manager.cancel(job)
    return {"job_id": job_id, "status": job.status}


@router.get("/caption/jobs/{job_id}/stream")
async def stream_caption_job(job_id: str, request: Request) -> StreamingResponse:
    """SSE stream of status / progress / frame events for one caption job."""
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    try:
        last_id = int(request.headers.get("last-event-id") or 0)
    except ValueError:
        last_id = 0
    queue = manager.subscribe(job, asyncio.get_running_loop(), last_id)

    async def event_stream():
        try:
            while True:
                if await request.is_disconnected():
                    break
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                yield (
                    f"id: {event['id']}\n"
                    f"event: {event['type']}\n"
                    f"data: {json.dumps(event['data'])}\n\n"
                )
                if event["type"] == "error" or (
                    event["type"] == "status"
                    and event["data"].get("stage") in {"done", "error", "cancelled"}
                ):
                    break
        finally:
            manager.unsubscribe(job, queue)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/chat")
def chat_endpoint(req: ChatRequest) -> dict:
    try:
        return agent_chat(
            message=req.message,
            session_id=req.session_id,
            provider=req.provider,
            model=req.model,
            vlm_backend=req.vlm_backend,
        )
    except Exception as exc:
        logging.getLogger(__name__).exception("agent chat failed: %s", exc)
        raise HTTPException(status_code=503, detail=f"agent failed: {exc}") from exc


@router.post("/caption")
def caption_endpoint(req: CaptionRequest) -> dict:
    try:
        video_path = safe_resolve(req.video_path, BACKEND_DIR, DATA_DIR, DATASET_DIR)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    rows = caption_video(
        video_path=video_path,
        interval=req.interval,
        max_frames=req.max_frames,
        backend=req.backend,
        model_id=req.model_id,
        task=req.task,
        max_new_tokens=req.max_new_tokens,
        dtype=req.dtype,
        max_side=req.max_side,
        motion_threshold=req.motion_threshold,
        min_gap_sec=req.min_gap_sec,
        motion_check_every=req.motion_check_every,
        telemetry_path=req.telemetry_path,
        index=req.index,
        embed=req.embed,
        embed_image=req.embed_image,
        index_backend=req.index_backend,
        embedder_backend=req.embedder_backend,
        embed_model=req.embed_model,
        image_embedder_backend=req.image_embedder_backend,
        image_embed_model=req.image_embed_model,
        detect=req.detect,
        detect_model=req.detect_model,
        detect_conf=req.detect_conf,
    )
    return {
        "count": len(rows),
        "output": str(
            CAPTIONS_DIR / f"{Path(req.video_path).stem}_{req.backend}_captions.jsonl"
        ),
        "captions": rows,
    }


@router.get("/events")
def events_endpoint(
    video: str | None = None,
    zone: str | None = None,
    object_label: str | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
    limit: int = 50,
) -> dict:
    rows = get_event_store().query_events(
        video=video,
        zone=zone,
        object_label=object_label,
        start_sec=start_sec,
        end_sec=end_sec,
        limit=limit,
    )
    return {"count": len(rows), "events": rows}


@router.get("/alerts")
def alerts_endpoint(
    video: str | None = None,
    severity: str | None = None,
    rule: str | None = None,
    limit: int = 50,
) -> dict:
    rows = get_event_store().query_alerts(
        video=video,
        severity=severity,
        rule=rule,
        limit=limit,
    )
    return {"count": len(rows), "alerts": rows}


@router.get("/index/frames")
def index_frames_endpoint(
    video: str | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
    object_label: str | None = None,
    zone: str | None = None,
    limit: int = 50,
    index_backend: str = DEFAULT_INDEX_BACKEND,
) -> dict:
    store = get_index(index_backend)
    if object_label:
        items = store.query_object(
            label=object_label,
            video=video,
            start_sec=start_sec,
            end_sec=end_sec,
            limit=limit,
        )
    else:
        items = store.query_time(
            start_sec=start_sec,
            end_sec=end_sec,
            video=video,
            zone=zone,
            limit=limit,
        )
    return {"count": len(items), "total_indexed": store.count(video), "frames": items}


@router.post("/index/search")
def index_search_endpoint(req: IndexSearchRequest) -> dict:
    store = get_index(req.index_backend)
    try:
        vec = get_embedder(req.embedder_backend, req.embed_model).embed_one(req.query)
    except Exception as exc:
        raise HTTPException(
            status_code=503, detail=f"embedding failed: {exc}"
        ) from exc

    if req.modality == "image":
        results = store.query_semantic(
            query_embedding=vec.tolist(),
            top_k=req.top_k,
            video=req.video,
            start_sec=req.start_sec,
            end_sec=req.end_sec,
            zone=req.zone,
            object_label=req.object_label,
            modality="image",
        )
    else:
        results = store.query_hybrid(
            query=req.query,
            query_embedding=vec.tolist(),
            top_k=req.top_k,
            video=req.video,
            start_sec=req.start_sec,
            end_sec=req.end_sec,
            zone=req.zone,
            object_label=req.object_label,
        )
    return {"query": req.query, "count": len(results), "results": results}


@router.post("/ask")
def ask_endpoint(req: AskRequest) -> dict:
    try:
        video_path = safe_resolve(req.video_path, BACKEND_DIR, DATA_DIR, DATASET_DIR)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if req.timestamp is not None:
        return ask_at(
            video_path=video_path,
            question=req.question,
            timestamp=req.timestamp,
            backend=req.backend,
            model_id=req.model_id,
            dtype=req.dtype,
            max_new_tokens=req.max_new_tokens,
            max_side=req.max_side,
            verify=req.verify,
        )
    return ask_search(
        video_path=video_path,
        question=req.question,
        backend=req.backend,
        caption_backend=req.caption_backend,
        top_k=req.top_k,
        model_id=req.model_id,
        dtype=req.dtype,
        max_new_tokens=req.max_new_tokens,
        max_side=req.max_side,
        verify=req.verify,
    )


@router.post("/ask-image")
def ask_image_endpoint(req: AskImageRequest) -> dict:
    try:
        image_path = safe_resolve(req.image_path, BACKEND_DIR, DATA_DIR, DATASET_DIR)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ask_image(
        image_path=image_path,
        question=req.question,
        backend=req.backend,
        model_id=req.model_id,
        dtype=req.dtype,
        max_new_tokens=req.max_new_tokens,
        max_side=req.max_side,
        verify=req.verify,
    )

