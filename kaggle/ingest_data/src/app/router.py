
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException

from .agent import chat as agent_chat
from .captioning import available_backends
from .config import ASK_BACKENDS, CAPTIONS_DIR, DEFAULT_INDEX_BACKEND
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
    CaptionRequest,
    ChatRequest,
    IndexSearchRequest,
)
from .service import caption_video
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


@router.post("/chat")
def chat_endpoint(req: ChatRequest) -> dict:
    try:
        return agent_chat(
            message=req.message,
            session_id=req.session_id,
            provider=req.provider,
            model=req.model,
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"agent failed: {exc}") from exc


@router.post("/caption")
def caption_endpoint(req: CaptionRequest) -> dict:
    rows = caption_video(
        video_path=req.video_path,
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
    )
    return {
        "count": len(rows),
        "output": str(
            CAPTIONS_DIR / f"{Path(req.video_path).stem}_{req.backend}_captions.jsonl"
        ),
        "captions": rows,
    }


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
    if req.timestamp is not None:
        return ask_at(
            video_path=req.video_path,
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
        video_path=req.video_path,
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
    return ask_image(
        image_path=req.image_path,
        question=req.question,
        backend=req.backend,
        model_id=req.model_id,
        dtype=req.dtype,
        max_new_tokens=req.max_new_tokens,
        max_side=req.max_side,
        verify=req.verify,
    )

