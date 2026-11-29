"""Pydantic request schemas for the FastAPI router."""

from __future__ import annotations

from pydantic import BaseModel

from .config import DEFAULT_ASK_BACKEND, DEFAULT_BACKEND, settings


class CaptionRequest(BaseModel):
    video_path: str
    interval: float = settings.default_interval
    max_frames: int | None = None
    backend: str = DEFAULT_BACKEND
    model_id: str | None = None
    task: str | None = None
    max_new_tokens: int | None = None
    dtype: str | None = None
    max_side: int | None = None
    motion_threshold: float | None = settings.default_motion_threshold
    min_gap_sec: float = settings.default_min_gap_sec
    motion_check_every: int = settings.default_motion_check_every
    telemetry_path: str | None = None
    index: bool = True
    embed: bool = True
    embed_image: bool = True
    index_backend: str = settings.default_index_backend
    embedder_backend: str = settings.default_embedder_backend
    embed_model: str | None = settings.default_embed_model
    image_embedder_backend: str = settings.default_image_embedder_backend
    image_embed_model: str | None = settings.default_image_embed_model
    detect: bool = settings.default_detect
    detect_model: str | None = None
    detect_conf: float = settings.default_detect_conf


class CaptionJobRequest(BaseModel):
    """Parameters accepted when the frontend starts a caption job."""

    video_path: str
    backend: str = DEFAULT_BACKEND
    model_id: str | None = None
    task: str | None = None
    interval: float = settings.default_interval
    max_frames: int | None = None
    max_new_tokens: int | None = None
    dtype: str | None = None
    max_side: int | None = None
    motion_threshold: float | None = settings.default_motion_threshold
    min_gap_sec: float = settings.default_min_gap_sec
    motion_check_every: int = settings.default_motion_check_every
    index: bool = True
    embed: bool = True
    embed_image: bool = True
    index_backend: str = settings.default_index_backend
    embedder_backend: str = settings.default_embedder_backend
    embed_model: str | None = settings.default_embed_model
    image_embedder_backend: str = settings.default_image_embedder_backend
    image_embed_model: str | None = settings.default_image_embed_model
    detect: bool = settings.default_detect
    detect_model: str | None = None
    detect_conf: float = settings.default_detect_conf


class IndexSearchRequest(BaseModel):
    query: str
    top_k: int = 5
    video: str | None = None
    start_sec: float | None = None
    end_sec: float | None = None
    zone: str | None = None
    object_label: str | None = None
    modality: str = "text"
    index_backend: str = settings.default_index_backend
    embedder_backend: str = settings.default_embedder_backend
    embed_model: str | None = settings.default_embed_model


class _BaseAskRequest(BaseModel):
    question: str
    backend: str = DEFAULT_ASK_BACKEND
    model_id: str | None = None
    dtype: str | None = None
    max_new_tokens: int | None = None
    max_side: int | None = settings.default_max_side
    verify: bool = False


class AskRequest(_BaseAskRequest):
    video_path: str
    timestamp: str | float | None = None
    caption_backend: str = DEFAULT_BACKEND
    top_k: int = 5


class AskImageRequest(_BaseAskRequest):
    image_path: str


class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"
    provider: str | None = None
    model: str | None = None
