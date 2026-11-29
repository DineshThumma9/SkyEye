"""Point queries and caption-search queries against a VLM backend."""

from __future__ import annotations

import json
import time
from pathlib import Path

from PIL import Image

from ..captioning import get_captioner
from ..config import (
    BACKEND_DIR,
    CAPTIONS_DIR,
    DEFAULT_ASK_BACKEND,
    DEFAULT_BACKEND as DEFAULT_CAPTION_BACKEND,
    DEFAULT_MAX_SIDE,
    settings,
)
from ..index import get_embedder, get_index
from ..utils import format_ts, parse_timestamp, resize_max_side, resolve_path
from .answer import parse_answer
from .frames import get_frame_store
from .prompts import point_prompt


def _ask_pil_image(
    image: Image.Image,
    question: str,
    timestamp_label: str,
    backend: str = DEFAULT_ASK_BACKEND,
    model_id: str | None = None,
    dtype: str | None = None,
    max_new_tokens: int | None = None,
    verify: bool = False,
) -> dict:
    """Run a Q&A VLM on an RGB image, with optional Florence-2 <OD> verification."""
    import torch

    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    captioner = get_captioner(backend, model_id, dtype)
    if not captioner.supports_ask:
        raise ValueError(
            f"backend {backend!r} does not support questions; "
            "choose smolvlm, qwen2vl, or moondream2"
        )

    prompt = point_prompt(timestamp_label, question)
    print(f"[vlm] running {backend} on {timestamp_label}...", flush=True)
    started = time.perf_counter()
    result = captioner.ask(image, prompt, max_new_tokens)
    latency_ms = (time.perf_counter() - started) * 1000
    print(f"[vlm] {backend} finished in {latency_ms:.0f} ms", flush=True)
    parsed = parse_answer(result.caption)

    payload = {
        "question": question,
        "answer": parsed.answer,
        "evidence": parsed.evidence,
        "confidence": parsed.confidence,
        "unclear": parsed.unclear,
        "parsed": parsed.parsed,
        "raw": parsed.raw,
        "backend": result.backend,
        "model": result.model,
        "latency_ms": round(latency_ms, 1),
    }

    if verify:
        od_started = time.perf_counter()
        od_result = get_captioner("florence2").caption(image, task="<OD>")
        payload["detected_objects"] = od_result.objects
        payload["verify_latency_ms"] = round(
            (time.perf_counter() - od_started) * 1000, 1
        )

    return payload


def ask_image(
    image_path: str | Path,
    question: str,
    backend: str = DEFAULT_ASK_BACKEND,
    model_id: str | None = None,
    dtype: str | None = None,
    max_new_tokens: int | None = None,
    max_side: int | None = DEFAULT_MAX_SIDE,
    verify: bool = False,
) -> dict:
    """Answer a question about a standalone image file."""
    path = resolve_path(image_path, BACKEND_DIR)
    if not path.exists():
        raise FileNotFoundError(f"image not found: {path}")

    image = Image.open(path).convert("RGB")
    image = resize_max_side(image, max_side)

    result = _ask_pil_image(
        image=image,
        question=question,
        timestamp_label="standalone frame",
        backend=backend,
        model_id=model_id,
        dtype=dtype,
        max_new_tokens=max_new_tokens,
        verify=verify,
    )
    return {
        "mode": "image",
        "image_path": str(path),
        **result,
    }


def ask_at(
    video_path: str | Path,
    question: str,
    timestamp: str | float | int,
    backend: str = DEFAULT_ASK_BACKEND,
    model_id: str | None = None,
    dtype: str | None = None,
    max_new_tokens: int | None = None,
    max_side: int | None = DEFAULT_MAX_SIDE,
    verify: bool = False,
) -> dict:
    """Answer a question about the frame at (or just before) `timestamp`."""
    seconds = parse_timestamp(timestamp)
    ref = get_frame_store(video_path).resolve(seconds)

    image = Image.open(ref.path).convert("RGB")
    image = resize_max_side(image, max_side)

    ts_label = format_ts(ref.timestamp_sec)
    result = _ask_pil_image(
        image=image,
        question=question,
        timestamp_label=ts_label,
        backend=backend,
        model_id=model_id,
        dtype=dtype,
        max_new_tokens=max_new_tokens,
        verify=verify,
    )
    return {
        "mode": "point",
        "video": ref.video,
        "timestamp_sec": ref.timestamp_sec,
        "timestamp": ts_label,
        "frame_index": ref.frame_index,
        "frame_path": str(ref.path),
        **result,
    }


def load_captions(
    video_path: str | Path, backend: str = DEFAULT_CAPTION_BACKEND
) -> list[dict]:
    stem = Path(video_path).stem
    candidates = [
        CAPTIONS_DIR / f"{stem}_{backend}_captions.jsonl",
        # Legacy BLIP output from before the backend-aware filename.
        CAPTIONS_DIR / f"{stem}_captions.jsonl",
    ]
    path = next((item for item in candidates if item.exists()), None)
    if path is None:
        raise FileNotFoundError(
            f"caption index not found: {candidates[0]}; run the captioner first"
        )

    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _retrieve_candidates(
    video_path: str | Path,
    question: str,
    caption_backend: str,
    top_k: int,
) -> list[dict]:
    """Retrieve candidate frames via unified SQLite FTS5 + embedding hybrid search."""
    video_name = Path(video_path).name
    store = get_index(settings.default_index_backend)
    if store.count(video_name) > 0:
        q_vec: list[float] | None = None
        try:
            q_vec = (
                get_embedder(
                    settings.default_embedder_backend, settings.default_embed_model
                )
                .embed_one(question)
                .tolist()
            )
        except Exception:
            q_vec = None
        return store.query_hybrid(
            query=question,
            query_embedding=q_vec,
            top_k=top_k,
            video=video_name,
        )

    # Fallback for legacy JSONL-only clips not yet indexed in index.db
    return load_captions(video_path, caption_backend)[:top_k]


def ask_search(
    video_path: str | Path,
    question: str,
    backend: str = DEFAULT_ASK_BACKEND,
    caption_backend: str = DEFAULT_CAPTION_BACKEND,
    top_k: int = 5,
    model_id: str | None = None,
    dtype: str | None = None,
    max_new_tokens: int | None = None,
    max_side: int | None = DEFAULT_MAX_SIDE,
    verify: bool = False,
) -> dict:
    """Retrieve candidate frames from the unified index, then verify with the VLM."""
    rows = _retrieve_candidates(video_path, question, caption_backend, top_k)

    candidates: list[dict] = []
    for row in rows:
        answer = ask_at(
            video_path=video_path,
            question=question,
            timestamp=row["timestamp_sec"],
            backend=backend,
            model_id=model_id,
            dtype=dtype,
            max_new_tokens=max_new_tokens,
            max_side=max_side,
            verify=verify,
        )
        if "score" in row:
            answer["retrieval_score"] = row["score"]
        answer["caption"] = row.get("caption")
        candidates.append(answer)

    best = next(
        (item for item in candidates if item["parsed"] and not item["unclear"]),
        candidates[0] if candidates else None,
    )

    return {
        "mode": "search",
        "video": Path(video_path).name,
        "question": question,
        "caption_backend": caption_backend,
        "candidates": candidates,
        "best": best,
    }
