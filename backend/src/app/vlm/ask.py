"""Point queries and caption-search queries against a VLM backend."""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path

from PIL import Image

try:  # imported as a package (uvicorn app.app:app)
    from ..captioning import get_captioner
    from ..utils import format_ts, parse_timestamp, resize_max_side
    from .answer import parse_answer
    from .frames import get_frame_store
    from .prompts import point_prompt
except ImportError:  # run as a script (python src/app/ask.py)
    from captioning import get_captioner
    from utils import format_ts, parse_timestamp, resize_max_side
    from vlm.answer import parse_answer
    from vlm.frames import get_frame_store
    from vlm.prompts import point_prompt

BACKEND_DIR = Path(__file__).resolve().parents[3]
CAPTIONS_DIR = BACKEND_DIR / "data" / "captions"
DEFAULT_ASK_BACKEND = "smolvlm"
DEFAULT_CAPTION_BACKEND = "florence2"
DEFAULT_MAX_SIDE = 640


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
    captioner = get_captioner(backend, model_id, dtype)
    if not captioner.supports_ask:
        raise ValueError(
            f"backend {backend!r} does not support questions; "
            "choose smolvlm, qwen2vl, or moondream2"
        )

    prompt = point_prompt(timestamp_label, question)
    started = time.perf_counter()
    result = captioner.ask(image, prompt, max_new_tokens)
    latency_ms = (time.perf_counter() - started) * 1000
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
    path = Path(image_path)
    if not path.is_absolute():
        path = BACKEND_DIR / path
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


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from",
    "had", "has", "have", "he", "her", "his", "in", "is", "it", "its", "of",
    "on", "or", "she", "that", "the", "their", "them", "there", "they",
    "this", "to", "was", "were", "what", "when", "where", "which", "who",
    "with",
}


def _tokens(text: str) -> list[str]:
    return [
        token
        for token in _TOKEN_RE.findall(text.lower())
        if token not in _STOPWORDS
    ]


def bm25_scores(rows: list[dict], query: str) -> list[tuple[float, dict]]:
    docs = [_tokens(row.get("caption", "")) for row in rows]
    query_tokens = _tokens(query)
    if not docs or not query_tokens:
        return [(0.0, row) for row in rows]

    n = len(docs)
    avgdl = sum(len(doc) for doc in docs) / n
    if avgdl == 0:
        return [(0.0, row) for row in rows]

    df: dict[str, int] = {}
    for doc in docs:
        for token in set(doc):
            df[token] = df.get(token, 0) + 1

    k1, b = 1.5, 0.75
    scored: list[tuple[float, dict]] = []
    for row, doc in zip(rows, docs):
        length = len(doc)
        score = 0.0
        for token in query_tokens:
            freq = doc.count(token)
            if freq == 0:
                continue
            idf = math.log(1 + (n - df[token] + 0.5) / (df[token] + 0.5))
            score += idf * freq * (k1 + 1) / (
                freq + k1 * (1 - b + b * length / avgdl)
            )
        scored.append((score, row))

    scored.sort(key=lambda item: item[0], reverse=True)
    return scored


def bm25_rank(rows: list[dict], query: str, top_k: int = 5) -> list[dict]:
    scored = bm25_scores(rows, query)
    positive = [row for score, row in scored if score > 0]
    return (positive or [row for _, row in scored])[:top_k]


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
    """Retrieve candidate frames from captions, then verify each with the VLM."""
    rows = load_captions(video_path, caption_backend)
    scored = bm25_scores(rows, question)[:top_k]

    candidates: list[dict] = []
    for score, row in scored:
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
        answer["retrieval_score"] = round(score, 3)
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
