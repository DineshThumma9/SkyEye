

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from .captioning import get_captioner
from .config import BACKEND_DIR, CAPTIONS_DIR, DEFAULT_BACKEND, settings
from .index import FrameRecord, get_embedder, get_image_embedder, get_index
from .telemetry import generate_telemetry, load_telemetry, pair_telemetry
from .utils import format_ts, resize_max_side, resolve_path
from .vlm import ask_image,ask_search,ask_at 



agent_prompt = ""




def summerize_events():
    pass



# ---------------------------------------------------------------------------
# LangChain agent (lazy: only initialised when an agent endpoint is used)
# ---------------------------------------------------------------------------
_agent = None


def get_agent():
    global _agent
    if _agent is None:
        from langchain.agents import create_agent
        from langchain.chat_models import init_chat_model

        model = init_chat_model()
        tools = [
            ask_image,
            ask_search,
            ask_at 
        ]
        _agent = create_agent(prompt = agent_prompt ,model=model,tools = tools)
    return _agent


def _motion_score(
    prev_gray: np.ndarray | None,
    frame_bgr: np.ndarray,
    width: int = 320,
) -> tuple[float, np.ndarray]:
    """Compute fraction of pixels that changed between downscaled blurred frames."""
    h, w = frame_bgr.shape[:2]
    if w > width:
        new_h = max(1, int(round(h * (width / w))))
        small = cv2.resize(frame_bgr, (width, new_h), interpolation=cv2.INTER_AREA)
    else:
        small = frame_bgr
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    if prev_gray is None or prev_gray.shape != gray.shape:
        return 0.0, gray
    diff = cv2.absdiff(prev_gray, gray)
    score = float(np.count_nonzero(diff > 25) / diff.size)
    return score, gray



def caption_video(
    video_path: str | Path,
    interval: float = settings.default_interval,
    max_frames: int | None = None,
    backend: str = DEFAULT_BACKEND,
    model_id: str | None = None,
    task: str | None = None,
    max_new_tokens: int | None = None,
    dtype: str | None = None,
    max_side: int | None = None,
    output: str | Path | None = None,
    motion_threshold: float | None = settings.default_motion_threshold,
    min_gap_sec: float = settings.default_min_gap_sec,
    motion_check_every: int = settings.default_motion_check_every,
    telemetry_path: str | Path | None = None,
    index: bool = True,
    embed: bool = True,
    embed_image: bool = True,
    index_backend: str = settings.default_index_backend,
    embedder_backend: str = settings.default_embedder_backend,
    embed_model: str | None = settings.default_embed_model,
    image_embedder_backend: str = settings.default_image_embedder_backend,
    image_embed_model: str | None = settings.default_image_embed_model,
) -> list[dict]:
    """Sample a video on interval OR motion, pair telemetry, caption, and index.

    Writes one JSONL row per sampled frame to
    data/captions/<video>_<backend>_captions.jsonl.
    """
    if interval <= 0:
        raise ValueError("interval must be > 0")

    video_path = resolve_path(video_path, BACKEND_DIR)
    if not video_path.exists():
        raise FileNotFoundError(f"video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = (frame_count / fps) if frame_count > 0 else 60.0

    if telemetry_path is not None:
        telemetry_points = load_telemetry(resolve_path(telemetry_path, BACKEND_DIR))
    else:
        telemetry_points = generate_telemetry(
            duration_sec=duration_sec, step_sec=min(1.0, interval)
        )

    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    captioner = get_captioner(backend, model_id, dtype)
    index_store = get_index(index_backend) if index else None
    embedder = get_embedder(embedder_backend, embed_model) if (index and embed) else None
    image_embedder = (
        get_image_embedder(image_embedder_backend, image_embed_model)
        if (index and embed_image)
        else None
    )
    embed_warned = False

    CAPTIONS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CAPTIONS_DIR / f"{video_path.stem}_{captioner.name}_captions.jsonl"
    if output is not None:
        out_path = resolve_path(output, BACKEND_DIR)
        out_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    frame_index = 0
    sampled = 0
    last_sampled_ts: float | None = None
    prev_gray: np.ndarray | None = None
    motion_score = 0.0
    check_step = max(1, motion_check_every)
    motion_enabled = motion_threshold is not None and motion_threshold > 0
    started = time.perf_counter()

    print(
        f"video: {video_path.name} ({width}x{height}, {fps:.2f} fps), "
        f"backend={captioner.describe()}, task={task or 'default'}, "
        f"interval={interval}s, motion_threshold={motion_threshold} -> {out_path}",
        flush=True,
    )

    try:
        with out_path.open("w", encoding="utf-8") as out:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                ts = frame_index / fps
                interval_due = (last_sampled_ts is None) or (
                    ts - last_sampled_ts >= interval
                )

                if motion_enabled and (frame_index % check_step == 0 or interval_due):
                    motion_score, prev_gray = _motion_score(prev_gray, frame)

                motion_due = (
                    motion_enabled
                    and last_sampled_ts is not None
                    and (ts - last_sampled_ts >= min_gap_sec)
                    and (motion_score >= motion_threshold)
                )

                if interval_due or motion_due:
                    trigger = "motion" if (motion_due and not interval_due) else "interval"
                    last_sampled_ts = ts
                    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    image = resize_max_side(image, max_side)

                    t0 = time.perf_counter()
                    result = captioner.caption(image, task, max_new_tokens)
                    latency_ms = (time.perf_counter() - t0) * 1000

                    tel = pair_telemetry(ts, telemetry_points)
                    tel_dict = tel.to_dict() if tel is not None else None
                    ts_str = format_ts(ts)

                    row = {
                        "video": video_path.name,
                        "frame_index": frame_index,
                        "timestamp_sec": round(ts, 3),
                        "timestamp": ts_str,
                        "trigger": trigger,
                        "motion_score": round(motion_score, 4),
                        "caption": result.caption,
                        "task": result.task,
                        "objects": result.objects,
                        "telemetry": tel_dict,
                        "latency_ms": round(latency_ms, 1),
                        "interval_sec": interval,
                        "fps": round(fps, 3),
                        "width": width,
                        "height": height,
                        "backend": result.backend,
                        "model": result.model,
                    }
                    rows.append(row)
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out.flush()

                    if index_store is not None:
                        record = FrameRecord(
                            video=video_path.name,
                            frame_index=frame_index,
                            timestamp_sec=round(ts, 3),
                            timestamp=ts_str,
                            caption=result.caption,
                            backend=result.backend,
                            model=result.model,
                            task=result.task,
                            trigger=trigger,
                            motion_score=round(motion_score, 4),
                            objects=result.objects,
                            telemetry=tel_dict,
                        )
                        if embedder is not None:
                            try:
                                vec = embedder.embed_one(record.index_text())
                                record.embedding = vec.tolist()
                                record.embed_model = embedder.model_id
                            except Exception as exc:
                                if not embed_warned:
                                    print(
                                        f"warning: embedding failed ({exc}); "
                                        "storing frame without vector",
                                        flush=True,
                                    )
                                    embed_warned = True
                        if image_embedder is not None:
                            try:
                                ivec = image_embedder.embed_image(image)
                                record.image_embedding = ivec.tolist()
                                record.image_embed_model = image_embedder.model_id
                            except Exception as exc:
                                if not embed_warned:
                                    print(
                                        f"warning: image embedding failed ({exc}); "
                                        "storing frame without image vector",
                                        flush=True,
                                    )
                                    embed_warned = True
                        index_store.upsert_frame(record)

                    sampled += 1
                    print(
                        f"[{sampled}] {row['timestamp']} [{trigger}] {row['caption']}  "
                        f"({latency_ms:.0f} ms)",
                        flush=True,
                    )

                    if max_frames and sampled >= max_frames:
                        break

                frame_index += 1
    finally:
        cap.release()

    elapsed = time.perf_counter() - started
    print(
        f"done: {sampled} captions in {elapsed:.1f}s "
        f"({elapsed / max(sampled, 1):.2f}s/frame) -> {out_path}",
        flush=True,
    )
    return rows

