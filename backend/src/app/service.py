"""Video captioning pipeline: sampling, captions, telemetry, and indexing."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from .captioning import get_captioner
from .captioning.detector import get_detector
from .config import BACKEND_DIR, CAPTIONS_DIR, DEFAULT_BACKEND, settings
from .events import AlertRuleEngine, extract_events, get_event_store
from .index import FrameRecord, get_embedder, get_image_embedder, get_index
from .telemetry import generate_telemetry, load_telemetry, pair_telemetry
from .utils import format_ts, resize_max_side, resolve_path


def _emit(
    emit: Callable[[str, dict[str, Any]], None] | None,
    kind: str,
    payload: dict[str, Any],
) -> None:
    """Best-effort progress event; a broken stream must not break captioning."""
    if emit is None:
        return
    try:
        emit(kind, payload)
    except Exception:
        pass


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



def _flush_index_batch(
    batch: list[tuple[FrameRecord, Image.Image]],
    index_store: Any,
    embedder: Any,
    image_embedder: Any,
    embed_warned: bool,
) -> bool:
    """Batch-embed text + images for `batch` and upsert in one DB call."""
    if not batch or index_store is None:
        return embed_warned
    records = [rec for rec, _ in batch]
    if embedder is not None:
        try:
            vecs = embedder.embed([rec.index_text() for rec in records])
            for rec, vec in zip(records, vecs):
                rec.embedding = vec.tolist()
                rec.embed_model = embedder.model_id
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
            ivecs = image_embedder.embed_images([img for _, img in batch])
            for rec, ivec in zip(records, ivecs):
                rec.image_embedding = ivec.tolist()
                rec.image_embed_model = image_embedder.model_id
        except Exception as exc:
            if not embed_warned:
                print(
                    f"warning: image embedding failed ({exc}); "
                    "storing frame without image vector",
                    flush=True,
                )
                embed_warned = True
    index_store.upsert_frames(records)
    batch.clear()
    return embed_warned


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
    detect: bool = settings.default_detect,
    detect_model: str | None = None,
    detect_conf: float = settings.default_detect_conf,
    batch_size: int = 32,
    emit: Callable[[str, dict[str, Any]], None] | None = None,
    cancel: threading.Event | None = None,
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
    estimated_total = max(1, int(duration_sec / interval))
    if max_frames:
        estimated_total = min(max_frames, estimated_total)
    _emit(
        emit,
        "status",
        {
            "stage": "opening",
            "message": f"Opened {video_path.name} — {duration_sec:.0f}s at {fps:.1f} fps",
            "detail": {
                "width": width,
                "height": height,
                "fps": round(fps, 2),
                "duration_sec": round(duration_sec, 1),
            },
        },
    )
    _emit(
        emit,
        "progress",
        {
            "sampled": 0,
            "estimated_total": estimated_total,
            "percent": 0,
            "elapsed_sec": 0,
            "eta_sec": None,
            "last_latency_ms": None,
        },
    )

    if telemetry_path is not None:
        telemetry_points = load_telemetry(resolve_path(telemetry_path, BACKEND_DIR))
        if not telemetry_points:
            _emit(
                emit,
                "status",
                {
                    "stage": "telemetry",
                    "message": "Telemetry file is empty — frames will have no GPS/zone data",
                    "detail": {"point_count": 0},
                },
            )
        else:
            min_ts = telemetry_points[0].timestamp_sec
            max_ts = telemetry_points[-1].timestamp_sec
            if max_ts < duration_sec - 2.0 or min_ts > 2.0:
                _emit(
                    emit,
                    "status",
                    {
                        "stage": "telemetry",
                        "message": (
                            f"Telemetry covers {min_ts:.1f}s–{max_ts:.1f}s for a {duration_sec:.1f}s video; "
                            "out-of-range frames will clamp to nearest point"
                        ),
                        "detail": {
                            "point_count": len(telemetry_points),
                            "min_ts": min_ts,
                            "max_ts": max_ts,
                            "duration_sec": round(duration_sec, 1),
                        },
                    },
                )
    else:
        telemetry_points = generate_telemetry(
            duration_sec=duration_sec, step_sec=min(1.0, interval)
        )

    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    _emit(
        emit,
        "status",
        {
            "stage": "loading_model",
            "message": f"Loading {backend} weights — first run may download model files",
            "detail": {"backend": backend, "model_id": model_id},
        },
    )
    captioner = get_captioner(backend, model_id, dtype)
    detector = (
        get_detector(
            model_id=detect_model or settings.default_detect_model,
            conf=detect_conf,
        )
        if detect
        else None
    )
    index_store = get_index(index_backend) if index else None
    event_store = get_event_store()
    rule_engine = AlertRuleEngine()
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
    pending_index: list[tuple[FrameRecord, Image.Image]] = []
    index_batch_size = max(1, batch_size)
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
    _emit(
        emit,
        "status",
        {
            "stage": "captioning",
            "message": f"Captioning frames at {interval:g}s intervals with {captioner.name}",
            "detail": {
                "backend": captioner.name,
                "indexing": index_store is not None,
                "motion_threshold": motion_threshold,
            },
        },
    )

    try:
        with out_path.open("w", encoding="utf-8") as out:
            while True:
                if cancel is not None and cancel.is_set():
                    _emit(
                        emit,
                        "status",
                        {
                            "stage": "cancelled",
                            "message": "Cancelled — stopping between frames",
                            "detail": {"sampled": sampled},
                        },
                    )
                    break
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
                    objects = list(result.objects)
                    if detector is not None:
                        objects.extend(detector.detect(image))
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
                        "objects": objects,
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
                            objects=objects,
                            telemetry=tel_dict,
                        )
                        pending_index.append((record, image))
                        if len(pending_index) >= index_batch_size:
                            embed_warned = _flush_index_batch(
                                pending_index,
                                index_store,
                                embedder,
                                image_embedder,
                                embed_warned,
                            )

                    frame_events = extract_events(row)
                    frame_alerts = rule_engine.evaluate(row, frame_events)
                    if frame_events:
                        event_store.record_events(frame_events)
                    if frame_alerts:
                        event_store.record_alerts(frame_alerts)
                        for alert in frame_alerts:
                            print(f"ALERT [{alert['severity']}]: {alert['message']}", flush=True)
                            _emit(emit, "alert", alert)

                    sampled += 1
                    print(
                        f"[{sampled}] {row['timestamp']} [{trigger}] {row['caption']}  "
                        f"({latency_ms:.0f} ms)",
                        flush=True,
                    )
                    _emit(
                        emit,
                        "frame",
                        {
                            "video": row["video"],
                            "frame_index": row["frame_index"],
                            "timestamp_sec": row["timestamp_sec"],
                            "timestamp": row["timestamp"],
                            "caption": row["caption"],
                            "objects": row["objects"],
                            "telemetry": tel_dict,
                            "trigger": trigger,
                            "model": result.model,
                            "backend": result.backend,
                            "latency_ms": round(latency_ms, 1),
                        },
                    )
                    elapsed_now = time.perf_counter() - started
                    _emit(
                        emit,
                        "progress",
                        {
                            "sampled": sampled,
                            "estimated_total": estimated_total,
                            "percent": min(99, round((sampled / estimated_total) * 100)),
                            "elapsed_sec": round(elapsed_now, 1),
                            "eta_sec": round(
                                max(0, (estimated_total - sampled) * elapsed_now / sampled), 1
                            ),
                            "last_latency_ms": round(latency_ms, 1),
                        },
                    )

                    if max_frames and sampled >= max_frames:
                        break

                frame_index += 1
    finally:
        embed_warned = _flush_index_batch(
            pending_index,
            index_store,
            embedder,
            image_embedder,
            embed_warned,
        )
        cap.release()

    elapsed = time.perf_counter() - started
    print(
        f"done: {sampled} captions in {elapsed:.1f}s "
        f"({elapsed / max(sampled, 1):.2f}s/frame) -> {out_path}",
        flush=True,
    )
    if cancel is not None and cancel.is_set():
        return rows
    _emit(
        emit,
        "progress",
        {
            "sampled": sampled,
            "estimated_total": estimated_total,
            "percent": 100,
            "elapsed_sec": round(elapsed, 1),
            "eta_sec": 0,
            "last_latency_ms": None,
        },
    )
    _emit(
        emit,
        "status",
        {
            "stage": "done",
            "message": f"Done — {sampled} frames captioned in {elapsed:.1f}s",
            "detail": {
                "count": sampled,
                "elapsed_sec": round(elapsed, 1),
                "output": str(out_path),
            },
        },
    )
    return rows

