from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import torch
from fastapi import FastAPI
from PIL import Image
from pydantic import BaseModel

try:  # imported as a package (uvicorn app.app:app)
    from .captioning import BACKENDS, available_backends, get_captioner
    from .utils import format_ts, resize_max_side
    from .vlm import ask_at, ask_image, ask_search
except ImportError:  # run as a script (python src/app/app.py)
    from captioning import BACKENDS, available_backends, get_captioner
    from utils import format_ts, resize_max_side
    from vlm import ask_at, ask_image, ask_search

BACKEND_DIR = Path(__file__).resolve().parents[2]
CAPTIONS_DIR = BACKEND_DIR / "data" / "captions"
DEFAULT_BACKEND = "florence2"
DEFAULT_ASK_BACKEND = "smolvlm"
ASK_BACKENDS = sorted(name for name, cls in BACKENDS.items() if cls.supports_ask)

app = FastAPI(title="Drone Security Analyst")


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
        _agent = create_agent(model=model)
    return _agent


def caption_video(
    video_path: str | Path,
    interval: float = 1.0,
    max_frames: int | None = None,
    backend: str = DEFAULT_BACKEND,
    model_id: str | None = None,
    task: str | None = None,
    max_new_tokens: int | None = None,
    dtype: str | None = None,
    max_side: int | None = None,
    output: str | Path | None = None,
) -> list[dict]:
    """Sample a video every `interval` seconds and caption each frame.

    Writes one JSONL row per sampled frame to
    data/captions/<video>_<backend>_captions.jsonl.
    """
    video_path = Path(video_path)
    if not video_path.is_absolute():
        video_path = BACKEND_DIR / video_path
    if not video_path.exists():
        raise FileNotFoundError(f"video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, round(fps * interval))

    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    captioner = get_captioner(backend, model_id, dtype)

    CAPTIONS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CAPTIONS_DIR / f"{video_path.stem}_{captioner.name}_captions.jsonl"
    if output is not None:
        out_path = Path(output)
        if not out_path.is_absolute():
            out_path = BACKEND_DIR / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    frame_index = 0
    sampled = 0
    started = time.perf_counter()

    print(
        f"video: {video_path.name} ({width}x{height}, {fps:.2f} fps), "
        f"backend={captioner.describe()}, task={task or 'default'}, "
        f"sampling every {interval}s -> {out_path}",
        flush=True,
    )

    try:
        with out_path.open("w", encoding="utf-8") as out:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                if frame_index % step == 0:
                    ts = frame_index / fps
                    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    image = resize_max_side(image, max_side)

                    t0 = time.perf_counter()
                    result = captioner.caption(image, task, max_new_tokens)
                    latency_ms = (time.perf_counter() - t0) * 1000

                    row = {
                        "video": video_path.name,
                        "frame_index": frame_index,
                        "timestamp_sec": round(ts, 3),
                        "timestamp": format_ts(ts),
                        "caption": result.caption,
                        "task": result.task,
                        "objects": result.objects,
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
                    sampled += 1
                    print(
                        f"[{sampled}] {row['timestamp']}  {row['caption']}  "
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


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
class CaptionRequest(BaseModel):
    video_path: str
    interval: float = 1.0
    max_frames: int | None = None
    backend: str = DEFAULT_BACKEND
    model_id: str | None = None
    task: str | None = None
    max_new_tokens: int | None = None
    dtype: str | None = None
    max_side: int | None = None


class AskRequest(BaseModel):
    video_path: str
    question: str
    timestamp: str | float | None = None
    backend: str = DEFAULT_ASK_BACKEND
    caption_backend: str = DEFAULT_BACKEND
    top_k: int = 5
    model_id: str | None = None
    dtype: str | None = None
    max_new_tokens: int | None = None
    max_side: int | None = 640
    verify: bool = False


class AskImageRequest(BaseModel):
    image_path: str
    question: str
    backend: str = DEFAULT_ASK_BACKEND
    model_id: str | None = None
    dtype: str | None = None
    max_new_tokens: int | None = None
    max_side: int | None = 640
    verify: bool = False


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "caption_backends": available_backends(),
        "ask_backends": ASK_BACKENDS,
    }


@app.post("/caption")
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
    )
    return {
        "count": len(rows),
        "output": str(
            CAPTIONS_DIR / f"{Path(req.video_path).stem}_{req.backend}_captions.jsonl"
        ),
        "captions": rows,
    }


@app.post("/ask")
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


@app.post("/ask-image")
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


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Caption a video with a swappable vision backend"
    )
    parser.add_argument("video", type=Path, nargs="?")
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument(
        "--backend",
        default=DEFAULT_BACKEND,
        choices=available_backends(),
        help="Captioning model family",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override the backend's default Hugging Face model id",
    )
    parser.add_argument(
        "--task",
        default=None,
        help=(
            "Florence-2 task token (e.g. <OD>, <OCR>) or a VLM prompt; "
            "Moondream uses short|normal|long"
        ),
    )
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument(
        "--dtype",
        default=None,
        choices=["float32", "float16", "bfloat16"],
        help="Override the backend's default precision",
    )
    parser.add_argument(
        "--max-side",
        type=int,
        default=None,
        help="Downscale frames so the longest side is at most this many pixels",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Override the JSONL output path (useful for benchmarks)",
    )
    parser.add_argument(
        "--list-backends",
        action="store_true",
        help="Show available backends and exit",
    )
    args = parser.parse_args()

    if args.list_backends:
        for name in available_backends():
            cls = BACKENDS[name]
            ask = "yes" if cls.supports_ask else "no"
            print(
                f"{name:12s} {cls.default_model}  "
                f"(dtype={cls.default_dtype}, ask={ask})"
            )
        return

    if args.video is None:
        parser.error("video is required unless --list-backends is used")

    caption_video(
        video_path=args.video,
        interval=args.interval,
        max_frames=args.max_frames,
        backend=args.backend,
        model_id=args.model,
        task=args.task,
        max_new_tokens=args.max_new_tokens,
        dtype=args.dtype,
        max_side=args.max_side,
        output=args.output,
    )


if __name__ == "__main__":
    main()
