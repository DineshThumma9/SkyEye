"""Timestamp -> frame resolution with a disk cache and JSONL index."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2

BACKEND_DIR = Path(__file__).resolve().parents[3]
FRAMES_DIR = BACKEND_DIR / "data" / "frames"


@dataclass
class FrameRef:
    video: str
    frame_index: int
    timestamp_sec: float
    path: Path
    fps: float
    width: int
    height: int


class FrameStore:
    """Extract frames sequentially and cache them under data/frames/<video>/.

    Sequential decode is deliberate: `cap.set()` can land on a different
    keyframe, which changes what the model sees.
    """

    def __init__(self, video_path: str | Path, root: Path = FRAMES_DIR) -> None:
        self.video_path = Path(video_path)
        if not self.video_path.is_absolute():
            self.video_path = BACKEND_DIR / self.video_path
        if not self.video_path.exists():
            raise FileNotFoundError(f"video not found: {self.video_path}")

        self.root = root / self.video_path.stem
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "frames.jsonl"
        self._lock = threading.Lock()
        self._meta: dict | None = None

    def meta(self) -> dict:
        if self._meta is None:
            cap = cv2.VideoCapture(str(self.video_path))
            if not cap.isOpened():
                raise RuntimeError(f"could not open video: {self.video_path}")
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            self._meta = {
                "fps": fps,
                "width": width,
                "height": height,
                "frame_count": count,
            }
        return self._meta

    def resolve(self, timestamp_sec: float) -> FrameRef:
        meta = self.meta()
        fps = meta["fps"]
        index = max(0, int(round(timestamp_sec * fps)))
        if meta["frame_count"] > 0:
            index = min(index, meta["frame_count"] - 1)

        path = self.root / f"f{index:06d}.jpg"
        if not path.exists():
            with self._lock:
                if not path.exists():
                    self._extract(index, path)
                    self._append_index(index, path)

        return FrameRef(
            video=self.video_path.name,
            frame_index=index,
            timestamp_sec=round(index / fps, 3),
            path=path,
            fps=round(fps, 3),
            width=meta["width"],
            height=meta["height"],
        )

    def _extract(self, index: int, path: Path) -> None:
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise RuntimeError(f"could not open video: {self.video_path}")
        frame = None
        try:
            for _ in range(index + 1):
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(
                        f"video ended before frame {index}: {self.video_path}"
                    )
        finally:
            cap.release()

        if frame is None:
            raise RuntimeError(f"no frame decoded at index {index}")
        if not cv2.imwrite(
            str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]
        ):
            raise RuntimeError(f"could not write frame: {path}")

    def _append_index(self, index: int, path: Path) -> None:
        meta = self.meta()
        try:
            stored_path = str(path.relative_to(BACKEND_DIR))
        except ValueError:
            stored_path = str(path)
        row = {
            "video": self.video_path.name,
            "frame_index": index,
            "timestamp_sec": round(index / meta["fps"], 3),
            "path": stored_path,
            "fps": round(meta["fps"], 3),
            "width": meta["width"],
            "height": meta["height"],
        }
        with self.index_path.open("a", encoding="utf-8") as out:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


_STORES: dict[str, FrameStore] = {}
_STORES_LOCK = threading.Lock()


def get_frame_store(video_path: str | Path) -> FrameStore:
    path = Path(video_path)
    if not path.is_absolute():
        path = BACKEND_DIR / path
    key = str(path)
    with _STORES_LOCK:
        if key not in _STORES:
            _STORES[key] = FrameStore(path)
        return _STORES[key]
