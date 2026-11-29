"""Optional YOLOv8 object detection via ultralytics."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from PIL import Image

from ..config import BACKEND_DIR

_DETECTORS: dict[str, "YoloDetector"] = {}
_LOCK = threading.Lock()


class YoloDetector:
    """Lazy-loaded ultralytics YOLO detector."""

    def __init__(self, model_id: str = "yolov8n.pt", conf: float = 0.35) -> None:
        self.model_id = model_id
        self.conf = conf
        self._model: Any = None
        self._load_lock = threading.Lock()

    def load(self) -> None:
        with self._load_lock:
            if self._model is not None:
                return
            from ultralytics import YOLO

            candidate = Path(self.model_id)
            if not candidate.is_file() and (BACKEND_DIR / candidate).is_file():
                resolved = str(BACKEND_DIR / candidate)
            else:
                resolved = self.model_id
            self._model = YOLO(resolved)

    def detect(self, image: Image.Image) -> list[dict[str, Any]]:
        """Run object detection on a PIL RGB image."""
        if self._model is None:
            self.load()
        results = self._model.predict(image, conf=self.conf, verbose=False)
        if not results:
            return []
        res = results[0]
        names = res.names or {}
        boxes = res.boxes
        if boxes is None:
            return []

        detections: list[dict[str, Any]] = []
        for box in boxes:
            cls_id = int(box.cls[0])
            label = str(names.get(cls_id, cls_id))
            confidence = round(float(box.conf[0]), 3)
            bbox = [round(float(v), 1) for v in box.xyxy[0].tolist()]
            detections.append(
                {
                    "label": label,
                    "confidence": confidence,
                    "bbox": bbox,
                }
            )
        return detections


def get_detector(model_id: str = "yolov8n.pt", conf: float = 0.35) -> YoloDetector:
    """Return a cached YoloDetector for the given model id and confidence."""
    key = f"{model_id}:{conf}"
    with _LOCK:
        if key not in _DETECTORS:
            _DETECTORS[key] = YoloDetector(model_id=model_id, conf=conf)
        return _DETECTORS[key]
