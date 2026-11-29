"""Abstract frame-index interface so storage/vector backends stay swappable."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class FrameRecord:
    """Unified indexed frame record (frame + telemetry + objects + caption)."""

    video: str
    frame_index: int
    timestamp_sec: float
    timestamp: str
    caption: str
    backend: str
    model: str
    frame_path: str | None = None
    task: str | None = None
    trigger: str = "interval"
    motion_score: float = 0.0
    objects: list[dict[str, Any]] = field(default_factory=list)
    telemetry: dict[str, Any] | None = None
    embedding: list[float] | None = None
    embed_model: str | None = None

    def index_text(self) -> str:
        """Build the canonical text representation used for semantic embedding."""
        parts = [f"[{self.timestamp}]", f"video={self.video}"]
        if self.telemetry and self.telemetry.get("zone"):
            parts.append(f"zone={self.telemetry['zone']}")
        labels = [
            str(obj.get("label", "")).strip()
            for obj in self.objects
            if obj.get("label")
        ]
        if labels:
            parts.append(f"objects={', '.join(dict.fromkeys(labels))}")
        parts.append(self.caption)
        return " | ".join(parts)

    def to_dict(self, include_embedding: bool = False) -> dict[str, Any]:
        data = asdict(self)
        if not include_embedding:
            data.pop("embedding", None)
        return data


class FrameIndex(ABC):
    """Storage + query abstraction (SQLite, pgvector, LanceDB, etc.)."""

    name: str = "base"

    @abstractmethod
    def upsert_frame(self, record: FrameRecord) -> None:
        """Insert or update a single indexed frame."""

    def upsert_frames(self, records: list[FrameRecord]) -> int:
        for record in records:
            self.upsert_frame(record)
        return len(records)

    @abstractmethod
    def query_time(
        self,
        start_sec: float | None = None,
        end_sec: float | None = None,
        video: str | None = None,
        zone: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Query frames by time range, video, or zone."""

    @abstractmethod
    def query_object(
        self,
        label: str,
        video: str | None = None,
        start_sec: float | None = None,
        end_sec: float | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Query frames containing a detected object label (or caption term)."""

    @abstractmethod
    def query_semantic(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        video: str | None = None,
        start_sec: float | None = None,
        end_sec: float | None = None,
        zone: str | None = None,
        object_label: str | None = None,
    ) -> list[dict[str, Any]]:
        """Rank frames by vector similarity with optional structured pre-filters."""

    @abstractmethod
    def count(self, video: str | None = None) -> int:
        """Return total indexed frames (optionally filtered by video)."""

    def close(self) -> None:
        """Release any open connections."""
