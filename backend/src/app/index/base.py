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
    image_embedding: list[float] | None = None
    image_embed_model: str | None = None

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
            data.pop("image_embedding", None)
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
        modality: str = "text",
    ) -> list[dict[str, Any]]:
        """Rank frames by vector similarity (`text` or `image` embedding)."""

    @abstractmethod
    def query_fts(
        self,
        query: str,
        top_k: int = 5,
        video: str | None = None,
        start_sec: float | None = None,
        end_sec: float | None = None,
        zone: str | None = None,
    ) -> list[dict[str, Any]]:
        """Rank frames by full-text lexical BM25."""

    def query_hybrid(
        self,
        query: str,
        query_embedding: list[float] | None = None,
        top_k: int = 5,
        video: str | None = None,
        start_sec: float | None = None,
        end_sec: float | None = None,
        zone: str | None = None,
        object_label: str | None = None,
        modality: str = "text",
    ) -> list[dict[str, Any]]:
        """Combine FTS5 BM25 + semantic similarity using Reciprocal Rank Fusion."""
        fts_rows = self.query_fts(
            query=query,
            top_k=max(top_k * 3, 15),
            video=video,
            start_sec=start_sec,
            end_sec=end_sec,
            zone=zone,
        )
        if object_label:
            lbl = object_label.lower()
            fts_rows = [
                r for r in fts_rows
                if lbl in (r.get("caption") or "").lower()
                or any(
                    lbl in str(o.get("label", "")).lower()
                    for o in (r.get("objects") or [])
                )
            ]
        vec_rows = (
            self.query_semantic(
                query_embedding=query_embedding,
                top_k=max(top_k * 3, 15),
                video=video,
                start_sec=start_sec,
                end_sec=end_sec,
                zone=zone,
                object_label=object_label,
                modality=modality,
            )
            if query_embedding
            else []
        )

        rrf_k = 60.0
        scores: dict[tuple[str, int], float] = {}
        by_id: dict[tuple[str, int], dict[str, Any]] = {}
        for rank, row in enumerate(fts_rows):
            fid = (str(row["video"]), int(row["frame_index"]))
            by_id[fid] = row
            scores[fid] = scores.get(fid, 0.0) + 1.0 / (rrf_k + rank + 1)
        for rank, row in enumerate(vec_rows):
            fid = (str(row["video"]), int(row["frame_index"]))
            by_id.setdefault(fid, row)
            if "score" in row:
                by_id[fid]["vector_score"] = row["score"]
            scores[fid] = scores.get(fid, 0.0) + 1.0 / (rrf_k + rank + 1)

        ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
        results: list[dict[str, Any]] = []
        for fid, rrf_score in ordered:
            item = dict(by_id[fid])
            item["score"] = round(rrf_score, 4)
            results.append(item)
        return results

    @abstractmethod
    def count(self, video: str | None = None) -> int:
        """Return total indexed frames (optionally filtered by video)."""

    @abstractmethod
    def video_counts(self) -> dict[str, int]:
        """Return ``{video_name: indexed_frame_count}`` for all indexed videos.

        Implemented as an aggregation (e.g. ``GROUP BY video``) rather than a
        capped row scan, so counts stay correct as the index grows past any
        fixed query limit.
        """

    def close(self) -> None:
        """Release any open connections."""
