"""LanceDB implementation of FrameIndex.

Columnar embedded store (like SQLite, no server) with:
- Native Arrow timestamp/range filtering
- Built-in full-text search (FTS) via Lance FTS index
- Native vector similarity (ANN via IVF-PQ / HNSW at scale)
- Two vector columns: text_vec + image_vec (same 768-dim space)

Usage::

    from app.index import get_index
    idx = get_index("lancedb", db_path="data/lance_index")
    idx.upsert_frame(record)
    idx.query_hybrid("person near fence", query_embedding=[...])
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import numpy as np

from .base import FrameIndex, FrameRecord
from ..config import DEFAULT_DB_PATH

# Default LanceDB dir alongside the SQLite .db file
_DEFAULT_LANCE_DIR = DEFAULT_DB_PATH.parent / "lance_index"

# Lazy imports so lancedb is optional at import time
# (import errors surface only when LanceDBFrameIndex is actually instantiated)


def _to_dict(row: dict[str, Any]) -> dict[str, Any]:
    """Normalise a Lance row dict to match SQLiteFrameIndex output shape."""
    telemetry = json.loads(row["telemetry_json"]) if row.get("telemetry_json") else None
    objects = json.loads(row["objects_json"]) if row.get("objects_json") else []
    return {
        "id": row.get("frame_id"),
        "video": row.get("video"),
        "frame_index": row.get("frame_index"),
        "timestamp_sec": row.get("timestamp_sec"),
        "timestamp": row.get("timestamp"),
        "frame_path": row.get("frame_path"),
        "caption": row.get("caption"),
        "backend": row.get("backend"),
        "model": row.get("model"),
        "task": row.get("task"),
        "trigger": row.get("trigger", "interval"),
        "motion_score": row.get("motion_score", 0.0),
        "telemetry": telemetry,
        "objects": objects,
        "embed_model": row.get("embed_model"),
        "image_embed_model": row.get("image_embed_model"),
        "zone": row.get("zone"),
    }


def _vec_or_none(vec: list[float] | None, dim: int = 768) -> list[float]:
    """Return a L2-normalised float list, or a zero vector sentinel (LanceDB
    requires a fixed-width vector column; NULLs are stored as zeros)."""
    if vec is None or len(vec) == 0:
        return [0.0] * dim
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0:
        arr = arr / norm
    return arr.tolist()


def _is_zero(vec: list[float]) -> bool:
    return all(v == 0.0 for v in vec[:5])


class LanceDBFrameIndex(FrameIndex):
    """LanceDB-backed frame index (embedded, columnar, timestamp-native).

    Parameters
    ----------
    db_path:
        Directory where Lance files are stored (created automatically).
        Defaults to ``data/lance_index/`` next to the SQLite ``index.db``.
    vec_dim:
        Embedding dimensionality. Must match the model you use (default 768
        for ``embeddinggemma-2:740m``).
    """

    name = "lancedb"

    def __init__(
        self,
        db_path: str | Path = _DEFAULT_LANCE_DIR,
        vec_dim: int = 768,
    ) -> None:
        try:
            import lancedb  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "lancedb is not installed. Run: uv add lancedb"
            ) from exc

        import lancedb
        import pyarrow as pa

        self._dim = vec_dim
        self._lock = threading.Lock()
        self._db_path = Path(db_path)
        self._db_path.mkdir(parents=True, exist_ok=True)

        self._db = lancedb.connect(str(self._db_path))

        # Schema — two fixed-width vector columns side-by-side with metadata
        self._schema = pa.schema(
            [
                pa.field("frame_id", pa.int64()),          # surrogate PK
                pa.field("video", pa.utf8()),
                pa.field("frame_index", pa.int64()),
                pa.field("timestamp_sec", pa.float64()),
                pa.field("timestamp", pa.utf8()),
                pa.field("frame_path", pa.utf8()),
                pa.field("caption", pa.utf8()),
                pa.field("backend", pa.utf8()),
                pa.field("model", pa.utf8()),
                pa.field("task", pa.utf8()),
                pa.field("trigger", pa.utf8()),
                pa.field("motion_score", pa.float64()),
                pa.field("zone", pa.utf8()),
                pa.field("lat", pa.float64()),
                pa.field("lon", pa.float64()),
                pa.field("altitude", pa.float64()),
                pa.field("telemetry_json", pa.utf8()),
                pa.field("objects_json", pa.utf8()),
                pa.field("embed_model", pa.utf8()),
                pa.field("image_embed_model", pa.utf8()),
                pa.field("text_vec", pa.list_(pa.float32(), vec_dim)),
                pa.field("image_vec", pa.list_(pa.float32(), vec_dim)),
                # text for FTS
                pa.field("fts_text", pa.utf8()),
            ]
        )

        # Open or create the frames table
        if "frames" in self._db.table_names():
            self._tbl = self._db.open_table("frames")
        else:
            # Create with an empty first batch so schema is recorded
            import pyarrow as pa
            empty = pa.table(
                {field.name: pa.array([], type=field.type) for field in self._schema},
                schema=self._schema,
            )
            self._tbl = self._db.create_table("frames", data=empty, schema=self._schema)

        self._fts_dirty = False   # tracks whether FTS index needs refresh

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def _to_row(self, record: FrameRecord) -> dict[str, Any]:
        tel = record.telemetry or {}
        text_vec = _vec_or_none(record.embedding, self._dim)
        image_vec = _vec_or_none(record.image_embedding, self._dim)
        fts_text = " ".join(
            filter(None, [
                record.caption,
                tel.get("zone", ""),
                " ".join(
                    str(o.get("label", "")).strip()
                    for o in record.objects
                    if o.get("label")
                ),
            ])
        )
        return {
            "frame_id": record.frame_index,
            "video": record.video,
            "frame_index": record.frame_index,
            "timestamp_sec": record.timestamp_sec,
            "timestamp": record.timestamp,
            "frame_path": record.frame_path or "",
            "caption": record.caption,
            "backend": record.backend,
            "model": record.model,
            "task": record.task or "",
            "trigger": record.trigger,
            "motion_score": float(record.motion_score),
            "zone": tel.get("zone") or "",
            "lat": tel.get("lat") or 0.0,
            "lon": tel.get("lon") or 0.0,
            "altitude": tel.get("altitude") or 0.0,
            "telemetry_json": json.dumps(tel) if record.telemetry is not None else "",
            "objects_json": json.dumps(record.objects),
            "embed_model": record.embed_model or "",
            "image_embed_model": record.image_embed_model or "",
            "text_vec": text_vec,
            "image_vec": image_vec,
            "fts_text": fts_text,
        }

    def upsert_frame(self, record: FrameRecord) -> None:
        self.upsert_frames([record])

    def upsert_frames(self, records: list[FrameRecord]) -> int:
        if not records:
            return 0
        rows = [self._to_row(record) for record in records]
        by_video: dict[str, list[int]] = {}
        for record in records:
            by_video.setdefault(record.video, []).append(int(record.frame_index))

        with self._lock:
            for video, indices in by_video.items():
                safe_video = video.replace("'", "''")
                idx_list = ", ".join(str(idx) for idx in indices)
                self._tbl.delete(
                    f"video = '{safe_video}' AND frame_index IN ({idx_list})"
                )
            self._tbl.add(rows)
            self._fts_dirty = True
        return len(rows)

    # ------------------------------------------------------------------
    # FTS index management (lazy rebuild)
    # ------------------------------------------------------------------

    def _ensure_fts_index(self) -> None:
        """Create or refresh the FTS index on fts_text if rows changed."""
        with self._lock:
            if not self._fts_dirty:
                return
            try:
                self._tbl.create_fts_index("fts_text", replace=True)
            except Exception:
                pass
            self._fts_dirty = False

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    def _apply_filters(
        self,
        video: str | None,
        start_sec: float | None,
        end_sec: float | None,
        zone: str | None,
    ) -> str | None:
        """Build a Lance SQL predicate string."""
        clauses: list[str] = []
        if video:
            safe = video.replace("'", "''")
            clauses.append(f"video = '{safe}'")
        if start_sec is not None:
            clauses.append(f"timestamp_sec >= {float(start_sec)}")
        if end_sec is not None:
            clauses.append(f"timestamp_sec <= {float(end_sec)}")
        if zone:
            safe_z = zone.replace("'", "''")
            clauses.append(f"lower(zone) = lower('{safe_z}')")
        return " AND ".join(clauses) if clauses else None

    # ------------------------------------------------------------------
    # FrameIndex ABC implementation
    # ------------------------------------------------------------------

    def query_time(
        self,
        start_sec: float | None = None,
        end_sec: float | None = None,
        video: str | None = None,
        zone: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        pred = self._apply_filters(video, start_sec, end_sec, zone)
        with self._lock:
            q = self._tbl.search().limit(limit)
            if pred:
                q = q.where(pred, prefilter=True)
            rows = q.to_list()
        rows.sort(key=lambda r: (r.get("video", ""), r.get("timestamp_sec", 0.0)))
        return [_to_dict(r) for r in rows]

    def query_object(
        self,
        label: str,
        video: str | None = None,
        start_sec: float | None = None,
        end_sec: float | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        clauses = []
        pred = self._apply_filters(video, start_sec, end_sec, None)
        if pred:
            clauses.append(pred)
        # object label: search caption + objects_json (plain LIKE)
        safe_lbl = label.replace("'", "''").lower()
        clauses.append(
            f"(lower(caption) LIKE '%{safe_lbl}%' OR lower(objects_json) LIKE '%{safe_lbl}%')"
        )
        full_pred = " AND ".join(clauses)
        with self._lock:
            rows = (
                self._tbl.search()
                .where(full_pred, prefilter=True)
                .limit(limit)
                .to_list()
            )
        rows.sort(key=lambda r: (r.get("video", ""), r.get("timestamp_sec", 0.0)))
        return [_to_dict(r) for r in rows]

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
        if modality not in {"text", "image"}:
            raise ValueError(f"unknown modality {modality!r}; use 'text' or 'image'")

        vec_col = "text_vec" if modality == "text" else "image_vec"
        q_vec = np.asarray(query_embedding, dtype=np.float32)
        norm = float(np.linalg.norm(q_vec))
        if norm > 0:
            q_vec = q_vec / norm

        pred = self._apply_filters(video, start_sec, end_sec, zone)
        if object_label:
            safe_lbl = object_label.replace("'", "''").lower()
            obj_pred = (
                f"(lower(caption) LIKE '%{safe_lbl}%' OR lower(objects_json) LIKE '%{safe_lbl}%')"
            )
            pred = f"{pred} AND {obj_pred}" if pred else obj_pred

        with self._lock:
            q = self._tbl.search(q_vec.tolist(), vector_column_name=vec_col).limit(top_k * 3)
            if pred:
                q = q.where(pred, prefilter=True)
            rows = q.to_list()

        # Recompute cosine scores using numpy (Lance distance is L2 by default)
        results: list[dict[str, Any]] = []
        for r in rows:
            rv = r.get(vec_col) or []
            if not rv or _is_zero(rv):
                continue
            rv_arr = np.asarray(rv, dtype=np.float32)
            score = float(q_vec @ rv_arr)
            item = _to_dict(r)
            item["score"] = round(score, 4)
            results.append(item)

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

    def query_fts(
        self,
        query: str,
        top_k: int = 5,
        video: str | None = None,
        start_sec: float | None = None,
        end_sec: float | None = None,
        zone: str | None = None,
    ) -> list[dict[str, Any]]:
        self._ensure_fts_index()
        pred = self._apply_filters(video, start_sec, end_sec, zone)

        with self._lock:
            try:
                q = self._tbl.search(query, query_type="fts").limit(top_k)
                if pred:
                    q = q.where(pred, prefilter=True)
                rows = q.to_list()
            except Exception:
                # FTS index not ready or no results — fall back to LIKE scan
                # NOTE: outer `with self._lock` already holds; no re-acquire here.
                safe_q = query.replace("'", "''").lower()
                clauses = [f"lower(fts_text) LIKE '%{safe_q}%'"]
                if pred:
                    clauses.insert(0, pred)
                rows = (
                    self._tbl.search()
                    .where(" AND ".join(clauses), prefilter=True)
                    .limit(top_k)
                    .to_list()
                )

        results: list[dict[str, Any]] = []
        for i, r in enumerate(rows):
            item = _to_dict(r)
            # Approximate BM25-like score descending by rank position
            item["bm25_score"] = round(1.0 / (1.0 + i), 4)
            results.append(item)
        return results

    def count(self, video: str | None = None) -> int:
        with self._lock:
            if video:
                safe = video.replace("'", "''")
                return len(
                    self._tbl.search()
                    .where(f"video = '{safe}'", prefilter=True)
                    .limit(10_000)
                    .to_list()
                )
            return self._tbl.count_rows()

    def video_counts(self) -> dict[str, int]:
        with self._lock:
            total = self._tbl.count_rows()
            if not total:
                return {}
            rows = self._tbl.search().limit(total).to_list()
        counts: dict[str, int] = {}
        for row in rows:
            video = row.get("video")
            if video:
                counts[video] = counts.get(video, 0) + 1
        return dict(sorted(counts.items()))

    def close(self) -> None:
        # LanceDB connections are file-based; nothing to explicitly close
        pass
