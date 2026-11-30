"""SQLite + NumPy implementation of FrameIndex."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any

import numpy as np

from .base import FrameIndex, FrameRecord

from ..config import DEFAULT_DB_PATH


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    telemetry = json.loads(row["telemetry_json"]) if row["telemetry_json"] else None
    objects = json.loads(row["objects_json"]) if row["objects_json"] else []
    return {
        "id": row["id"],
        "video": row["video"],
        "frame_index": row["frame_index"],
        "timestamp_sec": row["timestamp_sec"],
        "timestamp": row["timestamp"],
        "frame_path": row["frame_path"],
        "caption": row["caption"],
        "backend": row["backend"],
        "model": row["model"],
        "task": row["task"],
        "trigger": row["trigger"],
        "motion_score": row["motion_score"],
        "telemetry": telemetry,
        "objects": objects,
        "embed_model": row["embed_model"],
        "image_embed_model": row["image_embed_model"],
    }


def _serialize_vec(vec: list[float] | None) -> tuple[bytes | None, int | None]:
    if vec is None or len(vec) == 0:
        return None, None
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0:
        arr = arr / norm
    return arr.tobytes(), int(arr.size)


def _build_where(
    video: str | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
    zone: str | None = None,
    object_label: str | None = None,
    vector_col: str | None = None,
) -> tuple[str, list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if video:
        clauses.append("f.video = ?")
        params.append(video)
    if start_sec is not None:
        clauses.append("f.timestamp_sec >= ?")
        params.append(float(start_sec))
    if end_sec is not None:
        clauses.append("f.timestamp_sec <= ?")
        params.append(float(end_sec))
    if zone:
        clauses.append("LOWER(f.zone) = LOWER(?)")
        params.append(zone)
    if object_label:
        clauses.append(
            "(EXISTS (SELECT 1 FROM frame_objects fo "
            "WHERE fo.frame_id = f.id AND LOWER(fo.label) LIKE LOWER(?)) "
            "OR LOWER(f.caption) LIKE LOWER(?))"
        )
        like = f"%{object_label}%"
        params.extend([like, like])
    if vector_col:
        clauses.append(f"f.{vector_col} IS NOT NULL")

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    return where, params


class SQLiteFrameIndex(FrameIndex):
    """Single-file SQLite + NumPy frame & semantic index."""

    name = "sqlite"

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.execute("PRAGMA foreign_keys = ON;")
            if str(self.db_path) != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS frames (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    video TEXT NOT NULL,
                    frame_index INTEGER NOT NULL,
                    timestamp_sec REAL NOT NULL,
                    timestamp TEXT NOT NULL,
                    frame_path TEXT,
                    caption TEXT NOT NULL,
                    backend TEXT NOT NULL,
                    model TEXT NOT NULL,
                    task TEXT,
                    trigger TEXT NOT NULL DEFAULT 'interval',
                    motion_score REAL NOT NULL DEFAULT 0.0,
                    lat REAL,
                    lon REAL,
                    altitude REAL,
                    zone TEXT,
                    telemetry_json TEXT,
                    objects_json TEXT,
                    embedding BLOB,
                    embed_dim INTEGER,
                    embed_model TEXT,
                    image_embedding BLOB,
                    image_embed_dim INTEGER,
                    image_embed_model TEXT,
                    UNIQUE(video, frame_index)
                );

                CREATE INDEX IF NOT EXISTS idx_frames_video_ts
                    ON frames(video, timestamp_sec);
                CREATE INDEX IF NOT EXISTS idx_frames_zone
                    ON frames(zone);

                CREATE TABLE IF NOT EXISTS frame_objects (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    frame_id INTEGER NOT NULL REFERENCES frames(id) ON DELETE CASCADE,
                    label TEXT NOT NULL,
                    bbox_json TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_frame_objects_label
                    ON frame_objects(label);

                CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts USING fts5(
                    frame_id UNINDEXED,
                    caption,
                    zone,
                    objects_text
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS frames_rtree USING rtree(
                    frame_id,
                    min_lon, max_lon,
                    min_lat, max_lat
                );
                """
            )
            existing = {
                r["name"]
                for r in self._conn.execute("PRAGMA table_info(frames)").fetchall()
            }
            for col, col_type in (
                ("image_embedding", "BLOB"),
                ("image_embed_dim", "INTEGER"),
                ("image_embed_model", "TEXT"),
            ):
                if col not in existing:
                    self._conn.execute(
                        f"ALTER TABLE frames ADD COLUMN {col} {col_type}"
                    )

            # Backfill FTS5 if upgrading an existing index.db
            fts_count = self._conn.execute("SELECT COUNT(*) AS n FROM frames_fts").fetchone()["n"]
            if fts_count == 0:
                rows = self._conn.execute(
                    "SELECT id, caption, zone, objects_json FROM frames"
                ).fetchall()
                for row in rows:
                    objs = json.loads(row["objects_json"]) if row["objects_json"] else []
                    obj_text = ", ".join(
                        str(o.get("label", "")).strip() for o in objs if o.get("label")
                    )
                    self._conn.execute(
                        "INSERT INTO frames_fts (frame_id, caption, zone, objects_text) VALUES (?, ?, ?, ?)",
                        (row["id"], row["caption"], row["zone"] or "", obj_text),
                    )

            # Backfill R*Tree if upgrading an existing index.db
            rtree_count = self._conn.execute("SELECT COUNT(*) AS n FROM frames_rtree").fetchone()["n"]
            if rtree_count == 0:
                geo_rows = self._conn.execute(
                    "SELECT id, lat, lon FROM frames WHERE lat IS NOT NULL AND lon IS NOT NULL"
                ).fetchall()
                for row in geo_rows:
                    lat_v, lon_v = float(row["lat"]), float(row["lon"])
                    self._conn.execute(
                        "INSERT INTO frames_rtree (frame_id, min_lon, max_lon, min_lat, max_lat) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (row["id"], lon_v, lon_v, lat_v, lat_v),
                    )

    def upsert_frame(self, record: FrameRecord) -> None:
        with self._lock, self._conn:
            self._upsert_one_unlocked(record)

    def upsert_frames(self, records: list[FrameRecord]) -> int:
        if not records:
            return 0
        with self._lock, self._conn:
            for record in records:
                self._upsert_one_unlocked(record)
        return len(records)

    def _upsert_one_unlocked(self, record: FrameRecord) -> None:
        tel = record.telemetry or {}
        emb_blob, emb_dim = _serialize_vec(record.embedding)
        img_blob, img_dim = _serialize_vec(record.image_embedding)

        self._conn.execute(
                """
                INSERT INTO frames (
                    video, frame_index, timestamp_sec, timestamp, frame_path,
                    caption, backend, model, task, trigger, motion_score,
                    lat, lon, altitude, zone, telemetry_json, objects_json,
                    embedding, embed_dim, embed_model,
                    image_embedding, image_embed_dim, image_embed_model
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(video, frame_index) DO UPDATE SET
                    timestamp_sec = excluded.timestamp_sec,
                    timestamp = excluded.timestamp,
                    frame_path = excluded.frame_path,
                    caption = excluded.caption,
                    backend = excluded.backend,
                    model = excluded.model,
                    task = excluded.task,
                    trigger = excluded.trigger,
                    motion_score = excluded.motion_score,
                    lat = excluded.lat,
                    lon = excluded.lon,
                    altitude = excluded.altitude,
                    zone = excluded.zone,
                    telemetry_json = excluded.telemetry_json,
                    objects_json = excluded.objects_json,
                    embedding = excluded.embedding,
                    embed_dim = excluded.embed_dim,
                    embed_model = excluded.embed_model,
                    image_embedding = excluded.image_embedding,
                    image_embed_dim = excluded.image_embed_dim,
                    image_embed_model = excluded.image_embed_model
                """,
                (
                    record.video,
                    record.frame_index,
                    record.timestamp_sec,
                    record.timestamp,
                    record.frame_path,
                    record.caption,
                    record.backend,
                    record.model,
                    record.task,
                    record.trigger,
                    record.motion_score,
                    tel.get("lat"),
                    tel.get("lon"),
                    tel.get("altitude"),
                    tel.get("zone"),
                    json.dumps(tel) if record.telemetry is not None else None,
                    json.dumps(record.objects),
                    emb_blob,
                    emb_dim,
                    record.embed_model,
                    img_blob,
                    img_dim,
                    record.image_embed_model,
                ),
            )
        frame_id = self._conn.execute(
            "SELECT id FROM frames WHERE video = ? AND frame_index = ?",
            (record.video, record.frame_index),
        ).fetchone()["id"]
        self._conn.execute(
            "DELETE FROM frame_objects WHERE frame_id = ?", (frame_id,)
        )
        labels: list[str] = []
        for obj in record.objects:
            label = str(obj.get("label", "")).strip()
            if label:
                labels.append(label)
                self._conn.execute(
                    "INSERT INTO frame_objects (frame_id, label, bbox_json) VALUES (?, ?, ?)",
                    (frame_id, label, json.dumps(obj.get("bbox"))),
                )
        self._conn.execute(
            "DELETE FROM frames_fts WHERE frame_id = ?", (frame_id,)
        )
        self._conn.execute(
            "INSERT INTO frames_fts (frame_id, caption, zone, objects_text) VALUES (?, ?, ?, ?)",
            (frame_id, record.caption, tel.get("zone") or "", ", ".join(labels)),
        )
        lat, lon = tel.get("lat"), tel.get("lon")
        self._conn.execute("DELETE FROM frames_rtree WHERE frame_id = ?", (frame_id,))
        if lat is not None and lon is not None:
            self._conn.execute(
                "INSERT INTO frames_rtree (frame_id, min_lon, max_lon, min_lat, max_lat) "
                "VALUES (?, ?, ?, ?, ?)",
                (frame_id, float(lon), float(lon), float(lat), float(lat)),
            )

    def query_time(
        self,
        start_sec: float | None = None,
        end_sec: float | None = None,
        video: str | None = None,
        zone: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        where, params = _build_where(
            video=video, start_sec=start_sec, end_sec=end_sec, zone=zone
        )
        sql = (
            f"SELECT f.* FROM frames f {where} "
            "ORDER BY f.video, f.timestamp_sec ASC LIMIT ?"
        )
        with self._lock:
            rows = self._conn.execute(sql, [*params, limit]).fetchall()
        return [_row_to_dict(row) for row in rows]

    def query_object(
        self,
        label: str,
        video: str | None = None,
        start_sec: float | None = None,
        end_sec: float | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        where, params = _build_where(
            video=video,
            start_sec=start_sec,
            end_sec=end_sec,
            object_label=label,
        )
        sql = (
            f"SELECT f.* FROM frames f {where} "
            "ORDER BY f.video, f.timestamp_sec ASC LIMIT ?"
        )
        with self._lock:
            rows = self._conn.execute(sql, [*params, limit]).fetchall()
        return [_row_to_dict(row) for row in rows]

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
        vec_col = "embedding" if modality == "text" else "image_embedding"
        dim_col = "embed_dim" if modality == "text" else "image_embed_dim"

        q_vec = np.asarray(query_embedding, dtype=np.float32)
        if q_vec.size == 0:
            return []
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 0:
            q_vec = q_vec / q_norm

        where, params = _build_where(
            video=video,
            start_sec=start_sec,
            end_sec=end_sec,
            zone=zone,
            object_label=object_label,
            vector_col=vec_col,
        )
        sql = f"SELECT f.* FROM frames f {where}"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()

        dim = int(q_vec.size)
        compatible = [r for r in rows if r[dim_col] == dim and r[vec_col]]
        if not compatible:
            return []

        matrix = np.vstack(
            [np.frombuffer(r[vec_col], dtype=np.float32) for r in compatible]
        )
        scores = matrix @ q_vec
        order = np.argsort(scores)[::-1][:top_k]

        results: list[dict[str, Any]] = []
        for idx in order:
            item = _row_to_dict(compatible[int(idx)])
            item["score"] = round(float(scores[int(idx)]), 4)
            results.append(item)
        return results

    def query_fts(
        self,
        query: str,
        top_k: int = 5,
        video: str | None = None,
        start_sec: float | None = None,
        end_sec: float | None = None,
        zone: str | None = None,
    ) -> list[dict[str, Any]]:
        tokens = re.findall(r"[a-z0-9]+", query.lower())
        if not tokens:
            return []
        fts_query = " OR ".join(tokens)

        where, params = _build_where(
            video=video, start_sec=start_sec, end_sec=end_sec, zone=zone
        )
        extra = f"AND {where[6:]}" if where else ""
        sql = (
            "SELECT f.*, bm25(frames_fts) AS rank_score "
            "FROM frames_fts "
            "JOIN frames f ON f.id = frames_fts.frame_id "
            f"WHERE frames_fts MATCH ? {extra} "
            "ORDER BY rank_score ASC LIMIT ?"
        )
        with self._lock:
            rows = self._conn.execute(sql, [fts_query, *params, top_k]).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            item = _row_to_dict(row)
            item["bm25_score"] = round(float(-row["rank_score"]), 4)
            results.append(item)
        return results

    @staticmethod
    def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """Great-circle distance in meters between two WGS84 coordinates."""
        r = 6_371_000.0
        p1, p2 = math.radians(lat1), math.radians(lat2)
        dp = math.radians(lat2 - lat1)
        dl = math.radians(lon2 - lon1)
        a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
        return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))

    def query_nearby(
        self,
        lat: float,
        lon: float,
        radius_m: float = 50.0,
        video: str | None = None,
        object_label: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Find frames within `radius_m` meters of (lat, lon) via R*Tree + Haversine."""
        d_lat = radius_m / 111_320.0
        d_lon = radius_m / max(111_320.0 * math.cos(math.radians(lat)), 1e-6)

        where, params = _build_where(video=video, object_label=object_label)
        extra = f"AND {where[6:]}" if where else ""
        sql = (
            "SELECT f.* FROM frames_rtree rt "
            "JOIN frames f ON f.id = rt.frame_id "
            "WHERE rt.min_lon <= ? AND rt.max_lon >= ? "
            "AND rt.min_lat <= ? AND rt.max_lat >= ? "
            f"{extra}"
        )
        with self._lock:
            rows = self._conn.execute(
                sql, [lon + d_lon, lon - d_lon, lat + d_lat, lat - d_lat, *params]
            ).fetchall()

        hits: list[dict[str, Any]] = []
        for row in rows:
            dist = self._haversine_m(lat, lon, float(row["lat"]), float(row["lon"]))
            if dist <= radius_m:
                item = _row_to_dict(row)
                item["distance_m"] = round(dist, 2)
                hits.append(item)
        hits.sort(key=lambda r: (r["distance_m"], r["timestamp_sec"]))
        return hits[:limit]

    def count(self, video: str | None = None) -> int:
        with self._lock:
            if video:
                row = self._conn.execute(
                    "SELECT COUNT(*) AS n FROM frames WHERE video = ?", (video,)
                ).fetchone()
            else:
                row = self._conn.execute("SELECT COUNT(*) AS n FROM frames").fetchone()
        return int(row["n"])

    def video_counts(self) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT video, COUNT(*) AS n FROM frames GROUP BY video ORDER BY video"
            ).fetchall()
        return {row["video"]: int(row["n"]) for row in rows}

    def close(self) -> None:
        with self._lock:
            self._conn.close()
