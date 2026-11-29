"""SQLite persistence for structured events and real-time alerts."""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Any

from ..config import DEFAULT_DB_PATH

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video TEXT NOT NULL,
    frame_index INTEGER NOT NULL,
    timestamp_sec REAL NOT NULL,
    timestamp TEXT NOT NULL,
    zone TEXT,
    object_label TEXT NOT NULL,
    count INTEGER NOT NULL DEFAULT 1,
    detail TEXT NOT NULL DEFAULT '',
    motion_score REAL NOT NULL DEFAULT 0.0,
    lat REAL,
    lon REAL,
    altitude REAL,
    UNIQUE(video, frame_index, object_label)
);
CREATE INDEX IF NOT EXISTS idx_events_video_ts ON events(video, timestamp_sec);
CREATE INDEX IF NOT EXISTS idx_events_label ON events(object_label);

CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video TEXT NOT NULL,
    frame_index INTEGER NOT NULL,
    timestamp_sec REAL NOT NULL,
    timestamp TEXT NOT NULL,
    zone TEXT,
    rule TEXT NOT NULL,
    severity TEXT NOT NULL,
    object_label TEXT NOT NULL,
    message TEXT NOT NULL,
    UNIQUE(video, frame_index, rule, object_label)
);
CREATE INDEX IF NOT EXISTS idx_alerts_video_ts ON alerts(video, timestamp_sec);
CREATE INDEX IF NOT EXISTS idx_alerts_severity ON alerts(severity);
"""


class EventStore:
    """Thread-safe SQLite store for events and alerts."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def record_events(self, events: list[dict[str, Any]]) -> int:
        if not events:
            return 0
        sql = """
            INSERT INTO events (
                video, frame_index, timestamp_sec, timestamp, zone,
                object_label, count, detail, motion_score, lat, lon, altitude
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(video, frame_index, object_label) DO UPDATE SET
                zone = excluded.zone,
                count = excluded.count,
                detail = excluded.detail,
                motion_score = excluded.motion_score
        """
        rows = [
            (
                ev["video"],
                int(ev["frame_index"]),
                float(ev["timestamp_sec"]),
                ev["timestamp"],
                ev.get("zone"),
                ev["object_label"],
                int(ev.get("count", 1)),
                ev.get("detail", ""),
                float(ev.get("motion_score", 0.0)),
                ev.get("lat"),
                ev.get("lon"),
                ev.get("altitude"),
            )
            for ev in events
        ]
        with self._lock:
            self._conn.executemany(sql, rows)
            self._conn.commit()
        return len(rows)

    def record_alerts(self, alerts: list[dict[str, Any]]) -> int:
        if not alerts:
            return 0
        sql = """
            INSERT INTO alerts (
                video, frame_index, timestamp_sec, timestamp, zone,
                rule, severity, object_label, message
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(video, frame_index, rule, object_label) DO UPDATE SET
                severity = excluded.severity,
                message = excluded.message
        """
        rows = [
            (
                al["video"],
                int(al["frame_index"]),
                float(al["timestamp_sec"]),
                al["timestamp"],
                al.get("zone"),
                al["rule"],
                al["severity"],
                al["object_label"],
                al["message"],
            )
            for al in alerts
        ]
        with self._lock:
            self._conn.executemany(sql, rows)
            self._conn.commit()
        return len(rows)

    def query_events(
        self,
        video: str | None = None,
        zone: str | None = None,
        object_label: str | None = None,
        start_sec: float | None = None,
        end_sec: float | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if video:
            clauses.append("video = ?")
            params.append(video)
        if zone:
            clauses.append("zone = ?")
            params.append(zone)
        if object_label:
            clauses.append("lower(object_label) = ?")
            params.append(object_label.strip().lower())
        if start_sec is not None:
            clauses.append("timestamp_sec >= ?")
            params.append(float(start_sec))
        if end_sec is not None:
            clauses.append("timestamp_sec <= ?")
            params.append(float(end_sec))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM events {where} ORDER BY video, timestamp_sec ASC LIMIT ?"
        with self._lock:
            rows = self._conn.execute(sql, [*params, limit]).fetchall()
        return [dict(r) for r in rows]

    def query_alerts(
        self,
        video: str | None = None,
        severity: str | None = None,
        rule: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if video:
            clauses.append("video = ?")
            params.append(video)
        if severity:
            clauses.append("lower(severity) = ?")
            params.append(severity.strip().lower())
        if rule:
            clauses.append("lower(rule) = ?")
            params.append(rule.strip().lower())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM alerts {where} ORDER BY video, timestamp_sec ASC LIMIT ?"
        with self._lock:
            rows = self._conn.execute(sql, [*params, limit]).fetchall()
        return [dict(r) for r in rows]

    def close(self) -> None:
        with self._lock:
            self._conn.close()


_DEFAULT_STORE: EventStore | None = None
_STORE_LOCK = threading.Lock()


def get_event_store(db_path: str | Path = DEFAULT_DB_PATH) -> EventStore:
    """Return a cached EventStore for the default DB path, or a fresh one for custom paths."""
    if Path(db_path) != Path(DEFAULT_DB_PATH):
        return EventStore(db_path)
    global _DEFAULT_STORE
    with _STORE_LOCK:
        if _DEFAULT_STORE is None:
            _DEFAULT_STORE = EventStore(DEFAULT_DB_PATH)
        return _DEFAULT_STORE
