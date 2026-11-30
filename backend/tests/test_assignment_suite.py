"""Assignment-focused integration, geospatial, edge-case, and end-to-end tests."""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from src.app import app as app_mod  # noqa: E402
from src.app import router as router_mod  # noqa: E402
from src.app import service as service_mod  # noqa: E402
from src.app.agent import tools as agent_tools  # noqa: E402
from src.app.captioning.base import CaptionResult  # noqa: E402
from src.app.events import AlertRuleEngine, EventStore, RuleConfig, extract_events  # noqa: E402
from src.app.index import FrameRecord, SQLiteFrameIndex  # noqa: E402
from src.app.jobs import JobManager  # noqa: E402
from src.app.telemetry import (  # noqa: E402
    DEFAULT_ZONES,
    generate_telemetry,
    load_telemetry,
    pair_telemetry,
)


class _DummyCaptioner:
    name = "dummy"

    def describe(self) -> str:
        return "dummy/test"

    def caption(self, image, task=None, max_new_tokens=None) -> CaptionResult:
        return CaptionResult(
            caption="White truck parked near main gate",
            backend="dummy",
            model="dummy-1",
            objects=[{"label": "truck", "bbox": [10, 10, 80, 80]}],
        )


class _DummyEmbedder:
    model_id = "dummy-embed"

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self.embed_one(t) for t in texts])

    def embed_one(self, text: str) -> np.ndarray:
        lower = text.lower()
        vec = np.array(
            [
                1.0 if "truck" in lower or "gate" in lower else 0.1,
                1.0 if "person" in lower else 0.1,
                0.2,
            ],
            dtype=np.float32,
        )
        return vec / np.linalg.norm(vec)


class _DummyImageEmbedder:
    model_id = "dummy-image-embed"

    def embed_images(self, images: list) -> np.ndarray:
        return np.vstack([self.embed_image(img) for img in images])

    def embed_image(self, image) -> np.ndarray:
        vec = np.array([0.8, 0.2, 0.1], dtype=np.float32)
        return vec / np.linalg.norm(vec)


class SpatialGeospatialTests(unittest.TestCase):
    """Verify SQLite R*Tree spatial indexing, backfill, and search_nearby tool."""

    def test_rtree_query_nearby_radius_filters_and_sorting(self) -> None:
        index = SQLiteFrameIndex(":memory:")
        try:
            index.upsert_frames(
                [
                    FrameRecord(
                        video="patrol_a.mp4",
                        frame_index=0,
                        timestamp_sec=5.0,
                        timestamp="00:00:05.00",
                        caption="Truck at main gate",
                        backend="dummy",
                        model="dummy",
                        objects=[{"label": "truck", "bbox": [0, 0, 20, 20]}],
                        telemetry={"lat": 18.5204, "lon": 73.85695, "altitude": 18.0, "zone": "main_gate"},
                    ),
                    FrameRecord(
                        video="patrol_a.mp4",
                        frame_index=1,
                        timestamp_sec=2.0,
                        timestamp="00:00:02.00",
                        caption="Person near main gate",
                        backend="dummy",
                        model="dummy",
                        objects=[{"label": "person", "bbox": [0, 0, 10, 20]}],
                        telemetry={"lat": 18.5204, "lon": 73.85691, "altitude": 18.0, "zone": "main_gate"},
                    ),
                    FrameRecord(
                        video="patrol_b.mp4",
                        frame_index=0,
                        timestamp_sec=1.0,
                        timestamp="00:00:01.00",
                        caption="Truck in another video",
                        backend="dummy",
                        model="dummy",
                        objects=[{"label": "truck", "bbox": [0, 0, 20, 20]}],
                        telemetry={"lat": 18.52042, "lon": 73.85692, "altitude": 18.0, "zone": "main_gate"},
                    ),
                    FrameRecord(
                        video="patrol_a.mp4",
                        frame_index=2,
                        timestamp_sec=9.0,
                        timestamp="00:00:09.00",
                        caption="Far perimeter fence",
                        backend="dummy",
                        model="dummy",
                        objects=[{"label": "truck", "bbox": [0, 0, 20, 20]}],
                        telemetry={"lat": 18.5250, "lon": 73.8600, "altitude": 18.0, "zone": "perimeter"},
                    ),
                ]
            )

            all_near = index.query_nearby(lat=18.5204, lon=73.8569, radius_m=30.0)
            self.assertEqual(len(all_near), 3)
            distances = [r["distance_m"] for r in all_near]
            self.assertEqual(distances, sorted(distances))
            self.assertTrue(all(d <= 30.0 for d in distances))

            trucks_a = index.query_nearby(
                lat=18.5204, lon=73.8569, radius_m=30.0, video="patrol_a.mp4", object_label="truck"
            )
            self.assertEqual(len(trucks_a), 1)
            self.assertEqual(trucks_a[0]["caption"], "Truck at main gate")
        finally:
            index.close()

    def test_rtree_upsert_overwrite_and_null_coords_cleanup(self) -> None:
        index = SQLiteFrameIndex(":memory:")
        try:
            index.upsert_frame(
                FrameRecord(
                    video="v.mp4",
                    frame_index=0,
                    timestamp_sec=0.0,
                    timestamp="00:00:00.00",
                    caption="Initial",
                    backend="dummy",
                    model="dummy",
                    telemetry={"lat": 18.5204, "lon": 73.8569},
                )
            )
            self.assertEqual(len(index.query_nearby(18.5204, 73.8569, radius_m=10.0)), 1)

            # Upsert same (video, frame_index) with telemetry=None -> must remove from R*Tree
            index.upsert_frame(
                FrameRecord(
                    video="v.mp4",
                    frame_index=0,
                    timestamp_sec=0.0,
                    timestamp="00:00:00.00",
                    caption="Unmapped update",
                    backend="dummy",
                    model="dummy",
                    telemetry=None,
                )
            )
            self.assertEqual(len(index.query_nearby(18.5204, 73.8569, radius_m=10.0)), 0)
        finally:
            index.close()

    def test_rtree_backfill_on_legacy_db(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy.db"
            conn = sqlite3.connect(str(db_path))
            conn.executescript(
                """
                CREATE TABLE frames (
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
                    UNIQUE(video, frame_index)
                );
                INSERT INTO frames (video, frame_index, timestamp_sec, timestamp, caption, backend, model, lat, lon, altitude, zone, telemetry_json)
                VALUES ('legacy.mp4', 0, 0.0, '00:00:00.00', 'Legacy truck', 'dummy', 'dummy', 18.5204, 73.8569, 18.0, 'main_gate', '{"lat": 18.5204, "lon": 73.8569, "altitude": 18.0, "zone": "main_gate"}');
                """
            )
            conn.commit()
            conn.close()

            index = SQLiteFrameIndex(db_path)
            try:
                hits = index.query_nearby(18.5204, 73.8569, radius_m=20.0)
                self.assertEqual(len(hits), 1)
                self.assertEqual(hits[0]["video"], "legacy.mp4")
                self.assertEqual(hits[0]["distance_m"], 0.0)
            finally:
                index.close()

    def test_search_nearby_tool_and_non_spatial_backend_guard(self) -> None:
        index = SQLiteFrameIndex(":memory:")
        try:
            index.upsert_frame(
                FrameRecord(
                    video="gate.mp4",
                    frame_index=0,
                    timestamp_sec=1.0,
                    timestamp="00:00:01.00",
                    caption="Delivery van at gate",
                    backend="dummy",
                    model="dummy",
                    objects=[{"label": "truck", "bbox": [0, 0, 10, 10]}],
                    telemetry={"lat": 18.5204, "lon": 73.85695, "altitude": 18.0, "zone": "main_gate"},
                )
            )
            with patch.object(agent_tools, "_store", return_value=index):
                hits = agent_tools.search_nearby.invoke({"lat": 18.5204, "lon": 73.8569, "radius_m": 25.0})
                self.assertEqual(len(hits), 1)
                self.assertEqual(hits[0]["lat"], 18.5204)
                self.assertEqual(hits[0]["lon"], 73.85695)
                self.assertLess(hits[0]["distance_m"], 10.0)

                empty = agent_tools.search_nearby.invoke({"lat": 19.0, "lon": 74.0, "radius_m": 25.0})
                self.assertEqual(len(empty), 1)
                self.assertIn("message", empty[0])

            class _NoSpatialStore:
                name = "lancedb"

            with patch.object(agent_tools, "_store", return_value=_NoSpatialStore()):
                unsupported = agent_tools.search_nearby.invoke({"lat": 18.5204, "lon": 73.8569})
                self.assertIn("not supported", unsupported[0]["message"])
        finally:
            index.close()


class SecurityRulesAndTelemetryTests(unittest.TestCase):
    """Verify alert rule cooldowns, zone/after-hours boundaries, and telemetry edge cases."""

    def test_restricted_zone_and_cooldown_suppression(self) -> None:
        engine = AlertRuleEngine(RuleConfig(cooldown_sec=10.0))
        row_t0 = {
            "video": "v.mp4",
            "frame_index": 0,
            "timestamp_sec": 0.0,
            "timestamp": "00:00:00.00",
            "caption": "Person at main gate",
            "objects": [{"label": "person", "bbox": [0, 0, 10, 20]}],
            "motion_score": 0.02,
            "telemetry": {"zone": "main_gate"},
        }
        row_t3 = {**row_t0, "frame_index": 3, "timestamp_sec": 3.0, "timestamp": "00:00:03.00"}
        row_t11 = {**row_t0, "frame_index": 11, "timestamp_sec": 11.0, "timestamp": "00:00:11.00"}

        alerts_t0 = engine.evaluate(row_t0, extract_events(row_t0))
        self.assertTrue(any(a["rule"] == "restricted_zone" for a in alerts_t0))

        # Within 10s cooldown -> restricted_zone must be suppressed
        alerts_t3 = engine.evaluate(row_t3, extract_events(row_t3))
        self.assertFalse(any(a["rule"] == "restricted_zone" for a in alerts_t3))

        # After 10s cooldown -> fires again
        alerts_t11 = engine.evaluate(row_t11, extract_events(row_t11))
        self.assertTrue(any(a["rule"] == "restricted_zone" for a in alerts_t11))

    def test_after_hours_boundary(self) -> None:
        engine = AlertRuleEngine(RuleConfig(restricted_hours=(0, 5), cooldown_sec=0.0))

        def _eval_hour(hour: int) -> list[str]:
            row = {
                "video": "night.mp4",
                "frame_index": hour,
                "timestamp_sec": float(hour),
                "timestamp": f"00:00:{hour:02d}.00",
                "caption": "Person on driveway",
                "objects": [{"label": "person", "bbox": [0, 0, 10, 20]}],
                "motion_score": 0.01,
                "telemetry": {"zone": "driveway", "hour": hour},
            }
            return [a["rule"] for a in engine.evaluate(row, extract_events(row))]

        self.assertIn("after_hours", _eval_hour(0))
        self.assertIn("after_hours", _eval_hour(4))
        self.assertNotIn("after_hours", _eval_hour(5))
        self.assertNotIn("after_hours", _eval_hour(12))

    def test_telemetry_edge_cases(self) -> None:
        with self.assertRaises(ValueError):
            generate_telemetry(duration_sec=5.0, step_sec=0.0)

        with self.assertRaises(FileNotFoundError):
            load_telemetry("/tmp/definitely_missing_skyeye_telemetry.jsonl")

        with tempfile.TemporaryDirectory() as tmp:
            empty_file = Path(tmp) / "empty.jsonl"
            empty_file.write_text("   \n", encoding="utf-8")
            self.assertEqual(load_telemetry(empty_file), [])

        self.assertIsNone(pair_telemetry(1.0, []))


class AgentToolsIntegrationTests(unittest.TestCase):
    """Verify inspect_frame caching and timeline/object/video resolution guards."""

    def test_inspect_frame_caches_per_video_and_timestamp(self) -> None:
        agent_tools._INSPECT_CACHE.clear()
        calls = 0

        def _fake_ask_at(**kwargs):
            nonlocal calls
            calls += 1
            return {"answer": "1 blue truck", "unclear": False, "latency_ms": 12}

        with tempfile.TemporaryDirectory() as tmp:
            vid = Path(tmp) / "cache_test.mp4"
            vid.write_bytes(b"fake")
            with (
                patch.object(agent_tools, "resolve_video", return_value=vid),
                patch("src.app.vlm.ask_at", side_effect=_fake_ask_at),
            ):
                r1 = agent_tools.inspect_frame.invoke(
                    {"video": "cache_test.mp4", "timestamp": "00:05", "question": "How many trucks?"}
                )
                r2 = agent_tools.inspect_frame.invoke(
                    {"video": "cache_test.mp4", "timestamp": 5.0, "question": " how many trucks? "}
                )
        self.assertEqual(calls, 1)
        self.assertEqual(r1["answer"], "1 blue truck")
        self.assertEqual(r2["answer"], "1 blue truck")

    def test_find_object_get_timeline_and_ambiguous_video_error(self) -> None:
        index = SQLiteFrameIndex(":memory:")
        try:
            index.upsert_frames(
                [
                    FrameRecord(
                        video="flight_alpha_1.mp4",
                        frame_index=0,
                        timestamp_sec=0.0,
                        timestamp="00:00:00.00",
                        caption="Truck at gate",
                        backend="dummy",
                        model="dummy",
                        objects=[{"label": "truck", "bbox": [0, 0, 10, 10]}],
                        telemetry={"zone": "main_gate"},
                    ),
                    FrameRecord(
                        video="flight_alpha_2.mp4",
                        frame_index=0,
                        timestamp_sec=2.0,
                        timestamp="00:00:02.00",
                        caption="Person at perimeter",
                        backend="dummy",
                        model="dummy",
                        objects=[{"label": "person", "bbox": [0, 0, 10, 10]}],
                        telemetry={"zone": "perimeter"},
                    ),
                ]
            )
            with patch.object(agent_tools, "_store", return_value=index):
                objs = agent_tools.find_object.invoke({"label": "truck"})
                self.assertEqual(len(objs), 1)
                self.assertEqual(objs[0]["video"], "flight_alpha_1.mp4")

                tl = agent_tools.get_timeline.invoke({"video": "flight_alpha_2.mp4"})
                self.assertEqual(len(tl), 1)
                self.assertEqual(tl[0]["zone"], "perimeter")

                ambig = agent_tools.get_timeline.invoke({"video": "flight_alpha"})
                self.assertIn("ambiguous video name", ambig[0]["error"])
        finally:
            index.close()


class EndToEndAppIntegrationTests(unittest.TestCase):
    """End-to-end pipeline -> SQLite/EventStore -> FastAPI REST + SSE + /chat."""

    def test_end_to_end_ingest_to_api_and_chat(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            video_path = tmp_dir / "patrol_e2e.mp4"
            tel_path = tmp_dir / "patrol_e2e.jsonl"
            db_path = tmp_dir / "index.db"

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(video_path), fourcc, 10.0, (160, 120))
            for _ in range(20):
                writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
            writer.release()

            points = generate_telemetry(duration_sec=2.0, step_sec=1.0, zones=DEFAULT_ZONES)
            tel_path.write_text("\n".join(json.dumps(p.to_dict()) for p in points), encoding="utf-8")

            index = SQLiteFrameIndex(db_path)
            ev_store = EventStore(db_path)
            try:
                with (
                    patch.object(service_mod, "get_captioner", return_value=_DummyCaptioner()),
                    patch.object(service_mod, "get_index", return_value=index),
                    patch.object(service_mod, "get_embedder", return_value=_DummyEmbedder()),
                    patch.object(service_mod, "get_image_embedder", return_value=_DummyImageEmbedder()),
                    patch.object(service_mod, "get_event_store", return_value=ev_store),
                ):
                    rows = service_mod.caption_video(
                        video_path=video_path,
                        interval=1.0,
                        motion_threshold=0.0,
                        telemetry_path=tel_path,
                        output=tmp_dir / "captions.jsonl",
                        detect=False,
                    )
                self.assertGreaterEqual(len(rows), 2)

                client = TestClient(app_mod.app)
                with (
                    patch.object(router_mod, "get_index", return_value=index),
                    patch.object(router_mod, "get_embedder", return_value=_DummyEmbedder()),
                    patch.object(router_mod, "get_event_store", return_value=ev_store),
                ):
                    frames_r = client.get("/index/frames", params={"video": "patrol_e2e.mp4"})
                    self.assertEqual(frames_r.status_code, 200)
                    self.assertEqual(frames_r.json()["count"], len(rows))

                    events_r = client.get("/events", params={"video": "patrol_e2e.mp4"})
                    self.assertEqual(events_r.status_code, 200)
                    self.assertGreaterEqual(events_r.json()["count"], 2)

                    alerts_r = client.get("/alerts", params={"video": "patrol_e2e.mp4"})
                    self.assertEqual(alerts_r.status_code, 200)
                    self.assertGreaterEqual(alerts_r.json()["count"], 1)

                    search_r = client.post("/index/search", json={"query": "white truck", "top_k": 3})
                    self.assertEqual(search_r.status_code, 200)
                    self.assertGreaterEqual(search_r.json()["count"], 1)

                with patch.object(
                    router_mod,
                    "agent_chat",
                    return_value={
                        "answer": "A white truck was spotted at main_gate.",
                        "session_id": "e2e",
                        "provider": "cerebras",
                        "model": "llama-3.3-70b",
                        "tool_calls": [{"name": "search_frames", "args": {"query": "truck"}}],
                        "message_count": 3,
                    },
                ):
                    chat_r = client.post("/chat", json={"message": "Any trucks?", "session_id": "e2e"})
                    self.assertEqual(chat_r.status_code, 200)
                    self.assertEqual(chat_r.json()["tool_calls"][0]["name"], "search_frames")
            finally:
                ev_store.close()
                index.close()

    def test_sse_job_streaming_and_cancellation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            vid = tmp_dir / "stream_test.mp4"
            vid.write_bytes(b"00")

            jm = JobManager()
            started = threading.Event()
            release = threading.Event()

            def _fake_caption(**kwargs):
                emit = kwargs.get("emit")
                started.set()
                if emit:
                    emit("progress", {"sampled": 1, "estimated_total": 2, "percent": 50})
                    emit("frame", {"timestamp": "00:00:00.00", "caption": "Truck at gate"})
                release.wait(timeout=2.0)
                return [{"timestamp": "00:00:00.00", "caption": "Truck at gate"}]

            client = TestClient(app_mod.app)
            with (
                patch.object(router_mod, "manager", jm),
                patch.object(router_mod, "DATASET_DIR", tmp_dir),
                patch.object(router_mod, "DATA_DIR", tmp_dir),
                patch.object(router_mod, "BACKEND_DIR", tmp_dir),
                patch("src.app.jobs.caption_video", side_effect=_fake_caption),
            ):
                create_r = client.post("/caption/jobs", json={"video_path": str(vid)})
                self.assertEqual(create_r.status_code, 200)
                job_id = create_r.json()["job_id"]
                self.assertTrue(started.wait(timeout=2.0))

                cancel_r = client.post(f"/caption/jobs/{job_id}/cancel")
                self.assertEqual(cancel_r.status_code, 200)
                release.set()

                with client.stream("GET", f"/caption/jobs/{job_id}/stream") as stream_r:
                    self.assertEqual(stream_r.status_code, 200)
                    body = "".join(stream_r.iter_text())
                self.assertIn("event: frame", body)
                self.assertIn("Truck at gate", body)


if __name__ == "__main__":
    unittest.main()
