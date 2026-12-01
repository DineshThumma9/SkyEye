"""Automated tests for telemetry, SQLite/NumPy index, and hybrid motion gatekeeper."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient
from typer.testing import CliRunner

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from src.app import app as app_mod  # noqa: E402
from src.app import cli as cli_mod  # noqa: E402
from src.app import config as config_mod  # noqa: E402
from src.app import router as router_mod  # noqa: E402
from src.app import service as service_mod  # noqa: E402
from src.app.captioning.base import CaptionResult  # noqa: E402
from src.app.index import FrameRecord, SQLiteFrameIndex  # noqa: E402
from src.app.telemetry import (  # noqa: E402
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
            caption="Blue Ford F150 spotted at garage",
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
                1.0 if "truck" in lower or "ford" in lower else 0.0,
                1.0 if "person" in lower or "gate" in lower else 0.0,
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


class PipelineTests(unittest.TestCase):
    def test_telemetry_generate_load_and_pair(self) -> None:
        points = generate_telemetry(duration_sec=5.0, step_sec=1.0)
        self.assertGreaterEqual(len(points), 5)
        self.assertEqual(pair_telemetry(1.2, points).timestamp_sec, 1.0)
        self.assertEqual(pair_telemetry(1.8, points).timestamp_sec, 2.0)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tel.jsonl"
            path.write_text(
                "\n".join(json.dumps(p.to_dict()) for p in points),
                encoding="utf-8",
            )
            loaded = load_telemetry(path)
            self.assertEqual(len(loaded), len(points))

    def test_sqlite_index_queries(self) -> None:
        index = SQLiteFrameIndex(":memory:")
        try:
            index.upsert_frames(
                [
                    FrameRecord(
                        video="gate.mp4",
                        frame_index=0,
                        timestamp_sec=0.0,
                        timestamp="00:00:00.00",
                        caption="Blue Ford F150 parked at garage",
                        backend="florence2",
                        model="Florence-2-base",
                        objects=[{"label": "truck", "bbox": [0, 0, 50, 50]}],
                        telemetry={"zone": "garage", "lat": 18.5, "lon": 73.8, "altitude": 18.0},
                        embedding=[1.0, 0.0, 0.1],
                        embed_model="dummy-embed",
                        image_embedding=[1.0, 0.0, 0.1],
                        image_embed_model="dummy-image-embed",
                    ),
                    FrameRecord(
                        video="gate.mp4",
                        frame_index=30,
                        timestamp_sec=3.0,
                        timestamp="00:00:03.00",
                        caption="Person loitering at main gate",
                        backend="florence2",
                        model="Florence-2-base",
                        objects=[{"label": "person", "bbox": [10, 10, 40, 90]}],
                        telemetry={"zone": "main_gate", "lat": 18.5, "lon": 73.8, "altitude": 18.0},
                        embedding=[0.0, 1.0, 0.1],
                        embed_model="dummy-embed",
                    ),
                ]
            )
            self.assertEqual(index.count("gate.mp4"), 2)
            self.assertEqual(len(index.query_time(start_sec=0.0, end_sec=2.0)), 1)
            self.assertEqual(len(index.query_object("truck")), 1)
            self.assertEqual(len(index.query_object("loitering")), 1)

            hits = index.query_semantic([0.0, 1.0, 0.0], top_k=1)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["telemetry"]["zone"], "main_gate")

            img_hits = index.query_semantic([1.0, 0.0, 0.0], top_k=1, modality="image")
            self.assertEqual(len(img_hits), 1)
            self.assertEqual(img_hits[0]["telemetry"]["zone"], "garage")

            fts_hits = index.query_fts("F150", top_k=2)
            self.assertEqual(len(fts_hits), 1)
            self.assertIn("bm25_score", fts_hits[0])

            hybrid_hits = index.query_hybrid(
                "loitering gate", query_embedding=[0.0, 1.0, 0.0], top_k=2
            )
            self.assertEqual(hybrid_hits[0]["telemetry"]["zone"], "main_gate")
        finally:
            index.close()

    def test_hybrid_interval_or_motion_and_configurable_interval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            video_path = tmp_dir / "motion.mp4"
            out_path = tmp_dir / "captions.jsonl"
            db_path = tmp_dir / "index.db"

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(video_path), fourcc, 10.0, (160, 120))
            for i in range(30):  # 3.0 seconds at 10 fps
                frame = np.zeros((120, 160, 3), dtype=np.uint8)
                if 12 <= i <= 15:  # sudden object at t=1.2s between 2.0s ticks
                    cv2.rectangle(frame, (30, 20), (130, 100), (255, 255, 255), -1)
                writer.write(frame)
            writer.release()

            index = SQLiteFrameIndex(db_path)
            try:
                with (
                    patch.object(service_mod, "get_captioner", return_value=_DummyCaptioner()),
                    patch.object(service_mod, "get_index", return_value=index),
                    patch.object(service_mod, "get_embedder", return_value=_DummyEmbedder()),
                    patch.object(
                        service_mod,
                        "get_image_embedder",
                        return_value=_DummyImageEmbedder(),
                    ),
                    patch.object(
                        service_mod,
                        "get_event_store",
                        return_value=__import__("app.events", fromlist=["EventStore"]).EventStore(":memory:"),
                    ),
                ):
                    rows = service_mod.caption_video(
                        video_path=video_path,
                        interval=2.0,
                        motion_threshold=0.05,
                        min_gap_sec=0.5,
                        motion_check_every=1,
                        output=out_path,
                        detect=False,
                    )
                    triggers = [r["trigger"] for r in rows]
                    self.assertIn("interval", triggers)
                    self.assertIn("motion", triggers)
                    self.assertEqual(index.count("motion.mp4"), len(rows))

                    # Verify sub-second configurable interval (e.g., 0.5s) works cleanly
                    rows_fast = service_mod.caption_video(
                        video_path=video_path,
                        interval=0.5,
                        motion_threshold=0.0,
                        output=tmp_dir / "fast.jsonl",
                        detect=False,
                    )
                    self.assertGreaterEqual(len(rows_fast), 5)
                    self.assertTrue(all(r["trigger"] == "interval" for r in rows_fast))
            finally:
                index.close()

    def test_fastapi_health_and_index_routes(self) -> None:
        index = SQLiteFrameIndex(":memory:")
        index.upsert_frame(
            FrameRecord(
                video="clip.mp4",
                frame_index=0,
                timestamp_sec=0.0,
                timestamp="00:00:00.00",
                caption="Delivery truck at main gate",
                backend="florence2",
                model="Florence-2-base",
                objects=[{"label": "truck", "bbox": [0, 0, 10, 10]}],
                telemetry={"zone": "main_gate", "lat": 18.5, "lon": 73.8, "altitude": 18.0},
                embedding=_DummyEmbedder().embed_one("truck").tolist(),
                embed_model="dummy-embed",
            )
        )
        try:
            client = TestClient(app_mod.app)
            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertIn("sqlite", health.json()["index_backends"])
            self.assertIn("ollama", health.json()["embedders"])
            self.assertIn("ollama", health.json()["image_embedders"])

            with (
                patch.object(router_mod, "get_index", return_value=index),
                patch.object(router_mod, "get_embedder", return_value=_DummyEmbedder()),
            ):
                frames_resp = client.get("/index/frames", params={"object_label": "truck"})
                self.assertEqual(frames_resp.status_code, 200)
                self.assertEqual(frames_resp.json()["count"], 1)

                search_resp = client.post(
                    "/index/search",
                    json={"query": "delivery truck", "top_k": 3},
                )
                self.assertEqual(search_resp.status_code, 200)
                self.assertEqual(search_resp.json()["count"], 1)

                with tempfile.TemporaryDirectory() as upload_tmp:
                    with (
                        patch.object(router_mod, "BACKEND_DIR", Path(upload_tmp)),
                        patch.object(router_mod, "UPLOADS_DIR", Path(upload_tmp) / "uploads"),
                    ):
                        r1 = client.post("/videos/upload", files={"file": ("clip.mp4", b"a", "video/mp4")})
                        r2 = client.post("/videos/upload", files={"file": ("clip.mp4", b"b", "video/mp4")})
                        r3 = client.post("/videos/upload", files={"file": ("clip.mp4", b"c", "video/mp4")})
                        self.assertEqual(r1.json()["filename"], "clip.mp4")
                        self.assertEqual(r2.json()["filename"], "clip_1.mp4")
                        self.assertEqual(r3.json()["filename"], "clip_2.mp4")

                        f_resp = client.get("/videos/file", params={"name": "clip.mp4"})
                        self.assertEqual(f_resp.status_code, 200)
                        missing_resp = client.get("/videos/file", params={"name": "missing.mp4"})
                        self.assertEqual(missing_resp.status_code, 404)

                        # Telemetry upload: valid JSONL, invalid extension, empty, out-of-range
                        tel_ok = client.post(
                            "/telemetry/upload",
                            files={
                                "file": (
                                    "patrol.jsonl",
                                    b'{"timestamp_sec": 0.0, "lat": 18.52, "lon": 73.85, "zone": "main_gate"}\n'
                                    b'{"timestamp_sec": 2.5, "lat": 18.521, "lon": 73.851}\n',
                                    "application/json",
                                )
                            },
                        )
                        self.assertEqual(tel_ok.status_code, 200)
                        tel_body = tel_ok.json()
                        self.assertEqual(tel_body["point_count"], 2)
                        self.assertEqual(tel_body["min_ts"], 0.0)
                        self.assertEqual(tel_body["max_ts"], 2.5)
                        self.assertTrue(tel_body["has_zones"])

                        tel_bad_ext = client.post(
                            "/telemetry/upload",
                            files={"file": ("notes.txt", b"hello", "text/plain")},
                        )
                        self.assertEqual(tel_bad_ext.status_code, 400)

                        tel_empty = client.post(
                            "/telemetry/upload",
                            files={"file": ("empty.json", b"[]", "application/json")},
                        )
                        self.assertEqual(tel_empty.status_code, 400)

                        tel_bad_coords = client.post(
                            "/telemetry/upload",
                            files={
                                "file": (
                                    "bad.json",
                                    b'[{"timestamp_sec": 0.0, "lat": 200.0, "lon": 73.85}]',
                                    "application/json",
                                )
                            },
                        )
                        self.assertEqual(tel_bad_coords.status_code, 400)

                        # Failed uploads must not leave stale files behind
                        uploaded_names = {p.name for p in (Path(upload_tmp) / "uploads").iterdir()}
                        self.assertNotIn("empty.json", uploaded_names)
                        self.assertNotIn("bad.json", uploaded_names)

                        # Missing telemetry_path on /caption/jobs returns 400
                        job_missing_tel = client.post(
                            "/caption/jobs",
                            json={
                                "video_path": r1.json()["video_path"],
                                "telemetry_path": "uploads/nonexistent.jsonl",
                            },
                        )
                        self.assertEqual(job_missing_tel.status_code, 400)
        finally:
            index.close()

    def test_skyeye_cli_resolve_and_status(self) -> None:
        resolved = cli_mod.resolve_video("jojo")
        self.assertEqual(resolved.name, "jojo.mp4")
        resolved_ext = cli_mod.resolve_video("jojo.mp4")
        self.assertEqual(resolved_ext, resolved)

        runner = CliRunner()
        res_help = runner.invoke(cli_mod.cli, ["--help"])
        self.assertEqual(res_help.exit_code, 0)
        self.assertIn("caption", res_help.output)
        self.assertIn("search", res_help.output)

        res_status = runner.invoke(cli_mod.cli, ["status"])
        self.assertEqual(res_status.exit_code, 0)
        self.assertIn("jojo.mp4", res_status.output)

    def test_anti_hallucination_guards(self) -> None:
        from app.agent import tools as agent_tools

        points = generate_telemetry(duration_sec=2.0, step_sec=1.0)
        self.assertTrue(all(p.zone is None for p in points))

        index = SQLiteFrameIndex(":memory:")
        try:
            index.upsert_frames(
                [
                    FrameRecord(
                        video="external_clip.mp4",
                        frame_index=0,
                        timestamp_sec=0.0,
                        timestamp="00:00:00.00",
                        caption="A man sitting at a desk with a monitor",
                        backend="blip",
                        model="blip-base",
                        embedding=[1.0, 0.0, 0.0],
                        embed_model="dummy-embed",
                    )
                ]
            )
            with (
                patch.object(agent_tools, "_store", return_value=index),
                patch.object(agent_tools, "get_embedder", return_value=_DummyEmbedder()),
            ):
                listed = agent_tools.list_videos.invoke({})
                self.assertEqual(listed[0]["video"], "external_clip.mp4")
                self.assertEqual(listed[0]["indexed_frames"], 1)
                self.assertFalse(listed[0]["has_video_file"])

                no_hit = agent_tools.search_frames.invoke({"query": "helicopter"})
                self.assertEqual(len(no_hit), 1)
                self.assertIn("message", no_hit[0])
        finally:
            index.close()

    def test_video_counts_and_full_video_summaries(self) -> None:
        from app.agent import tools as agent_tools
        from app.events import EventStore

        index = SQLiteFrameIndex(":memory:")
        event_store = EventStore(":memory:")
        try:
            frames = [
                FrameRecord(
                    video="long_clip.mp4",
                    frame_index=i,
                    timestamp_sec=float(i),
                    timestamp=f"00:00:{i:02d}.00",
                    caption=f"caption at t={i}",
                    backend="dummy",
                    model="dummy",
                )
                for i in range(45)
            ]
            frames.extend(
                FrameRecord(
                    video="short_clip.mp4",
                    frame_index=i,
                    timestamp_sec=float(i),
                    timestamp=f"00:00:{i:02d}.00",
                    caption=f"short caption {i}",
                    backend="dummy",
                    model="dummy",
                )
                for i in range(3)
            )
            index.upsert_frames(frames)

            self.assertEqual(
                index.video_counts(), {"long_clip.mp4": 45, "short_clip.mp4": 3}
            )

            class _CappedQueryStore:
                """Force every query_time call down to one row to catch row-scan regressions."""

                def __init__(self, inner):
                    self._inner = inner

                def query_time(self, **kwargs):
                    return self._inner.query_time(**{**kwargs, "limit": 1})

                def video_counts(self):
                    return self._inner.video_counts()

                def count(self, video=None):
                    return self._inner.count(video)

            with (
                patch.object(agent_tools, "_store", return_value=_CappedQueryStore(index)),
                patch.object(agent_tools, "_event_store", return_value=event_store),
            ):
                listed = agent_tools.list_videos.invoke({})
                by_name = {row["video"]: row["indexed_frames"] for row in listed}
                self.assertEqual(by_name["long_clip.mp4"], 45)
                self.assertEqual(by_name["short_clip.mp4"], 3)

                summary = agent_tools.summarize_video.invoke({"video": "long_clip.mp4"})
                self.assertEqual(summary["indexed_frames"], 45)
                captions = [c["caption"] for c in summary["sample_captions"]]
                self.assertEqual(len(captions), 12)
                self.assertIn("caption at t=0", captions)
                self.assertIn("caption at t=44", captions)
        finally:
            event_store.close()
            index.close()

    def test_optional_yolo_detection_in_caption_loop(self) -> None:
        from app.service import caption_video

        class _DummyDetector:
            def detect(self, image) -> list[dict]:
                return [{"label": "truck", "confidence": 0.91, "bbox": [1.0, 2.0, 30.0, 40.0]}]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            video_path = tmp_dir / "clip.mp4"
            out_path = tmp_dir / "captions.jsonl"
            db_path = tmp_dir / "index.db"

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(video_path), fourcc, 10.0, (160, 120))
            for _ in range(5):
                writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
            writer.release()

            index = SQLiteFrameIndex(db_path)
            try:
                with (
                    patch("app.service.get_captioner", return_value=_DummyCaptioner()),
                    patch("app.service.get_detector", return_value=_DummyDetector()),
                    patch("app.service.get_index", return_value=index),
                    patch("app.service.get_embedder", return_value=_DummyEmbedder()),
                    patch("app.service.get_image_embedder", return_value=_DummyImageEmbedder()),
                    patch(
                        "app.service.get_event_store",
                        return_value=__import__("app.events", fromlist=["EventStore"]).EventStore(":memory:"),
                    ),
                ):
                    rows = caption_video(
                        video_path=video_path,
                        interval=1.0,
                        motion_threshold=0.0,
                        output=out_path,
                        detect=True,
                    )
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["objects"][0]["label"], "truck")
                self.assertEqual(len(index.query_object("truck")), 1)
            finally:
                index.close()

    def test_events_drone_rules_and_agent_tools(self) -> None:
        from app.agent import tools as agent_tools
        from app.events import AlertRuleEngine, EventStore, RuleConfig, extract_events

        engine = AlertRuleEngine(RuleConfig(dwell_sec=10.0, repeat_gap_sec=8.0, cooldown_sec=5.0))
        store = EventStore(":memory:")
        index = SQLiteFrameIndex(":memory:")
        try:
            frames = [
                # t=0s: truck spotted (caption fallback, objects=[])
                {
                    "video": "patrol.mp4",
                    "frame_index": 0,
                    "timestamp_sec": 0.0,
                    "timestamp": "00:00:00.00",
                    "caption": "A blue truck driving along an open road",
                    "objects": [],
                    "motion_score": 0.05,
                    "telemetry": {"lat": 18.5, "lon": 73.8, "altitude": 25.0},
                },
                # t=2s: person appears
                {
                    "video": "patrol.mp4",
                    "frame_index": 20,
                    "timestamp_sec": 2.0,
                    "timestamp": "00:00:02.00",
                    "caption": "A person walking on the road",
                    "objects": [{"label": "person", "confidence": 0.9, "bbox": [0, 0, 10, 20]}],
                    "motion_score": 0.04,
                    "telemetry": {"lat": 18.5, "lon": 73.8, "altitude": 25.0},
                },
                # t=12s: person still present -> sustained_presence (10s) + truck returns -> repeat_sighting + proximity
                {
                    "video": "patrol.mp4",
                    "frame_index": 120,
                    "timestamp_sec": 12.0,
                    "timestamp": "00:00:12.00",
                    "caption": "A person standing near a blue truck",
                    "objects": [
                        {"label": "person", "confidence": 0.9, "bbox": [0, 0, 10, 20]},
                        {"label": "truck", "confidence": 0.85, "bbox": [30, 10, 80, 50]},
                    ],
                    "motion_score": 0.15,
                    "telemetry": {"lat": 18.5, "lon": 73.8, "altitude": 25.0, "hour": 1},
                },
            ]

            for row in frames:
                evs = extract_events(row)
                als = engine.evaluate(row, evs)
                store.record_events(evs)
                store.record_alerts(als)
                index.upsert_frame(
                    FrameRecord(
                        video=row["video"],
                        frame_index=row["frame_index"],
                        timestamp_sec=row["timestamp_sec"],
                        timestamp=row["timestamp"],
                        caption=row["caption"],
                        backend="dummy",
                        model="dummy",
                        objects=row["objects"],
                        telemetry=row["telemetry"],
                    )
                )

            all_events = store.query_events(video="patrol.mp4")
            self.assertGreaterEqual(len(all_events), 4)
            self.assertTrue(all(ev["zone"] is None for ev in all_events))

            rules_fired = {al["rule"] for al in store.query_alerts(video="patrol.mp4")}
            self.assertIn("sustained_presence", rules_fired)
            self.assertIn("repeat_sighting", rules_fired)
            self.assertIn("person_vehicle_proximity", rules_fired)
            self.assertIn("motion_activity", rules_fired)
            self.assertIn("after_hours", rules_fired)
            self.assertNotIn("restricted_zone", rules_fired)

            with (
                patch.object(agent_tools, "_store", return_value=index),
                patch.object(agent_tools, "_event_store", return_value=store),
            ):
                ev_res = agent_tools.get_events.invoke({"video": "patrol.mp4", "object_label": "truck"})
                self.assertEqual(len(ev_res), 2)
                al_res = agent_tools.get_alerts.invoke({"video": "patrol.mp4"})
                self.assertGreaterEqual(len(al_res), 4)
                sum_res = agent_tools.summarize_video.invoke({"video": "patrol.mp4"})
                self.assertEqual(sum_res["indexed_frames"], 3)
                self.assertEqual(sum_res["object_counts"]["truck"], 2)
                self.assertGreaterEqual(len(sum_res["alerts"]), 4)
        finally:
            store.close()
            index.close()

    def test_ollama_load_sets_model_and_shared_helpers(self) -> None:
        from app.captioning.ollama import OllamaCaptioner
        from app.models import CaptionJobRequest, CaptionRequest
        from app.utils import resolve_video

        cap = OllamaCaptioner()
        self.assertIsNone(cap.model)
        cap.ensure_loaded()
        self.assertIsNotNone(cap.model)
        cap.ensure_loaded()

        self.assertTrue(issubclass(CaptionRequest, CaptionJobRequest))
        self.assertEqual(resolve_video("jojo").name, "jojo.mp4")

    def test_agent_provider_registry_and_build(self) -> None:
        from app.agent.models import (
            available_providers,
            build_model,
            normalize_provider,
            resolve_model_name,
        )

        providers = available_providers()
        for name in ("groq", "ollama", "nvidia", "openrouter", "cerebras", "mistral", "gemini", "huggingface", "cloudflare"):
            self.assertIn(name, providers)

        self.assertEqual(normalize_provider("local"), "ollama")
        self.assertEqual(resolve_model_name("cerebras", "llama-3.3-70b"), "llama-3.3-70b")
        with self.assertRaises(ValueError):
            build_model("unknown-provider")

        ollama_llm = build_model("ollama", "gemma4:e4b")
        self.assertEqual(ollama_llm.model, "gemma4:e4b")

    def test_lancedb_index_and_hybrid_no_deadlock(self) -> None:
        from app.index.lancedb_index import LanceDBFrameIndex

        with tempfile.TemporaryDirectory() as tmp:
            idx = LanceDBFrameIndex(db_path=Path(tmp) / "lance", vec_dim=3)
            try:
                idx.upsert_frame(
                    FrameRecord(
                        video="clip_a.mp4",
                        frame_index=0,
                        timestamp_sec=0.0,
                        timestamp="00:00:00.00",
                        caption="White truck parked near gate",
                        backend="dummy",
                        model="dummy",
                        objects=[{"label": "truck", "bbox": [0, 0, 10, 10]}],
                        embedding=[1.0, 0.0, 0.0],
                    )
                )
                # Same frame_index=0 in a second video, plus apostrophe in filename
                idx.upsert_frame(
                    FrameRecord(
                        video="bob's_clip.mp4",
                        frame_index=0,
                        timestamp_sec=0.0,
                        timestamp="00:00:00.00",
                        caption="Person walking near fence",
                        backend="dummy",
                        model="dummy",
                        objects=[{"label": "person", "bbox": [0, 0, 10, 10]}],
                        embedding=[0.0, 1.0, 0.0],
                    )
                )
                self.assertEqual(idx.count(), 2)
                self.assertEqual(idx.count("bob's_clip.mp4"), 1)
                self.assertEqual(len(idx.query_object("truck")), 1)
                self.assertEqual(len(idx.query_time(video="clip_a.mp4")), 1)

                # Semantic search filtered by object_label must not return unrelated video
                sem = idx.query_semantic([0.0, 1.0, 0.0], top_k=5, object_label="truck")
                self.assertEqual([r["video"] for r in sem], ["clip_a.mp4"])

                # Force FTS exception to verify fallback LIKE scan does not deadlock
                with patch.object(idx._tbl, "search", side_effect=[RuntimeError("fts"), idx._tbl.search()]):
                    fts = idx.query_fts("truck", top_k=5)
                self.assertEqual(len(fts), 1)

                # Hybrid across both videos with colliding frame_index=0
                hybrid = idx.query_hybrid("truck person", query_embedding=[0.7, 0.7, 0.0], top_k=5)
                self.assertEqual({r["video"] for r in hybrid}, {"clip_a.mp4", "bob's_clip.mp4"})
            finally:
                idx.close()

    def test_job_manager_cancel_conflict_and_error(self) -> None:
        import threading
        from app.jobs import JobConflict, JobManager

        jm = JobManager()
        started = threading.Event()
        release = threading.Event()

        def slow_caption(**kwargs):
            started.set()
            release.wait(timeout=2.0)
            return []

        with patch("app.jobs.caption_video", side_effect=slow_caption):
            job1 = jm.create({"video_path": "x.mp4"})
            self.assertTrue(started.wait(timeout=2.0))
            with self.assertRaises(JobConflict):
                jm.create({"video_path": "y.mp4"})
            release.set()
            # Wait for job1 to finish
            for _ in range(50):
                if job1.status == "done":
                    break
                threading.Event().wait(0.02)
            self.assertEqual(job1.status, "done")

        with patch("app.jobs.caption_video", side_effect=RuntimeError("boom")):
            job2 = jm.create({"video_path": "z.mp4"})
            for _ in range(50):
                if job2.status == "error":
                    break
                threading.Event().wait(0.02)
            self.assertEqual(job2.status, "error")
            self.assertEqual(job2.error, "boom")

    def test_vlm_parse_answer_and_frame_store(self) -> None:
        from app.vlm.answer import parse_answer
        from app.vlm.ask import ask_at
        from app.vlm.frames import FrameStore

        parsed = parse_answer('prefix {"answer": "2 cars", "evidence": "white sedan", "confidence": 0.9, "unclear": "false"}')
        self.assertTrue(parsed.parsed)
        self.assertEqual(parsed.answer, "2 cars")
        self.assertEqual(parsed.evidence, ["white sedan"])
        self.assertFalse(parsed.unclear)

        fallback = parse_answer("plain text response")
        self.assertFalse(fallback.parsed)
        self.assertEqual(fallback.answer, "plain text response")

        class _DummyAskVLM:
            name = "dummy-vlm"
            supports_ask = True

            def ask(self, image, prompt, max_new_tokens=None):
                return CaptionResult(
                    caption='{"answer": "1 truck", "evidence": ["red truck"], "confidence": 0.85, "unclear": false}',
                    backend="dummy-vlm",
                    model="dummy-vlm-1",
                )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            video_path = tmp_dir / "v.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(video_path), fourcc, 10.0, (64, 48))
            for _ in range(5):
                writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
            writer.release()

            store = FrameStore(video_path, root=tmp_dir / "frames")
            ref = store.resolve(0.2)
            self.assertTrue(ref.path.exists())

            with (
                patch("app.vlm.ask.get_frame_store", return_value=store),
                patch("app.vlm.ask.get_captioner", return_value=_DummyAskVLM()),
            ):
                res = ask_at(video_path, "What is here?", 0.2, backend="dummy-vlm")
            self.assertEqual(res["answer"], "1 truck")
            self.assertTrue(res["parsed"])

    def test_agent_chat_and_shared_checkpointer(self) -> None:
        from types import SimpleNamespace
        from app.agent import agent as agent_mod

        fake_msg = SimpleNamespace(
            content="There is 1 truck.",
            tool_calls=[{"name": "find_object", "args": {"label": "truck"}}],
        )

        class _FakeGraph:
            def invoke(self, payload, config):
                return {"messages": [fake_msg]}

        with patch.object(agent_mod, "get_agent", return_value=_FakeGraph()):
            out = agent_mod.chat("Any trucks?", session_id="s1", provider="cerebras", model="llama-3.3-70b")
        self.assertEqual(out["answer"], "There is 1 truck.")
        self.assertEqual(out["provider"], "cerebras")
        self.assertEqual(out["tool_calls"][0]["name"], "find_object")

    def test_remote_vlm_backends_registered_and_callable(self) -> None:
        from PIL import Image
        from app.captioning import available_backends, create_captioner
        from app.config import ASK_BACKENDS

        for name in ("gemini", "openrouter", "groq", "nvidia"):
            self.assertIn(name, available_backends())
            self.assertIn(name, ASK_BACKENDS)

        client = TestClient(app_mod.app)
        models_resp = client.get("/models")
        self.assertEqual(models_resp.status_code, 200)
        self.assertIn("gemini", models_resp.json()["ask_backends"])
        self.assertIn("openrouter", models_resp.json()["caption_backends"])

        img = Image.new("RGB", (16, 16), color="white")
        gem = create_captioner("gemini")
        with patch.object(gem, "load"), patch.object(gem, "_infer", return_value="2 white cars"):
            gem.model = object()
            res = gem.ask(img, "How many white cars?")
        self.assertEqual(res.caption, "2 white cars")
        self.assertEqual(res.backend, "gemini")


if __name__ == "__main__":
    unittest.main()
