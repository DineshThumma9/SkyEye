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
                ):
                    rows = service_mod.caption_video(
                        video_path=video_path,
                        interval=2.0,
                        motion_threshold=0.05,
                        min_gap_sec=0.5,
                        motion_check_every=1,
                        output=out_path,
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


if __name__ == "__main__":
    unittest.main()
