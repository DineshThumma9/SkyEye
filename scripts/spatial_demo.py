#!/usr/bin/env python3
"""
Standalone spatial indexing & alert verification script for SkyEye.

Demonstrates:
  1. Telemetry generation (or loading from --telemetry JSON/JSONL)
  2. SQLiteFrameIndex R*Tree spatial indexing + EventStore + AlertRuleEngine
     (triggering restricted_zone, sustained_presence, and repeat_sighting)
  3. Exact proximity search via query_nearby(lat, lon, radius_m)
  4. Optional live agent spatial inference via --ask

Usage
-----
  cd backend
  .venv/bin/python ../scripts/spatial_demo.py
  .venv/bin/python ../scripts/spatial_demo.py --telemetry path/to/tel.jsonl
  .venv/bin/python ../scripts/spatial_demo.py --ask "What vehicles were detected within 30m of the main gate?"
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Bootstrap — make sure backend/src is importable from anywhere
# ---------------------------------------------------------------------------
BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from src.app.events import AlertRuleEngine, EventStore, extract_events  # noqa: E402
from src.app.index import FrameRecord  # noqa: E402
from src.app.index.sqlite_index import SQLiteFrameIndex  # noqa: E402
from src.app.telemetry import DEFAULT_ZONES, TelemetryPoint, generate_telemetry, load_telemetry  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _build_synthetic_scene(i: int) -> tuple[str, list[dict[str, Any]], float]:
    """Return (caption, objects, motion_score) designed to exercise all alert rules."""
    if 0 <= i <= 11:
        # Continuous presence for 12s in main_gate/driveway -> restricted_zone + sustained_presence
        if i in (1, 2):
            return (
                "White pickup truck and person near the main gate entrance",
                [
                    {"label": "person", "confidence": 0.92, "bbox": [40, 60, 120, 220]},
                    {"label": "truck", "confidence": 0.90, "bbox": [140, 80, 320, 240]},
                ],
                0.08,
            )
        return (
            "Person walking along the perimeter fence",
            [{"label": "person", "confidence": 0.91, "bbox": [45, 65, 125, 225]}],
            0.05,
        )
    if 21 <= i <= 25:
        # Person returns after >=8s absence -> repeat_sighting; truck also near main_gate
        if i in (22, 23):
            return (
                "Delivery truck stopped near main gate with person nearby",
                [
                    {"label": "person", "confidence": 0.89, "bbox": [50, 70, 130, 230]},
                    {"label": "truck", "confidence": 0.93, "bbox": [150, 85, 340, 250]},
                ],
                0.15,
            )
        return (
            "Person re-entered main gate area",
            [{"label": "person", "confidence": 0.88, "bbox": [55, 75, 135, 235]}],
            0.06,
        )
    return ("Empty patrol corridor with no activity", [], 0.01)


def _load_image_paths(images_dir: Path | None) -> list[Path]:
    if images_dir is None:
        return []
    if not images_dir.is_dir():
        raise FileNotFoundError(f"images directory not found: {images_dir}")
    return sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def _format_ts(sec: float) -> str:
    total_ms = int(round(sec * 1000))
    s, ms = divmod(total_ms, 1000)
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms // 10:02d}"


def populate_demo_store(
    store: SQLiteFrameIndex,
    ev_store: EventStore,
    points: list[TelemetryPoint],
    video: str,
    images: list[Path],
) -> list[dict[str, Any]]:
    rule_engine = AlertRuleEngine()
    all_alerts: list[dict[str, Any]] = []

    for i, pt in enumerate(points):
        caption, objects, motion_score = _build_synthetic_scene(i)
        frame_path = str(images[i]) if i < len(images) else None
        if frame_path:
            caption = f"[{Path(frame_path).name}] {caption}"

        tel = pt.to_dict()
        ts_str = _format_ts(pt.timestamp_sec)
        rec = FrameRecord(
            video=video,
            frame_index=i,
            timestamp_sec=pt.timestamp_sec,
            timestamp=ts_str,
            frame_path=frame_path,
            caption=caption,
            backend="demo",
            model="synthetic-spatial-v1",
            trigger="interval",
            motion_score=motion_score,
            telemetry=tel,
            objects=objects,
        )
        store.upsert_frame(rec)

        row = {
            "video": video,
            "frame_index": i,
            "timestamp_sec": pt.timestamp_sec,
            "timestamp": ts_str,
            "caption": caption,
            "objects": objects,
            "telemetry": tel,
            "motion_score": motion_score,
            "trigger": "interval",
        }
        events = extract_events(row)
        if events:
            ev_store.record_events(events)
        alerts = rule_engine.evaluate(row, events)
        if alerts:
            ev_store.record_alerts(alerts)
            all_alerts.extend(alerts)

    return all_alerts


def main() -> None:
    parser = argparse.ArgumentParser(description="SkyEye spatial R*Tree & agent verification")
    parser.add_argument("--telemetry", type=Path, default=None, help="Optional JSON/JSONL telemetry file")
    parser.add_argument("--images", type=Path, default=None, help="Optional folder of frame images")
    parser.add_argument("--video", default="patrol_demo.mp4", help="Synthetic video name")
    parser.add_argument("--lat", type=float, default=18.5204, help="Query center latitude")
    parser.add_argument("--lon", type=float, default=73.8569, help="Query center longitude")
    parser.add_argument("--radius", type=float, default=30.0, help="Query radius in meters")
    parser.add_argument("--ask", type=str, default=None, help="Optional natural-language question for agent.chat()")
    args = parser.parse_args()

    points = (
        load_telemetry(args.telemetry)
        if args.telemetry
        else generate_telemetry(duration_sec=30.0, step_sec=1.0, zones=DEFAULT_ZONES)
    )
    images = _load_image_paths(args.images)

    with tempfile.TemporaryDirectory(prefix="skyeye_spatial_") as tmpdir:
        tmp = Path(tmpdir)
        store = SQLiteFrameIndex(db_path=tmp / "index.db")
        ev_store = EventStore(db_path=tmp / "events.db")
        try:
            alerts = populate_demo_store(store, ev_store, points, args.video, images)
            print(f"Indexed {store.count(args.video)} frames for {args.video!r}")

            rules_fired = sorted({al.get("rule") for al in alerts})
            print(f"\nTriggered {len(alerts)} alerts (rules: {', '.join(rules_fired) or 'none'}):")
            for al in alerts:
                print(
                    f"  - [{al.get('severity')}] {al.get('rule')} @ {al.get('timestamp')} "
                    f"zone={al.get('zone')}: {al.get('message')}"
                )

            hits = store.query_nearby(lat=args.lat, lon=args.lon, radius_m=args.radius, limit=25)
            print(f"\nquery_nearby(lat={args.lat}, lon={args.lon}, radius_m={args.radius}) -> {len(hits)} matches:")
            for hit in hits:
                tel = hit.get("telemetry") or {}
                labels = [o.get("label") for o in (hit.get("objects") or []) if o.get("label")]
                print(
                    f"  - {hit['timestamp']} | dist={hit['distance_m']:5.2f}m | "
                    f"zone={tel.get('zone')} | ({tel.get('lat')}, {tel.get('lon')}) | "
                    f"objects={labels} | {hit['caption']}"
                )

            if args.ask:
                from src.app.agent import agent as agent_mod
                from src.app.agent import tools as tools_mod

                orig_store = tools_mod._store
                orig_ev_store = tools_mod._event_store
                tools_mod._store = lambda: store
                tools_mod._event_store = lambda: ev_store
                try:
                    print(f"\nAgent query: {args.ask!r}")
                    resp = agent_mod.chat(args.ask, session_id="spatial-demo")
                    print(f"Tool calls: {resp.get('tool_calls')}")
                    print(f"Answer:\n{resp.get('answer')}")
                finally:
                    tools_mod._store = orig_store
                    tools_mod._event_store = orig_ev_store
        finally:
            store.close()
            ev_store.close()


if __name__ == "__main__":
    main()
