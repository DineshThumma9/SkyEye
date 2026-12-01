"""Drone telemetry loading, simulation, and timestamp pairing (FR-1)."""

from __future__ import annotations

import json
import math
from bisect import bisect_left
from dataclasses import asdict, dataclass
from pathlib import Path

DEFAULT_ZONES = ("main_gate", "driveway", "garage", "perimeter")


@dataclass(frozen=True)
class TelemetryPoint:
    timestamp_sec: float
    lat: float
    lon: float
    altitude: float
    zone: str | None = None
    heading: float = 0.0
    speed_mps: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def load_telemetry(path: str | Path) -> list[TelemetryPoint]:
    """Load telemetry points from a JSON array or JSONL file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"telemetry file not found: {file_path}")

    raw = file_path.read_text(encoding="utf-8").strip()
    if not raw:
        return []

    if raw.startswith("["):
        items = json.loads(raw)
    else:
        items = [json.loads(line) for line in raw.splitlines() if line.strip()]

    if not isinstance(items, list):
        raise ValueError("telemetry JSON must be an array of objects or JSONL lines")

    points: list[TelemetryPoint] = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("each telemetry entry must be a JSON object")
        ts = float(item["timestamp_sec"])
        lat = float(item["lat"])
        lon = float(item["lon"])
        alt = float(item.get("altitude", 18.0))
        heading = float(item.get("heading", 0.0))
        speed = float(item.get("speed_mps", 0.0))
        if not all(math.isfinite(v) for v in (ts, lat, lon, alt, heading, speed)):
            raise ValueError("telemetry coordinates and timestamps must be finite numbers")
        if not (-90.0 <= lat <= 90.0) or not (-180.0 <= lon <= 180.0):
            raise ValueError(f"telemetry coordinates out of range: lat={lat}, lon={lon}")
        points.append(
            TelemetryPoint(
                timestamp_sec=ts,
                lat=lat,
                lon=lon,
                altitude=alt,
                zone=str(item["zone"]) if item.get("zone") else None,
                heading=heading,
                speed_mps=speed,
            )
        )
    points.sort(key=lambda p: p.timestamp_sec)
    return points


def generate_telemetry(
    duration_sec: float,
    step_sec: float = 1.0,
    base_lat: float = 18.5204,
    base_lon: float = 73.8567,
    altitude: float = 18.0,
    zones: tuple[str, ...] | None = None,
) -> list[TelemetryPoint]:
    """Generate deterministic simulated patrol telemetry.

    Leaves `zone` as None unless `zones` is explicitly provided so unmapped
    footage does not receive fabricated property zone labels.
    """
    if step_sec <= 0:
        raise ValueError("step_sec must be > 0")

    total = max(0.0, float(duration_sec))
    count = max(1, int(math.floor(total / step_sec)) + 1)
    points: list[TelemetryPoint] = []

    for i in range(count):
        ts = round(i * step_sec, 3)
        angle = (i * 0.25) % (2 * math.pi)
        zone = (
            zones[(i // max(1, count // len(zones))) % len(zones)]
            if zones
            else None
        )
        lat = round(base_lat + 0.00025 * math.sin(angle), 6)
        lon = round(base_lon + 0.00025 * math.cos(angle), 6)
        alt = round(altitude + 0.8 * math.sin(angle * 2), 2)
        heading = round(math.degrees(angle) % 360.0, 1)
        speed = round(2.5 + 0.5 * abs(math.cos(angle)), 2)
        points.append(
            TelemetryPoint(
                timestamp_sec=ts,
                lat=lat,
                lon=lon,
                altitude=alt,
                zone=zone,
                heading=heading,
                speed_mps=speed,
            )
        )
    return points


def pair_telemetry(
    timestamp_sec: float,
    points: list[TelemetryPoint],
) -> TelemetryPoint | None:
    """Return the telemetry point nearest to `timestamp_sec`."""
    if not points:
        return None

    times = [p.timestamp_sec for p in points]
    idx = bisect_left(times, timestamp_sec)
    if idx == 0:
        return points[0]
    if idx >= len(points):
        return points[-1]

    before = points[idx - 1]
    after = points[idx]
    if abs(timestamp_sec - before.timestamp_sec) <= abs(
        after.timestamp_sec - timestamp_sec
    ):
        return before
    return after
