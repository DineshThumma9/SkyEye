"""Extract structured object/activity events from a captioned/detected frame."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

# Canonical object classes mapped from YOLO labels and caption nouns.
_CANONICAL_TERMS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("person", ("person", "people", "pedestrian", "pedestrians", "man", "woman", "men", "women", "walker")),
    ("truck", ("truck", "trucks", "pickup", "lorry", "semi", "van", "vans")),
    ("car", ("car", "cars", "sedan", "suv", "vehicle", "vehicles", "automobile")),
    ("motorcycle", ("motorcycle", "motorbike", "scooter")),
    ("bicycle", ("bicycle", "bike", "cyclist")),
    ("bus", ("bus", "buses")),
)

VEHICLE_LABELS = frozenset({"truck", "car", "motorcycle", "bicycle", "bus"})


def normalize_label(raw: str) -> str:
    """Normalize a raw detector label or noun to a canonical class."""
    token = raw.strip().lower()
    for canonical, aliases in _CANONICAL_TERMS:
        if token == canonical or token in aliases:
            return canonical
    return token


def _caption_labels(caption: str) -> list[str]:
    """Extract canonical object labels mentioned in a caption (fallback when YOLO is off)."""
    words = set(re.findall(r"[a-z0-9]+", (caption or "").lower()))
    found: list[str] = []
    for canonical, aliases in _CANONICAL_TERMS:
        if any(alias in words for alias in aliases):
            found.append(canonical)
    return found


def extract_events(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Build structured event dicts from a single frame row (FR-2).

    Uses YOLO detections in `row["objects"]` when present, and falls back to
    caption-keyword extraction so caption-only runs still produce events.
    """
    telemetry = row.get("telemetry") or {}
    zone = telemetry.get("zone") or None
    caption = str(row.get("caption") or "").strip()

    raw_objects = row.get("objects") or []
    counts: Counter[str] = Counter()
    for obj in raw_objects:
        if isinstance(obj, dict) and obj.get("label"):
            counts[normalize_label(str(obj["label"]))] += 1

    if not counts and caption:
        for label in _caption_labels(caption):
            counts[label] += 1

    if not counts:
        return []

    events: list[dict[str, Any]] = [] 
    for label, count in sorted(counts.items()):
        events.append(
            {
                "video": str(row.get("video") or ""),
                "frame_index": int(row.get("frame_index") or 0),
                "timestamp_sec": float(row.get("timestamp_sec") or 0.0),
                "timestamp": str(row.get("timestamp") or "00:00:00.00"),
                "zone": zone,
                "object_label": label,
                "count": count,
                "detail": caption[:240],
                "motion_score": float(row.get("motion_score") or 0.0),
                "lat": telemetry.get("lat"),
                "lon": telemetry.get("lon"),
                "altitude": telemetry.get("altitude"),
            }
        )
    return events
