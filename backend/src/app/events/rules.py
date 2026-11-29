"""Real-time drone-perspective alert rules evaluated per frame (FR-3)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .extractor import VEHICLE_LABELS


@dataclass(frozen=True)
class RuleConfig:
    """Thresholds for drone-perspective behavioral and conditional rules."""

    dwell_sec: float = 10.0
    repeat_gap_sec: float = 8.0
    motion_alert_threshold: float = 0.12
    cooldown_sec: float = 10.0
    restricted_zones: tuple[str, ...] = ("perimeter", "main_gate", "restricted")
    restricted_hours: tuple[int, int] = (0, 5)  # inclusive-exclusive: 00:00..04:59


@dataclass
class _TrackState:
    first_seen_sec: float
    last_seen_sec: float
    last_zone: str | None = None
    seen_episodes: int = 1
    in_frame: bool = True


class AlertRuleEngine:
    """Stateful per-frame rule evaluator for drone video streams."""

    def __init__(self, config: RuleConfig | None = None) -> None:
        self.config = config or RuleConfig()
        self._tracks: dict[tuple[str, str], _TrackState] = {}
        self._last_alert_sec: dict[tuple[str, str, str], float] = {}

    def _can_fire(self, video: str, rule: str, key: str, ts_sec: float) -> bool:
        prev = self._last_alert_sec.get((video, rule, key))
        if prev is not None and (ts_sec - prev) < self.config.cooldown_sec:
            return False
        self._last_alert_sec[(video, rule, key)] = ts_sec
        return True

    @staticmethod
    def _loc(zone: str | None) -> str:
        return f" at {zone}" if zone else ""

    def evaluate(
        self,
        row: dict[str, Any],
        events: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Evaluate all rules for the current frame and return triggered alerts."""
        video = str(row.get("video") or "")
        ts_sec = float(row.get("timestamp_sec") or 0.0)
        ts_str = str(row.get("timestamp") or "00:00:00.00")
        frame_index = int(row.get("frame_index") or 0)
        motion_score = float(row.get("motion_score") or 0.0)
        telemetry = row.get("telemetry") or {}
        zone = telemetry.get("zone") or None

        present = {ev["object_label"]: ev for ev in events}
        alerts: list[dict[str, Any]] = []

        # Mark absent tracks so repeat sightings can be detected when they return.
        for (trk_video, label), state in self._tracks.items():
            if trk_video == video and label not in present:
                state.in_frame = False

        for label, ev in present.items():
            key = (video, label)
            state = self._tracks.get(key)
            if state is None:
                self._tracks[key] = _TrackState(
                    first_seen_sec=ts_sec,
                    last_seen_sec=ts_sec,
                    last_zone=zone,
                )
            else:
                gap = ts_sec - state.last_seen_sec
                if not state.in_frame and gap >= self.config.repeat_gap_sec:
                    state.seen_episodes += 1
                    state.first_seen_sec = ts_sec
                    state.last_seen_sec = ts_sec
                    state.in_frame = True
                    if self._can_fire(video, "repeat_sighting", label, ts_sec):
                        alerts.append(
                            self._make_alert(
                                video=video,
                                frame_index=frame_index,
                                ts_sec=ts_sec,
                                ts_str=ts_str,
                                zone=zone,
                                rule="repeat_sighting",
                                severity="medium",
                                object_label=label,
                                message=(
                                    f"Repeat {label} sighting{self._loc(zone)} "
                                    f"(appearance #{state.seen_episodes}), {ts_str}"
                                ),
                            )
                        )
                else:
                    state.last_seen_sec = ts_sec
                    state.in_frame = True

                # 1. Sustained presence / loitering in drone view
                dwell = ts_sec - state.first_seen_sec
                if dwell >= self.config.dwell_sec and self._can_fire(
                    video, "sustained_presence", label, ts_sec
                ):
                    kind = "loitering" if label == "person" else "stationary"
                    severity = "high" if label == "person" else "medium"
                    alerts.append(
                        self._make_alert(
                            video=video,
                            frame_index=frame_index,
                            ts_sec=ts_sec,
                            ts_str=ts_str,
                            zone=zone,
                            rule="sustained_presence",
                            severity=severity,
                            object_label=label,
                            message=(
                                f"{label.capitalize()} {kind}{self._loc(zone)} "
                                f"for {dwell:.0f}s, {ts_str}"
                            ),
                        )
                    )

            # 2. High movement activity paired with a person or vehicle
            if (
                motion_score >= self.config.motion_alert_threshold
                and (label == "person" or label in VEHICLE_LABELS)
                and self._can_fire(video, "motion_activity", label, ts_sec)
            ):
                alerts.append(
                    self._make_alert(
                        video=video,
                        frame_index=frame_index,
                        ts_sec=ts_sec,
                        ts_str=ts_str,
                        zone=zone,
                        rule="motion_activity",
                        severity="low",
                        object_label=label,
                        message=(
                            f"High movement with {label}{self._loc(zone)} "
                            f"(motion={motion_score:.2f}), {ts_str}"
                        ),
                    )
                )

            # 3. Conditional zone / after-hours rules (only when telemetry supplies them)
            if zone and zone.lower() in self.config.restricted_zones:
                if (label == "person" or label in VEHICLE_LABELS) and self._can_fire(
                    video, "restricted_zone", f"{zone}:{label}", ts_sec
                ):
                    alerts.append(
                        self._make_alert(
                            video=video,
                            frame_index=frame_index,
                            ts_sec=ts_sec,
                            ts_str=ts_str,
                            zone=zone,
                            rule="restricted_zone",
                            severity="high",
                            object_label=label,
                            message=f"{label.capitalize()} detected at {zone}, {ts_str}",
                        )
                    )

            hour = telemetry.get("hour")
            if hour is not None:
                start_h, end_h = self.config.restricted_hours
                if start_h <= int(hour) < end_h and self._can_fire(
                    video, "after_hours", label, ts_sec
                ):
                    alerts.append(
                        self._make_alert(
                            video=video,
                            frame_index=frame_index,
                            ts_sec=ts_sec,
                            ts_str=ts_str,
                            zone=zone,
                            rule="after_hours",
                            severity="high",
                            object_label=label,
                            message=f"After-hours {label}{self._loc(zone)}, {ts_str}",
                        )
                    )

        # 4. Person + vehicle co-occurrence in the same frame
        vehicles_present = sorted(lbl for lbl in present if lbl in VEHICLE_LABELS)
        if "person" in present and vehicles_present:
            veh = vehicles_present[0]
            if self._can_fire(video, "person_vehicle_proximity", veh, ts_sec):
                alerts.append(
                    self._make_alert(
                        video=video,
                        frame_index=frame_index,
                        ts_sec=ts_sec,
                        ts_str=ts_str,
                        zone=zone,
                        rule="person_vehicle_proximity",
                        severity="medium",
                        object_label=f"person,{veh}",
                        message=f"Person near {veh}{self._loc(zone)}, {ts_str}",
                    )
                )

        return alerts

    @staticmethod
    def _make_alert(
        *,
        video: str,
        frame_index: int,
        ts_sec: float,
        ts_str: str,
        zone: str | None,
        rule: str,
        severity: str,
        object_label: str,
        message: str,
    ) -> dict[str, Any]:
        return {
            "video": video,
            "frame_index": frame_index,
            "timestamp_sec": ts_sec,
            "timestamp": ts_str,
            "zone": zone,
            "rule": rule,
            "severity": severity,
            "object_label": object_label,
            "message": message,
        }
