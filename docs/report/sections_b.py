#!/usr/bin/env python3
"""Sections 3–4 of the SkyEye report."""

from __future__ import annotations

import report_style as S


def section_ingestion(doc) -> None:
    S.h1(doc, "03", "Ingestion", "Sample less, ground more")
    S.lead(
        doc,
        "The ingest design is driven by one constraint: VLM inference is the expensive step. The pipeline "
        "spends model calls where they produce new evidence, and it grounds that evidence with telemetry "
        "and a detector.",
    )

    S.h2(doc, "3.1  Hybrid sampling")
    S.body(doc, "A frame is sampled when either condition is true:")
    S.bullet(
        doc,
        "**Interval heartbeat** — `ts - last_sampled_ts >= interval` (default `1.0 s`).",
    )
    S.bullet(
        doc,
        "**Motion gate** — the changed-pixel fraction between downscaled, blurred grayscale frames is at "
        "least `0.015`, provided `0.5 s` has elapsed since the last motion trigger.",
    )
    S.body(
        doc,
        "Motion is checked every second frame by default. Setting `motion_threshold=0` disables motion "
        "sampling for deterministic tests. Each sampled frame is resized so its longest side is at most "
        "640 px before captioning, which keeps CPU cost predictable without losing the detail needed for "
        "people and vehicles. The trigger is stored per frame as `interval` or `motion`.",
        before=2,
    )

    S.h2(doc, "3.2  Perception")
    S.body(doc, "Two perception paths run on every sampled frame:")
    S.bullet(
        doc,
        "**Florence-2** (`microsoft/Florence-2-base`) is the default captioner. It produces a natural-language "
        "caption and supports structured `<OD>` and `<OCR>` tasks.",
    )
    S.bullet(
        doc,
        "**YOLOv8s VisDrone** (`models/yolov8s-visdrone.pt`) is the default detector. It returns labels, "
        "confidence, and boxes for people and vehicles. Detection is on by default at confidence `0.50`.",
    )
    S.body(
        doc,
        "The captioner and detector are intentionally independent. Captions carry language and scene context; "
        "YOLO carries grounded object labels and boxes. `extract_events()` normalizes both into canonical "
        "classes: `person`, `truck`, `car`, `motorcycle`, `bicycle`, and `bus`. If detection is disabled, "
        "caption keywords are used as a fallback so events and rules still work.",
        before=2,
    )
    S.body(
        doc,
        "Embeddings are also part of perception. Text and image embeddings are computed separately, so a "
        "dedicated image embedder can replace the general model without a schema change. The default is "
        "Ollama `embeddinggemma-2:740m`; a Hugging Face embedder is available behind the same interface.",
    )

    S.table(
        doc,
        ["Setting", "Default", "Why"],
        [
            ["Captioner", "`florence2`", "Fast structured captions with boxes and OCR"],
            ["Inspect VLM", "`smolvlm`", "On-demand verification; swappable per request"],
            ["Detector", "`yolov8s-visdrone.pt`", "Aerial-tuned; confidence 0.50"],
            ["Embedder", "`embeddinggemma-2:740m`", "Local text and image embeddings"],
            ["Frame size", "640 px", "CPU/quality trade-off"],
            ["Index", "`sqlite`", "Single file with FTS5, R*Tree, and vectors"],
        ],
        widths=[1.2, 1.85, 3.95],
        number=3,
        caption="Runtime defaults. Every value is configurable through `backend/.env`; the table describes the tested configuration.",
        first_col_bold=True,
    )

    S.h2(doc, "3.3  Telemetry and zones")
    S.body(
        doc,
        "`telemetry.py` accepts a JSON array or JSONL file. Each frame is paired with the nearest telemetry "
        "point by timestamp using binary search. Latitude, longitude, altitude, and zone are stored on the "
        "frame; the full telemetry object is preserved as JSON.",
    )
    S.body(
        doc,
        "If no telemetry file is supplied, `generate_telemetry()` creates a deterministic patrol loop with "
        "`DEFAULT_ZONES = (main_gate, driveway, garage, perimeter)`. If zones are not supplied, `zone` remains "
        "`None`. That guard is deliberate: an alert or answer must not claim a location the data does not support.",
    )
    S.callout(
        doc,
        "Grounding rule",
        "No zone, no zone citation. The agent cites `[video @ mm:ss | zone]` only when the index has a zone; "
        "otherwise it cites `[video @ mm:ss]`. This is enforced in the prompt and backed by the data model.",
        fill=S.AMBER_PALE,
        edge=S.AMBER,
    )

    S.h2(doc, "3.4  Events and alerts")
    S.body(
        doc,
        "`extract_events()` writes one structured event per `(frame, canonical label)` with count, caption "
        "detail, motion score, and telemetry. The `AlertRuleEngine` is stateful for one ingest run and "
        "evaluates six deterministic rules.",
    )
    S.table(
        doc,
        ["Rule", "Trigger", "Severity"],
        [
            ["`restricted_zone`", "Person or vehicle in `perimeter`, `main_gate`, or `restricted`", "High"],
            ["`sustained_presence`", "Same label present for at least 10 s", "High for person; medium for vehicle"],
            ["`repeat_sighting`", "Label absent, then returns after at least 8 s", "Medium"],
            ["`person_vehicle_proximity`", "Person and any vehicle in the same frame", "Medium"],
            ["`motion_activity`", "Motion score at least 0.12 and person/vehicle present", "Low"],
            ["`after_hours`", "Local hour in [00:00, 05:00) and an object is present", "High"],
        ],
        widths=[1.8, 3.75, 1.45],
        number=4,
        caption="The six alert rules. Cooldowns are 10 s per `(video, rule, object key)`, so a persistent condition does not produce one alert per frame.",
        first_col_bold=True,
        font_size=7.6,
    )
    S.body(
        doc,
        "Cooldowns are tracked per `(video, rule, object key)`, so a persistent condition produces a small "
        "number of alerts rather than one per frame. Alerts are written to SQLite and emitted over SSE as "
        "they fire. Rule messages include the timestamp and zone, e.g. `Person loitering at driveway for 10s`.",
    )

    S.h2(doc, "3.5  Persistence and batching")
    S.body(
        doc,
        "The loop accumulates frame records and flushes them in batches. Each flush embeds captions, embeds "
        "images when an image embedder is configured, and calls `index.upsert_frames(records)` once. SQLite "
        "uses one transaction and per-frame upserts. LanceDB deletes conflicting `(video, frame_index)` rows "
        "and appends the batch, avoiding a fragment rewrite per row.",
    )
    S.body(doc, "Artifacts written per video:")
    S.bullet(doc, "`backend/data/captions/<video>_<backend>_captions.jsonl` — one row per sampled frame.")
    S.bullet(doc, "`backend/data/index.db` — frames, objects, FTS, R*Tree, embeddings, events, alerts.")
    S.bullet(doc, "`backend/data/frames/<video>/` — JPEGs and `frames.jsonl`, created lazily when a VLM needs a frame.")
    S.bullet(doc, "`backend/data/uploads/` — videos and telemetry uploaded through the API.")


def section_storage(doc) -> None:
    S.h1(doc, "04", "Storage & retrieval", "One file, four ways to find a frame")
    S.lead(
        doc,
        "SQLite is the default because it keeps lexical, semantic, spatial, and structured retrieval in one "
        "inspectable file. Each retrieval primitive has a narrow contract, and the agent composes them.",
    )

    S.h2(doc, "4.1  Schema")
    S.table(
        doc,
        ["Table", "What it stores", "Used by"],
        [
            ["`frames`", "Caption, timestamp, telemetry, motion, objects JSON, text/image embeddings", "Timeline, semantic, hybrid, summaries"],
            ["`frame_objects`", "Normalized label and bbox per object", "Object lookup"],
            ["`frames_fts`", "FTS5 over caption, zone, and object labels", "BM25 keyword search"],
            ["`frames_rtree`", "Point bounding box per frame", "Radius prefilter"],
            ["`events`", "Structured detections with zone, time, and count", "Event queries, summaries"],
            ["`alerts`", "Rule firings with severity and message", "Alert triage, summaries"],
        ],
        widths=[1.15, 3.7, 2.15],
        number=5,
        caption="The SQLite system of record. `events` and `alerts` live in the same `index.db`; there is no active `events.db`.",
        first_col_bold=True,
    )
    S.body(
        doc,
        "`frames` has `UNIQUE(video, frame_index)`. Telemetry and objects are stored both as JSON and as "
        "normalized columns, so filters stay fast without losing the original record. `frames_rtree` stores "
        "each point as a degenerate bounding box (`min=max`), which makes it a candidate generator rather "
        "than the final answer.",
    )

    S.h2(doc, "4.2  Retrieval primitives")
    S.table(
        doc,
        ["Method", "Backend", "Used by", "Behavior"],
        [
            ["`query_time`", "SQLite / LanceDB", "`get_timeline`, `summarize_video`, `/index/frames`", "Filter by video/time/zone; ordered by video then timestamp"],
            ["`query_object`", "SQLite / LanceDB", "`find_object`", "Label lookup in `frame_objects`, caption fallback"],
            ["`query_fts`", "SQLite / LanceDB", "Internal", "FTS5 BM25 keyword search"],
            ["`query_semantic`", "SQLite / LanceDB", "`search_frames`, `/index/search`", "Normalized cosine over text or image vectors"],
            ["`query_hybrid`", "Base class", "`search_frames`", "RRF fusion of FTS and vector candidates, `k=60`"],
            ["`query_nearby`", "SQLite only", "`search_nearby`", "R*Tree candidates plus exact Haversine, sorted by distance"],
        ],
        widths=[1.15, 1.15, 2.05, 2.65],
        number=6,
        caption="Retrieval primitives. The agent composes these rather than issuing free-form SQL.",
        first_col_bold=True,
    )
    S.body(
        doc,
        "`query_hybrid` retrieves `max(top_k * 3, 15)` candidates from each retriever, assigns "
        "`1 / (60 + rank + 1)`, sums per `(video, frame_index)`, and returns the top-k. If the embedding call "
        "fails, `search_frames` still returns lexical matches. That degradation path matters: a missing Ollama "
        "process should not break chat.",
    )

    S.h2(doc, "4.3  SQLite vs LanceDB")
    S.table(
        doc,
        ["Concern", "SQLite", "LanceDB"],
        [
            ["Default", "Yes", "No"],
            ["Deployment", "Single file, zero infrastructure", "Embedded directory, columnar"],
            ["Lexical", "Native FTS5 BM25", "LanceDB FTS with fallback"],
            ["Vector", "NumPy cosine over BLOBs", "Native ANN"],
            ["Geospatial", "R*Tree + Haversine", "Not implemented"],
            ["Write path", "Transactional upsert", "Batched delete + append"],
        ],
        widths=[1.35, 2.9, 2.75],
        number=7,
        caption="The two frame-index backends. SQLite is the tested default; LanceDB is the scale path.",
        first_col_bold=True,
    )
    S.body(
        doc,
        "SQLite is the default because it is inspectable, reproducible, and fast enough at prototype scale. "
        "LanceDB is the scale path; its write path only becomes competitive when batches are used. The "
        "benchmark in Section 8 keeps that regression visible.",
    )
