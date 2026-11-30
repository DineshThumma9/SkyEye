# Events, Real-Time Alerts & Optional YOLO Detection — Design

**Goal:** Satisfy `FR-2` (structured event logging), `FR-3` (real-time alert rules), `IR-2` (rolling event/alert context in the agent), and `IR-6` (grounded recommendations + 1-sentence summary) without slowing down or breaking the existing caption-only and Kaggle-ingested workflows.

---

## 1. Architecture & Data Flow

Inside `caption_video()` (`backend/src/app/service.py`), each sampled frame runs in a single pass:

```
sample frame (interval / motion)
  ├─► captioner.caption(image)          ──► caption text
  ├─► [optional] detector.detect(image) ──► objects [{"label", "confidence", "bbox"}]
  └─► pair_telemetry(ts)                ──► zone, lat, lon, alt
          │
          ▼
     build frame row ──► write JSONL + index frame (SQLite / LanceDB)
          │
          ▼
     events.process_frame(row)
       ├─► normalize objects (YOLO labels + caption keyword fallback)
       ├─► log structured Event(s) to SQLite `events` table
       └─► evaluate Rules (sliding window) ──► write Alert(s) + emit SSE `"alert"`
```

- **Why same-loop:** No second video decode pass; alerts fire as each frame is processed (`FR-3`), not only in batch at the end.
- **Why optional YOLO + caption fallback:** When `ultralytics` (`yolov8n`) is disabled or unavailable—or when ingesting pre-computed Kaggle JSONL captions where `objects == []`—a lightweight keyword/noun extractor maps caption mentions (`person`, `man`, `woman`, `truck`, `car`, `van`, `bicycle`, `motorcycle`, etc.) to normalized object labels so events and rules still work identically.

---

## 2. Components

### A. Optional Detector (`backend/src/app/vision/detector.py` or `captioning/detector.py`)
- Lazy-loads `ultralytics.YOLO(model_id)` (default `yolov8n.pt`) only when `detect=True`.
- Controlled via config (`DEFAULT_DETECT_OBJECTS=false`), CLI flag (`--detect`), and `CaptionRequest.detect: bool = False`.
- Returns `[{"label": str, "confidence": float, "bbox": [x1, y1, x2, y2]}]` filtered by confidence threshold (e.g. `0.35`).
- `bbox` is stored in JSONL/index for UI overlays, while `agent/tools.py` (`_slim`) continues stripping `bbox` so LLM context stays compact.

### B. Event & Rule Engine (`backend/src/app/events/`)
- **`extractor.py`**: Combines `row["objects"]` with normalized caption keywords (plus color/modifier phrases like `"yellow truck"`, `"blue ford f150"` when present) to produce structured `EventRecord` entries (`video`, `timestamp_sec`, `timestamp`, `zone`, `event_type`, `object_label`, `detail`, `frame_index`).
- **`rules.py`**: Configurable deterministic rules evaluated per frame using a per-video rolling state:
  1. **Loitering (`loitering`)**: `person` detected in the same `zone` across consecutive frames spanning `>= loiter_sec` (default e.g. `10s`, configurable for tests) → `"Person loitering at {zone}, {mm:ss}"`.
  2. **After-Hours / Midnight (`after_hours`)**: `person` or `vehicle` detected when simulated/wall-clock hour is in restricted window (e.g. `00:00–05:00`, or configurable `restricted_hours`) → `"After-hours {object} at {zone}, {mm:ss}"`.
  3. **Repeat Vehicle (`repeat_vehicle`)**: Same vehicle class/descriptor seen again after leaving or across distinct time windows/zones → `"Repeat vehicle ({detail}) spotted at {zone}, {mm:ss}"`.
  4. **Restricted Zone (`zone_intrusion`)**: Any `person` or `vehicle` in a flagged zone (e.g. `perimeter`).
- **`store.py`**: SQLite tables (`events`, `alerts`) alongside `index.db` (or in the same SQLite DB) with query methods by `video`, `zone`, `object_label`, `severity`, and `start_sec..end_sec`. Also supports backfilling/replaying an existing JSONL caption file (`replay_captions(jsonl_path)`) so Kaggle-ingested files immediately populate `events` and `alerts`.

### C. Agent Integration (`backend/src/app/agent/`)
- **New tools in `tools.py`**:
  - `get_events(video=None, zone=None, object_label=None, start_sec=None, end_sec=None, limit=20)`
  - `get_alerts(video=None, severity=None, limit=20)`
  - `summarize_video(video)` (returns timeline/event/alert stats so the agent can produce a grounded 1-sentence summary + recommendations).
- **Prompt update (`prompts.py`)**: Instruct SkyEye to check `get_alerts` / `get_events` for security/summary questions, cite `[video @ mm:ss | zone]`, and include `"Recommended action: ..."` whenever alerts or security-relevant events are present.
- **Multi-turn memory (`IR-2`)**: `InMemorySaver` already persists turn history per `session_id`; exposing `events` + `alerts` tools gives the agent rolling structured state across the entire video.

### D. API & QA Tests
- **API (`router.py`)**: Add `GET /events` and `GET /alerts` endpoints (with optional `video`, `zone`, `severity` filters) so the frontend and tests can query them directly.
- **QA (`tests/test_pipeline.py`, `FR-5`)**: Deterministic tests covering:
  - Truck event logged with zone + timestamp (`FR-2`)
  - Midnight / loitering alert triggered in real time (`FR-3`)
  - Repeat-vehicle detection across separated frames
  - Caption-keyword fallback when YOLO is off (`objects == []`)
  - Agent tool queries (`get_events`, `get_alerts`) and replay on real/sample JSONL.
