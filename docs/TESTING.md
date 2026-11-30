# SkyEye — Testing & Verification Documentation

This document details how SkyEye is validated across unit/integration tests, scalability benchmarks, geospatial proximity verification, and model accuracy comparisons.

---

## 1. Automated Test Suite (`backend/tests/`)

Run the full automated suite from `backend/`:

```bash
cd backend
.venv/bin/python -m unittest discover -s tests -v
```

**Latest Verified Result:** `27/27 tests passed` (`OK`, ~1.9s) across `test_pipeline.py` (16 unit/component tests) and `test_assignment_suite.py` (11 integration, geospatial, and edge-case tests).

### Test Coverage Matrix

| Test Method | Component Verified | Scenario / Assertion |
|---|---|---|
| `test_telemetry_generate_load_and_pair` | `telemetry.py` | Deterministic telemetry generation, JSON/JSONL loading, and nearest-timestamp frame pairing |
| `test_sqlite_index_queries` | `sqlite_index.py` | Upsert, `query_time`, `query_object`, `query_semantic`, `query_fts`, and `query_hybrid` (RRF) |
| `test_lancedb_index_and_hybrid_no_deadlock` | `lancedb_index.py` | LanceDB batch upsert, hybrid search, and concurrent read/write deadlock prevention |
| `test_video_counts_and_full_video_summaries` | `index` + `tools.py` | Uncapped `video_counts()` and evenly-spaced `_sample_captions()` across full clip duration |
| `test_hybrid_interval_or_motion_and_configurable_interval` | `service.py` | Hybrid sampler triggers on interval OR motion spike; emits `High movement` alert |
| `test_optional_yolo_detection_in_caption_loop` | `service.py` + `yolo` | Optional YOLOv8 object detection runs inside the captioning loop and persists bounding boxes |
| `test_events_drone_rules_and_agent_tools` | `events/` + `tools.py` | Event extraction and `AlertRuleEngine` rules (`restricted_zone`, `sustained_presence`, `repeat_sighting`, `person_vehicle_proximity`, `motion_activity`) + `get_events`/`get_alerts` tools |
| `test_anti_hallucination_guards` | `telemetry.py` + `tools.py` | Unmapped footage keeps `zone=None` (no fabricated zone labels) and empty queries return safe fallbacks |
| `test_vlm_parse_answer_and_frame_store` | `vlm/` | Structured JSON parsing and `FrameStore` caching for `inspect_frame` |
| `test_agent_provider_registry_and_build` | `agent/` | Multi-provider registry (`groq`, `cerebras`, `nvidia`, `ollama`, `openrouter`, etc.) |
| `test_agent_chat_and_shared_checkpointer` | `agent/` | Shared `InMemorySaver` checkpointer preserves context across provider switches |
| `test_ollama_load_sets_model_and_shared_helpers` | `captioning/ollama` | Ollama backend model loading and shared helper behavior |
| `test_remote_vlm_backends_registered_and_callable` | `captioning/` | Remote VLM backends registered and callable |
| `test_fastapi_health_and_index_routes` | `app.py` / `router.py` | `/health`, `/index/frames`, `/events`, `/alerts`, and `/videos` REST endpoints |
| `test_job_manager_cancel_conflict_and_error` | `jobs.py` | Single-active-job conflict (`409`), cancellation, and error propagation |
| `test_skyeye_cli_resolve_and_status` | `cli.py` | `skyeye status` and video path resolution |

### Assignment Integration, Geospatial & Edge-Case Suite (`test_assignment_suite.py`)

| Test Method | Component Verified | Scenario / Assertion |
|---|---|---|
| `test_rtree_query_nearby_radius_filters_and_sorting` | `sqlite_index.py` | R*Tree bounding box + Haversine distance filtering, `video` / `object_label` filters, and `(distance_m, timestamp_sec)` sorting |
| `test_rtree_upsert_overwrite_and_null_coords_cleanup` | `sqlite_index.py` | Updating a frame to `telemetry=None` removes stale coordinates from `frames_rtree` |
| `test_rtree_backfill_on_legacy_db` | `sqlite_index.py` | Opening an existing `index.db` without `frames_rtree` rows automatically backfills geospatial coordinates |
| `test_search_nearby_tool_and_non_spatial_backend_guard` | `tools.py` | `search_nearby` exposes `lat`/`lon`/`distance_m`, handles empty radius, and degrades gracefully on non-spatial backends |
| `test_restricted_zone_and_cooldown_suppression` | `events/rules.py` | `restricted_zone` fires at `main_gate`, suppresses duplicates within `cooldown_sec`, and re-fires after cooldown |
| `test_after_hours_boundary` | `events/rules.py` | `after_hours` fires for `hour=0, 4` and does not fire for `hour=5, 12` |
| `test_telemetry_edge_cases` | `telemetry.py` | `step_sec <= 0` raises `ValueError`, missing file raises `FileNotFoundError`, empty JSONL returns `[]`, `pair_telemetry` handles empty list |
| `test_inspect_frame_caches_per_video_and_timestamp` | `tools.py` | `(video, timestamp, question, backend)` cache prevents duplicate VLM `ask_at` calls and recursion loops |
| `test_find_object_get_timeline_and_ambiguous_video_error` | `tools.py` | `find_object`, `get_timeline`, and ambiguous video name error handling |
| `test_end_to_end_ingest_to_api_and_chat` | `service.py` + `router.py` | Real MP4 + telemetry -> `caption_video` -> `SQLiteFrameIndex` + `EventStore` -> `/index/frames`, `/events`, `/alerts`, `/index/search`, `/chat` |
| `test_sse_job_streaming_and_cancellation` | `jobs.py` + `router.py` | `POST /caption/jobs`, `GET /caption/jobs/{id}/stream` SSE `frame` delivery, and `POST /caption/jobs/{id}/cancel` |

---

## 2. Geospatial R*Tree Verification (`scripts/spatial_demo.py`)

Validates SQLite R*Tree spatial indexing (`frames_rtree`), Haversine distance filtering (`query_nearby`), and `AlertRuleEngine` without requiring a GPS-tagged video file:

```bash
cd backend
.venv/bin/python ../scripts/spatial_demo.py
```

**Observed Output:**
- Indexed `31` frames with simulated patrol telemetry (`generate_telemetry(duration_sec=30.0, step_sec=1.0, zones=DEFAULT_ZONES)`).
- Triggered `11` alerts covering `restricted_zone`, `sustained_presence`, `repeat_sighting`, `person_vehicle_proximity`, and `motion_activity`.
- `query_nearby(lat=18.5204, lon=73.8569, radius_m=30.0)` returned `17` matched frames sorted by exact `distance_m` (`5.27m` to `29.95m`), excluding frames on the far side of the patrol loop (`~47m`).

Supports optional `--telemetry <file.jsonl>`, `--images <dir>`, and `--ask "<question>"` to test live `agent.chat()` spatial reasoning via the `search_nearby` tool.

---

## 3. Scalability Benchmark (`scripts/scalability_test.py`)

Measures ingest throughput (frames/sec), query latency (time range, object, semantic vector, hybrid RRF), and event/alert evaluation time across dataset sizes `N = 100 → 500 → 1,000 → 5,000 → 10,000`:

```bash
cd backend
.venv/bin/python ../scripts/scalability_test.py --sizes 100,1000,5000
```

**Key Engineering Finding:** Initial unbatched per-frame inserts caused LanceDB to perform worse than SQLite at scale due to per-row index rebuild overhead. Switching to batched `upsert_frames` resolved the write amplification bottleneck.

---

## 4. Captioner & Hallucination Benchmark (`docs/CAPTION_COMPARISON.md`)

Evaluated 5 vision-language backends on an identical frame (`backend/dataset/drisyam.mp4`, frame 153 at `8.958s`, CPU-only 12 GB RAM) to test accuracy vs. latency and hallucination resistance ("does the frame show a laptop?"):

| Backend | Model | Hallucinated Laptop? | Cold Latency | Notes |
|---|---|---|---|---|
| `blip` | `Salesforce/blip-image-captioning-base` | **Yes (incorrect)** | 11.2 s | Fast, but monotonic captions and prone to hallucination |
| `florence2` | `microsoft/Florence-2-base` | No | 23.1 s | Best speed/detail balance; also supports `<OD>` (3.0 s) and `<OCR>` (3.0 s) |
| `smolvlm` | `HuggingFaceTB/SmolVLM-500M-Instruct` | No | 98.3 s | Accurate, higher CPU latency |
| `moondream2` | `vikhyatk/moondream2@2025-06-21` | No | 467.9 s | Rich detail, too slow on CPU for per-frame ingest |
| `qwen2vl` | `Qwen/Qwen-2-VL-2B-Instruct` | No | 1486.5 s | Used for on-demand `inspect_frame` VLM escalation |

To mitigate occasional Florence-2 object hallucinations without paying SmolVLM's latency cost, SkyEye pairs Florence-2 with a lightweight aerial **YOLOv8** model (`yolov8s-visdrone.pt`, ~22 MB) for fast, grounded object detection.

---

## 5. Frontend Build Verification

```bash
cd frontend
npm run build   # runs tsc -b && vite build
```

Verified clean TypeScript compilation and production bundle build (`0` errors).
