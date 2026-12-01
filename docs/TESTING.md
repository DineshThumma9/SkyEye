# SkyEye — Testing & Verification

This document describes what is tested, how to reproduce it, and what the results do and do not prove. It covers the 27-test automated suite, three representative test cases in detail, the spatial R*Tree demo, the scalability benchmark, and the frontend build check.

---

## 1. Quick start

Run the full backend suite from `backend/`:

```bash
cd backend
uv run python -m unittest discover -s tests -v
```

**Latest verified result:** `Ran 27 tests in 1.796s — OK`.

| Suite | Tests | Focus |
|---|---:|---|
| `backend/tests/test_pipeline.py` | 16 | Component and API behavior: telemetry, indexes, sampling, detection, alerts, agent registry, jobs, CLI |
| `backend/tests/test_assignment_suite.py` | 11 | Integration and edge cases: R*Tree, cooldowns, after-hours, caching, end-to-end ingest → API → chat, SSE |
| **Total** | **27** | |

No GPU, model download, or API key is required. The suite creates temporary SQLite/LanceDB stores and synthetic MP4 files, and replaces model inference with deterministic dummies.

---

## 2. What is real vs. mocked

The tests deliberately separate **orchestration correctness** from **model quality**. That makes the suite fast and repeatable, but it means a passing run does not prove that Florence-2 captioned a frame well.

| Real in tests | Mocked or synthetic |
|---|---|
| SQLite FTS5, R*Tree, vector search | Captioner/VLM inference (`_DummyCaptioner`) |
| LanceDB storage and hybrid query paths | Text and image embedders (`_DummyEmbedder`, `_DummyImageEmbedder`) |
| Telemetry generation, loading, pairing | Agent LLM calls in the end-to-end test (`agent_chat` patched) |
| `AlertRuleEngine` thresholds and cooldowns | Model weights and Hugging Face downloads |
| FastAPI routing via `TestClient` | Video content (solid-color frames written with OpenCV) |
| `JobManager`, SSE streaming, cancellation | Network providers and remote VLMs |

Model quality is covered separately by the caption benchmark in [`CAPTION_COMPARISON.md`](CAPTION_COMPARISON.md), not by the unit suite.

---

## 3. Three test cases in detail

These three cases were chosen because they exercise different failure modes: the full ingest-to-answer path, geometric correctness, and agent-side caching.

### Case 1 — End-to-end ingest → SQLite → REST → chat

**Test:** `EndToEndAppIntegrationTests.test_end_to_end_ingest_to_api_and_chat`

**Why it matters:** This is the closest automated equivalent of the demo. It proves that one caption pass produces data that is visible through every major API surface, including the agent hand-off.

**Setup:**

- Writes a 20-frame, 160×120 MP4 with OpenCV.
- Generates 3 telemetry points over 2 seconds.
- Runs `caption_video(interval=1.0, motion_threshold=0.0, detect=False)` with a dummy captioner, dummy embedders, a temporary `SQLiteFrameIndex`, and a temporary `EventStore`.
- Builds a FastAPI `TestClient` against the real app, patching only the store/embedder accessors.
- Patches `agent_chat` so the test verifies the HTTP contract without depending on a live LLM.

**Key assertions:**

```python
rows = service_mod.caption_video(...)
self.assertGreaterEqual(len(rows), 2)

self.assertEqual(frames_r.json()["count"], len(rows))
self.assertGreaterEqual(events_r.json()["count"], 2)
self.assertGreaterEqual(alerts_r.json()["count"], 1)
self.assertGreaterEqual(search_r.json()["count"], 1)

chat_r = client.post("/chat", json={"message": "Any trucks?", "session_id": "e2e"})
self.assertEqual(chat_r.status_code, 200)
self.assertEqual(chat_r.json()["tool_calls"][0]["name"], "search_frames")
```

**What it proves:**

- Sampling, captioning, telemetry pairing, event extraction, alert evaluation, and indexing run together in one pass.
- `/index/frames`, `/events`, `/alerts`, `/index/search`, and `/chat` all read the same persisted state.
- `/chat` returns a normal JSON body with a tool-call trace.

**What it does not prove:** that a real LLM chooses the right tool, or that Florence-2 produces a correct caption. Those are evaluated manually and in the caption benchmark.

Run it alone:

```bash
cd backend
uv run python -m unittest discover -s tests -v -k test_end_to_end_ingest_to_api_and_chat
```

---

### Case 2 — R*Tree radius filtering and distance ordering

**Test:** `SpatialGeospatialTests.test_rtree_query_nearby_radius_filters_and_sorting`

**Why it matters:** A spatial index can store coordinates and still return wrong results if the bounding-box prefilter is not followed by an exact distance check. This test catches that.

**Setup:** Four frames are inserted into an in-memory `SQLiteFrameIndex`:

| Frame | Video | Location | Distance from query |
|---|---|---|---|
| Truck at main gate | `patrol_a.mp4` | 18.5204, 73.85695 | ~5 m |
| Person near main gate | `patrol_a.mp4` | 18.5204, 73.85691 | ~8 m |
| Truck in another video | `patrol_b.mp4` | 18.52042, 73.85692 | ~8 m |
| Far perimeter fence | `patrol_a.mp4` | 18.5250, 73.8600 | far outside 30 m |

The query point is `18.5204, 73.8569` with a 30 m radius.

**Key assertions:**

```python
all_near = index.query_nearby(lat=18.5204, lon=73.8569, radius_m=30.0)
self.assertEqual(len(all_near), 3)
distances = [r["distance_m"] for r in all_near]
self.assertEqual(distances, sorted(distances))
self.assertTrue(all(d <= 30.0 for d in distances))

trucks_a = index.query_nearby(
    lat=18.5204, lon=73.8569, radius_m=30.0,
    video="patrol_a.mp4", object_label="truck",
)
self.assertEqual(len(trucks_a), 1)
self.assertEqual(trucks_a[0]["caption"], "Truck at main gate")
```

**What it proves:**

- The R*Tree bounding-box candidate set is filtered by exact Haversine distance.
- Results are sorted by distance, then timestamp.
- `video` and `object_label` filters compose with the radius query.
- Cross-video results are not accidentally merged.

Run it alone:

```bash
cd backend
uv run python -m unittest discover -s tests -v -k test_rtree_query_nearby_radius_filters_and_sorting
```

---

### Case 3 — `inspect_frame` cache prevents duplicate VLM calls

**Test:** `AgentToolsIntegrationTests.test_inspect_frame_caches_per_video_and_timestamp`

**Why it matters:** On CPU, a VLM call can take tens of seconds. If the agent retries the same frame with a slightly different timestamp format or question casing, it can loop until LangGraph hits its recursion limit. This test locks in the cache key behavior that prevents that.

**Setup:**

- Clears the module-level `_INSPECT_CACHE`.
- Patches `resolve_video` to return a temporary file.
- Patches `src.app.vlm.ask_at` with a counter and a fixed answer.
- Calls `inspect_frame` twice with semantically identical inputs:
  - `timestamp="00:05"` vs. `timestamp=5.0`
  - `question="How many trucks?"` vs. `" how many trucks? "`

**Key assertions:**

```python
r1 = agent_tools.inspect_frame.invoke(
    {"video": "cache_test.mp4", "timestamp": "00:05", "question": "How many trucks?"}
)
r2 = agent_tools.inspect_frame.invoke(
    {"video": "cache_test.mp4", "timestamp": 5.0, "question": " how many trucks? "}
)

self.assertEqual(calls, 1)
self.assertEqual(r1["answer"], "1 blue truck")
self.assertEqual(r2["answer"], "1 blue truck")
```

**What it proves:**

- The cache key normalizes timestamp formats and whitespace/case in the question.
- The second call returns the cached payload without invoking the VLM again.
- Repeated agent attempts cannot multiply slow inference calls.

**What it does not prove:** cache eviction under memory pressure. The cache is an `OrderedDict` bounded to 128 entries; this test covers the hit path, not eviction.

Run it alone:

```bash
cd backend
uv run python -m unittest discover -s tests -v -k test_inspect_frame_caches_per_video_and_timestamp
```

---

## 4. Full suite matrix

### `test_pipeline.py` — 16 tests

| Test | Verifies |
|---|---|
| `test_telemetry_generate_load_and_pair` | Deterministic telemetry generation, JSON/JSONL loading, nearest-timestamp pairing |
| `test_sqlite_index_queries` | Upsert plus time, object, semantic, FTS5, and hybrid RRF queries |
| `test_hybrid_interval_or_motion_and_configurable_interval` | Interval OR motion sampling, configurable interval, motion alert emission |
| `test_fastapi_health_and_index_routes` | `/health`, `/index/frames`, `/events`, `/alerts`, `/videos` |
| `test_skyeye_cli_resolve_and_status` | `skyeye status` and video path resolution |
| `test_anti_hallucination_guards` | `zone=None` for unmapped footage; safe empty-query fallbacks |
| `test_video_counts_and_full_video_summaries` | Uncapped video counts and evenly spaced caption sampling |
| `test_optional_yolo_detection_in_caption_loop` | Optional YOLO detection persists bounding boxes during ingest |
| `test_events_drone_rules_and_agent_tools` | Event extraction, five alert rules, `get_events`/`get_alerts` |
| `test_ollama_load_sets_model_and_shared_helpers` | Ollama backend model loading and shared helpers |
| `test_agent_provider_registry_and_build` | Provider registry and model construction |
| `test_lancedb_index_and_hybrid_no_deadlock` | LanceDB batch upsert, hybrid search, concurrent read/write safety |
| `test_job_manager_cancel_conflict_and_error` | Single-active-job conflict, cancellation, error propagation |
| `test_vlm_parse_answer_and_frame_store` | Structured answer parsing and frame-store caching |
| `test_agent_chat_and_shared_checkpointer` | Shared `InMemorySaver` preserves context across provider switches |
| `test_remote_vlm_backends_registered_and_callable` | Remote VLM backends are registered and callable |

### `test_assignment_suite.py` — 11 tests

| Test | Verifies |
|---|---|
| `test_rtree_query_nearby_radius_filters_and_sorting` | R*Tree + Haversine radius filtering, filters, distance ordering |
| `test_rtree_upsert_overwrite_and_null_coords_cleanup` | Removing telemetry also removes stale R*Tree coordinates |
| `test_rtree_backfill_on_legacy_db` | Existing database without R*Tree rows is backfilled on open |
| `test_search_nearby_tool_and_non_spatial_backend_guard` | `search_nearby` output fields, empty radius, non-spatial backend fallback |
| `test_restricted_zone_and_cooldown_suppression` | Restricted-zone firing, cooldown suppression, re-fire after cooldown |
| `test_after_hours_boundary` | `after_hours` fires at 00:00–04:59 and not at 05:00 or midday |
| `test_telemetry_edge_cases` | Invalid step, missing file, empty JSONL, empty pairing |
| `test_inspect_frame_caches_per_video_and_timestamp` | Cache hit across timestamp formats and question whitespace |
| `test_find_object_get_timeline_and_ambiguous_video_error` | Object lookup, timeline lookup, ambiguous video-name error |
| `test_end_to_end_ingest_to_api_and_chat` | Ingest → index/events/alerts → REST → chat tool trace |
| `test_sse_job_streaming_and_cancellation` | Job creation, SSE `frame` event delivery, cancellation |

---

## 5. Spatial R*Tree demo

**Script:** `scripts/spatial_demo.py`

This validates the geospatial path without requiring GPS-tagged footage. It generates a deterministic 30-second patrol loop, indexes synthetic frames, runs the alert engine, and executes a radius query.

```bash
cd backend
uv run python ../scripts/spatial_demo.py
```

**Observed result (latest run):**

```text
Indexed 31 frames for 'patrol_demo.mp4'
Triggered 11 alerts (rules: motion_activity, person_vehicle_proximity,
repeat_sighting, restricted_zone, sustained_presence)
query_nearby(lat=18.5204, lon=73.8569, radius_m=30.0) -> 17 matches
  - 00:00:00.00 | dist= 5.27m | zone=main_gate | objects=['person']
  - 00:00:25.00 | dist= 5.35m | zone=perimeter | objects=['person']
  ...
  - 00:00:20.00 | dist=29.95m | zone=garage | objects=[]
```

**What it demonstrates:**

- 31 frames written to a temporary `SQLiteFrameIndex`.
- 11 alerts across 5 rule types.
- 17 frames inside a 30 m radius, ordered by Haversine distance from 5.27 m to 29.95 m.
- Far-side frames around 44 m are correctly excluded.

**Optional arguments:**

```bash
uv run python ../scripts/spatial_demo.py \
  --telemetry path/to/telemetry.jsonl \
  --images path/to/frames/ \
  --lat 18.5204 --lon 73.8569 --radius 30 \
  --ask "Which alerts happened near the main gate?"
```

`--ask` runs `agent.chat()` and therefore needs a configured LLM provider. The default run needs none.

Note: the demo writes to temporary databases that are deleted when it exits. Production events and alerts live in `backend/data/index.db`, not in a separate `events.db`.

---

## 6. Scalability benchmark

**Script:** `scripts/scalability_test.py`

The benchmark measures three things the assignment rubric cares about:

1. **Ingest throughput** — frames/second and ms/frame.
2. **Event/alert volume** — how many events and alerts are produced per frame.
3. **Query latency** — median over repeated runs for time-range, object, semantic, hybrid RRF, events, and alerts.

```bash
cd backend
uv run python ../scripts/scalability_test.py \
  --sizes 100,500,1000,5000,10000 \
  --backends sqlite,lancedb \
  --query-runs 5 \
  --out ../results/scale.json
```

Defaults: sizes `100,500,1000,5000,10000`, backend `sqlite`, 5 query repetitions.

### Example run at N = 100

This is a correctness/smoke run, not a performance verdict. It shows the harness output format and the small-dataset overhead of LanceDB.

| Metric | SQLite | LanceDB |
|---|---:|---:|
| Ingest | 635.8 fps / 1.57 ms per frame | 91.5 fps / 10.93 ms per frame |
| Time-range query | 1.2 ms | 30.1 ms |
| Object query | 0.7 ms | 23.3 ms |
| Semantic query | 3.0 ms | 34.5 ms |
| Hybrid RRF query | 5.4 ms | 68.8 ms |
| Events query | 0.3 ms | 0.1 ms |
| Alerts query | 0.3 ms | 0.2 ms |
| Events / alerts logged | 20 / 38 | 20 / 38 |

**Interpretation:** at 100 frames, SQLite wins because LanceDB pays process startup, table creation, and fragment overhead on every run. The interesting comparison is at 5,000–10,000 frames, which is why the script accepts a size list.

### Engineering finding: batch LanceDB writes

The original LanceDB path inserted one frame at a time. Each insert created or rewrote table fragments, so write amplification made LanceDB slower than SQLite as N grew. Switching to batched `upsert_frames` calls (the ingest loop defaults to `batch_size=32`) removed that bottleneck and let LanceDB's native ANN path become competitive at larger sizes. The benchmark exists to keep that regression visible.

**Caveat:** results depend on CPU, disk, embedding backend, and whether embeddings are computed. The default run uses synthetic embeddings; it measures storage/query mechanics, not model latency.

---

## 7. Frontend build check

```bash
cd frontend
npm run build     # tsc -b && vite build
npm run lint      # oxlint
```

The production build compiles TypeScript, bundles the React app, and fails on type errors. Latest verified run completed cleanly with Vite 8.4 (2,624 modules transformed). This is a build/typecheck gate, not a browser end-to-end test.

---

## 8. Caption benchmark

Model accuracy is evaluated separately in [`CAPTION_COMPARISON.md`](CAPTION_COMPARISON.md): five backends on one identical frame, with a deliberate hallucination probe (“does the frame show a laptop?”).

Key roles in the current build:

- **Florence-2** — default ingest captioner; fastest detail/structure trade-off and the only tested backend that returns boxes and OCR.
- **SmolVLM-500M** — default on-demand `inspect_frame` VLM; slower than Florence-2 but accurate.
- **Qwen2-VL-2B** — optional high-detail backend, not the default.
- **YOLOv8s VisDrone** — independent aerial detection pass for grounded objects.

---

## 9. Known gaps

- No automated assertion on real caption quality or VLM answer correctness; those are benchmarked and reviewed manually.
- No GPU or multi-worker test. `JobManager` is single-process by design.
- No browser automation (Playwright/Cypress) for the React UI.
- No load test for concurrent uploads or multiple simultaneous chat sessions.
- The end-to-end test patches `agent_chat`; live provider/tool selection is not asserted.
- LanceDB coverage is functional, not a large-scale performance guarantee.

---

## 10. Reproducing from a clean clone

The 27 tests do **not** need the VIRAT dataset, YOLO weights, Ollama, or an LLM key:

```bash
git clone <repo-url> secdrone
cd secdrone/backend
uv sync
uv run python -m unittest discover -s tests -v
```

The demo and manual verification **do** need local assets:

```text
backend/dataset/<clip>.mp4
backend/models/yolov8s-visdrone.pt     # or run with --no-detect
```

See the [root README](../README.md) for model downloads and environment setup.
