# SkyEye — System Architecture

This is the as-built architecture for the current repository, not a design proposal. Defaults, paths, tool names, rules, and request behavior were verified against `backend/src/app/` before writing.

SkyEye is a drone security analyst: it ingests patrol video and telemetry once, persists grounded captions, objects, events, alerts, and embeddings, then answers questions over that index with a LangChain tool-calling agent. Heavy vision inference stays in the ingest path; interactive queries stay fast and escalate to a VLM only when necessary.

---

## 1. System at a glance

```mermaid
flowchart LR
    subgraph INGEST["Stage 1 — ingest once"]
        V["Drone video +<br/>GPS / altitude telemetry"] --> S["Hybrid sampler<br/>interval OR motion"]
        S --> P["Captioner + YOLOv8<br/>Florence-2 default"]
        P --> X["Event extractor +<br/>AlertRuleEngine"]
        P --> DB[("SQLite index.db<br/>frames · FTS5 · R*Tree<br/>vectors · events · alerts")]
        X --> DB
        S -. "progress" .-> JM["JobManager<br/>single worker + SSE"]
    end

    subgraph QUERY["Stage 2 — query"]
        U["React workspace<br/>or skyeye CLI"] --> API["FastAPI"]
        API --> A["LangChain agent<br/>9 tools"]
        A --> DB
        A -. "inspect_frame" .-> VLM["On-demand VLM<br/>SmolVLM default"]
        VLM -. "extract frame" .-> V
        A --> R["JSON answer +<br/>tool-call trace"]
        R --> U
    end
```

### Two-stage Video RAG

1. **Ingest once.** `caption_video()` samples frames, runs captioning and optional aerial detection, pairs telemetry, extracts events, evaluates alert rules, embeds captions/images in batches, and upserts frames into the index. The same pass writes the JSONL caption log and the SQLite database.
2. **Query the index.** The agent first uses lexical/semantic/time/object/event/spatial tools. `inspect_frame` is the only tool that runs a VLM during a chat, and its result is cached so repeated questions do not repeat inference.

The design keeps latency and cost bounded: a 10-minute video produces one indexing pass, while any number of questions can reuse the stored captions and events.

### Component responsibilities

| Layer | Module | Responsibility |
|---|---|---|
| API | `app.py`, `router.py` | REST endpoints, SSE caption streams, CORS |
| Ingest | `service.py` | Sampling, telemetry pairing, captioning, detection, batching, event/alert writes |
| Perception | `captioning/` | Captioner registry, VLM backends, YOLOv8 detector, model cache |
| Events | `events/` | Object extraction, stateful alert rules, SQLite event/alert store |
| Index | `index/` | `FrameIndex` interface, SQLite and LanceDB implementations, embedders |
| VLM queries | `vlm/` | Frame extraction cache, structured answer parsing, `ask_at` / `ask_image` |
| Agent | `agent/` | Model providers, 9 tools, system prompt, checkpointer, context middleware |
| Jobs | `jobs.py` | Single-worker thread pool, job state, SSE fan-out, cancellation |
| CLI | `cli.py` | Typer + Rich commands and interactive menu |
| UI | `frontend/` | React 19 + Zustand workspace, dashboard, video player, tool trace |

---

## 2. Request paths

### 2.1 Ingestion path

```mermaid
sequenceDiagram
    participant UI as React UI / CLI
    participant API as FastAPI
    participant JM as JobManager
    participant SVC as caption_video()
    participant IDX as SQLiteFrameIndex
    participant EV as EventStore

    UI->>API: POST /caption/jobs
    API->>JM: create(params)
    JM-->>UI: job_id
    UI->>API: GET /caption/jobs/{id}/stream
    JM->>SVC: run in 1-worker ThreadPoolExecutor
    loop sampled frame
        SVC->>SVC: motion gate -> caption + YOLO -> telemetry
        SVC->>SVC: extract_events + AlertRuleEngine
        SVC->>EV: record_events / record_alerts
        SVC->>IDX: batched upsert_frames + embeddings
        SVC-->>JM: status / progress / frame / alert
        JM-->>UI: SSE event
    end
    SVC-->>JM: status done
    JM-->>UI: SSE done
```

The synchronous `POST /caption` endpoint follows the same pipeline but returns the captions in the HTTP response.

### 2.2 Query path

```mermaid
sequenceDiagram
    participant UI as UI / CLI
    participant API as FastAPI /chat
    participant AG as get_agent(provider, model)
    participant T as 9 tools
    participant DB as index.db
    participant VLM as inspect_frame

    UI->>API: {message, session_id, provider?, model?, vlm_backend?}
    API->>AG: cached agent for (provider, model)
    AG->>AG: load thread history from shared InMemorySaver
    AG->>T: model selects one or more tools
    T->>DB: FTS / vector / time / object / events / alerts / R*Tree
    T-->>AG: compact evidence
    opt captions insufficient
        AG->>VLM: video + timestamp + question
        VLM-->>AG: cached or fresh VLM answer
    end
    AG-->>API: final message + tool calls
    API-->>UI: JSON {answer, provider, model, tool_calls, message_count}
```

`/chat` is a synchronous JSON request. It is not an SSE endpoint. Only caption-job progress uses Server-Sent Events.

---

## 3. Ingestion pipeline

### 3.1 Hybrid sampling

Frames are sampled when either condition is true:

- **Interval heartbeat** — `ts - last_sampled_ts >= interval` (default `1.0 s`).
- **Motion gate** — the changed-pixel fraction between downscaled, blurred grayscale frames is `>= motion_threshold` (default `0.015`), provided `min_gap_sec` (default `0.5 s`) has elapsed since the last motion trigger.

Motion is checked every `motion_check_every` frames (default `2`). Setting `motion_threshold=0` disables motion sampling, which is useful for deterministic tests. The trigger is stored per frame as `interval` or `motion`.

Each sampled frame is resized so its longest side is at most `default_max_side` (default `640 px`) before captioning. This is a compute/quality trade-off: enough detail for people and vehicles, far less CPU than full-resolution inference.

### 3.2 Telemetry and zones

`telemetry.py` accepts a JSON array or JSONL file. If no file is supplied, `generate_telemetry()` creates a deterministic patrol loop with `DEFAULT_ZONES = (main_gate, driveway, garage, perimeter)`.

Each frame is paired with the nearest telemetry point by timestamp using binary search. Coordinates and zone are stored on the frame record; the full telemetry object is preserved as JSON. If zones are not supplied, `zone` stays `None` rather than being invented. That guard is deliberate: alerts and answers must not claim a location the data does not support.

### 3.3 Perception

| Step | Default | Notes |
|---|---|---|
| Captioner | `florence2` (`microsoft/Florence-2-base`) | Fast structured captions; supports `<OD>` and `<OCR>` |
| On-demand VLM | `smolvlm` (`HuggingFaceTB/SmolVLM-500M-Instruct`) | Used by `inspect_frame` and `/ask` |
| Detector | YOLOv8s VisDrone (`models/yolov8s-visdrone.pt`) | Optional; `detect=true` by default, confidence `0.50` |
| Embedder | Ollama `embeddinggemma-2:740m` | Text and image embeddings; Hugging Face alternative |

The captioner and detector are independent. Caption output provides natural-language evidence; YOLO provides grounded labels and boxes. `extract_events()` normalizes both into canonical classes: `person`, `truck`, `car`, `motorcycle`, `bicycle`, `bus`. If detection is disabled, caption keywords are used as a fallback.

Other registered caption backends: `blip`, `moondream2`, `qwen2vl`, `smolvlm2`, `ollama`, `gemini`, `groq`, `nvidia`, `openrouter`. The Ollama backend defaults to `qwen2.5vl:7b`; it is not the default `inspect_frame` backend.

### 3.4 Events and alerts

`extract_events()` emits one structured event per `(frame, canonical label)` with count, caption detail, motion score, and telemetry. The `AlertRuleEngine` is stateful for the duration of one ingest run.

| Rule | Trigger | Severity | Cooldown |
|---|---|---|---|
| `sustained_presence` | Same label present for `>= 10 s` | high for person, medium for vehicle | 10 s |
| `repeat_sighting` | Label absent, then returns after `>= 8 s` | medium | 10 s |
| `motion_activity` | `motion_score >= 0.12` and person/vehicle present | low | 10 s |
| `restricted_zone` | Person/vehicle in `perimeter`, `main_gate`, or `restricted` | high | 10 s |
| `after_hours` | Local hour in `[00:00, 05:00)` and an object is present | high | 10 s |
| `person_vehicle_proximity` | Person and any vehicle in the same frame | medium | 10 s |

Cooldowns are tracked per `(video, rule, object key)`. Alerts are written to SQLite and emitted over SSE as they fire.

### 3.5 Persistence and batching

The ingest loop accumulates frame records and flushes them in batches (`batch_size=32` by default). Each flush:

1. Embeds the text representation of every caption.
2. Embeds the images when an image embedder is configured.
3. Calls `index.upsert_frames(records)` once for the batch.

Both SQLite and LanceDB implement `upsert_frames`. SQLite uses a transaction and per-frame upsert; LanceDB appends a batch after deleting conflicting `(video, frame_index)` rows, avoiding per-row fragment rewrites.

Artifacts written per video:

- `backend/data/captions/<video>_<backend>_captions.jsonl` — one row per sampled frame.
- `backend/data/index.db` — frames, objects, FTS, R*Tree, embeddings, events, alerts.
- `backend/data/frames/<video>/f000123.jpg` + `frames.jsonl` — extracted lazily when `inspect_frame` or `/ask` needs a frame.
- `backend/data/uploads/` — videos and telemetry uploaded through the API.

---

## 4. Storage and retrieval

### 4.1 SQLite schema

```mermaid
erDiagram
    FRAMES ||--o{ FRAME_OBJECTS : has
    FRAMES ||--|| FRAMES_FTS : "FTS5 row"
    FRAMES ||--|| FRAMES_RTREE : "R*Tree row"
    EVENTS }o..|| FRAMES : "derived from"
    ALERTS }o..|| FRAMES : "triggered at"

    FRAMES {
        int id PK
        text video
        int frame_index
        real timestamp_sec
        text caption
        real lat
        real lon
        real altitude
        text zone
        blob embedding
        blob image_embedding
        text trigger
        real motion_score
    }
    FRAME_OBJECTS {
        int id PK
        int frame_id FK
        text label
        text bbox_json
    }
    FRAMES_FTS {
        int frame_id
        text caption
        text zone
        text objects_text
    }
    FRAMES_RTREE {
        int frame_id
        real min_lon
        real max_lon
        real min_lat
        real max_lat
    }
    EVENTS {
        int id PK
        text video
        real timestamp_sec
        text zone
        text object_label
        int count
        real motion_score
    }
    ALERTS {
        int id PK
        text video
        real timestamp_sec
        text rule
        text severity
        text message
    }
```

Key properties:

- `frames` has `UNIQUE(video, frame_index)` and stores telemetry/objects as JSON plus normalized columns for filtering.
- `frames_fts` is an FTS5 table over caption, zone, and object labels.
- `frames_rtree` stores one point per frame as a degenerate bounding box (`min=max`), enabling radius candidate lookup.
- `events` and `alerts` live in the **same** `index.db`, not a separate `events.db`.
- WAL mode is enabled; a process-wide lock and a per-connection lock serialize writes.

### 4.2 Query primitives

| Method | Backend | Used by | Behavior |
|---|---|---|---|
| `query_time` | SQLite / LanceDB | `get_timeline`, `summarize_video`, `/index/frames` | Filter by video/time/zone, ordered by video then timestamp |
| `query_object` | SQLite / LanceDB | `find_object` | Filter by normalized label via `frame_objects` |
| `query_fts` | SQLite / LanceDB | internal | FTS5 BM25 keyword search; LanceDB has its own FTS path |
| `query_semantic` | SQLite / LanceDB | `search_frames`, `/index/search` | Cosine similarity over normalized vectors; supports text or image modality |
| `query_hybrid` | Base class | `search_frames` | Reciprocal Rank Fusion of FTS and vector results, `k=60` |
| `query_nearby` | SQLite only | `search_nearby` | R*Tree bounding-box candidates + exact Haversine filter, sorted by distance |

`query_hybrid` retrieves `max(top_k * 3, 15)` candidates from each retriever, assigns `1 / (60 + rank + 1)`, sums scores per `(video, frame_index)`, and returns the top-k. If the embedding call fails, `search_frames` degrades to lexical-only results.

### 4.3 SQLite vs LanceDB

| Concern | SQLite | LanceDB |
|---|---|---|
| Default | Yes | No |
| Deployment | Single file, zero infrastructure | Directory / embedded columnar store |
| Lexical | Native FTS5 BM25 | LanceDB FTS with fallback |
| Vector | NumPy cosine over BLOBs | Native ANN |
| Geospatial | R*Tree + Haversine | Not implemented; `search_nearby` returns a graceful message |
| Write path | Transactional upsert | Batched append after delete |

SQLite is the default because it is inspectable, reproducible, and fast enough at prototype scale. LanceDB is the scale path; batched writes are required to avoid fragment write amplification.

---

## 5. Agent architecture

### 5.1 Runtime composition

`agent/agent.py` builds LangChain's `create_agent` with:

```python
create_agent(
    model=build_model(provider, model),
    tools=TOOLS,
    system_prompt=SYSTEM_PROMPT,
    middleware=[
        ContextEditingMiddleware(
            edits=[ClearToolUsesEdit(trigger=4000, keep=3)],
            token_count_method="approximate",
        )
    ],
    checkpointer=_CHECKPOINTER,
    name="skyeye_analyst",
)
```

| Concern | Implementation |
|---|---|
| Agent cache | `_AGENTS[(provider, model)]`, protected by a lock |
| Conversation memory | One shared `InMemorySaver`, keyed by `thread_id=session_id` |
| Cross-provider continuity | The same checkpointer is reused when the provider/model changes |
| Context trimming | `ClearToolUsesEdit` triggers at ~4,000 tokens and keeps the 3 most recent tool uses |
| Recursion cap | `settings.agent_recursion_limit`, default `16` |
| Inspect backend per request | `ContextVar` set from `vlm_backend`, reset in `finally` |
| Response | `answer`, `session_id`, `provider`, `model`, `tool_calls`, `message_count` |

### 5.2 Model providers

`build_model(provider, model)` resolves the model name in this order: explicit request override → `AGENT_MODEL` → provider-specific setting → error. Agents are cached per provider/model pair; the model client is created when that agent is first built.

| Provider key | Default model setting | Notes |
|---|---|---|
| `groq` | `openai/gpt-oss-120b` | Default provider; requires `GROQ_API_KEY` |
| `ollama` | `gemma4:e4b` | Local; `OLLAMA_BASE_URL` default `http://localhost:11434` |
| `cerebras` | `CEREBRAS_MODEL` | Requires key |
| `nvidia` | `NVIDIA_MODEL` | IPv4-first workaround for NAT64/DNS |
| `openrouter` | `OPENROUTER_MODEL` | OpenAI-compatible endpoint |
| `gemini` | `GEMINI_MODEL` | Requires key |
| `mistral` | `MISTRAL_MODEL` | Requires key |
| `huggingface` | `HUGGINGFACE_MODEL` | Requires key |
| `cloudflare` | `CLOUDFLARE_MODEL` | Workers AI |

`agent_temperature` defaults to `0.0`, timeout to `60 s`, and max output tokens to `2048`.

### 5.3 System prompt contract

The system prompt enforces the behavior that makes the agent useful for security work:

- Ground every factual claim in tool output; never invent objects, people, timestamps, zones, or events.
- Cite only timestamps returned by tools, in the form `[video @ mm:ss | zone]`, or `[video @ mm:ss]` when no zone exists.
- Start with cheap index/event tools; use `inspect_frame` only when captions are insufficient.
- Call `inspect_frame` at most once per `(video, timestamp)`; never rephrase and retry the same frame.
- If tools return nothing relevant, say what is missing instead of guessing.
- Add a recommended action only when alerts or security-relevant observations exist.
- Keep answers to 3–6 sentences unless a summary or detailed timeline is requested.

### 5.4 Why the agent has a cache and a checkpointer

Two production issues drove these choices:

1. **Context growth.** A shared checkpointer preserves cross-video reasoning, but tool payloads accumulate. `ClearToolUsesEdit` trims older tool results while keeping the conversation thread.
2. **Recursion loops.** On CPU, VLM calls are slow. If `inspect_frame` timed out or returned `unclear=true`, the agent could retry the same frame until the recursion limit. The tool-level cache keyed by `(video filename, rounded timestamp, normalized question, backend)` breaks that loop. The cache is an `OrderedDict` bounded to 128 entries.

---

## 6. Agent tools

All nine tools are defined in `backend/src/app/agent/tools.py` and exported as `TOOLS`. They are video-agnostic: a video argument can be a path, filename, stem, or indexed name.

### 6.1 Shared tool contract

- **Video resolution.** Tools that accept a video name use `_resolve_video_name()`: filesystem via `resolve_video()`, then exact indexed names, then a unique stem, then a unique prefix. Ambiguous prefixes raise a descriptive error. `inspect_frame` uses `resolve_video()` directly because it needs a source file to extract a frame from.
- **Output slimming.** Index tools pass rows through `_slim()`, which keeps video, timestamp, timestamp_sec, zone, lat/lon/altitude, distance, caption, object labels, score, and trigger. It removes bounding boxes, confidence values, and raw telemetry JSON to protect the context window.
- **Limits.** `_limit()` clamps every `limit`/`top_k` to a safe range. Invalid values fall back to the default.
- **Empty results.** Tools return an explanatory `message` rather than an empty list where that would be ambiguous.
- **Failure isolation.** The query, event, summary, spatial, and VLM tools wrap their bodies in `try/except` and return an error payload. `list_videos` is the exception: a database failure propagates rather than being converted to a message.

### 6.2 Tool map

```mermaid
flowchart LR
    Q["User question"] --> A["LangChain agent"]
    A --> INV["Inventory<br/>list_videos<br/>summarize_video"]
    A --> RET["Retrieval<br/>search_frames<br/>get_timeline<br/>find_object"]
    A --> SEC["Security<br/>get_events<br/>get_alerts"]
    A --> GEO["Spatial<br/>search_nearby"]
    A --> VIS["Vision<br/>inspect_frame"]
    INV --> DB[("index.db")]
    RET --> DB
    SEC --> DB
    GEO --> DB
    VIS --> FS["FrameStore<br/>JPEG cache"] --> VLM["VLM backend<br/>SmolVLM default"]
    VIS -. "128-entry LRU" .-> CACHE[("answer cache")]
```

### 6.3 Tool catalog

| # | Tool | Inputs (defaults) | Reads | What it does |
|---|---|---|---|---|
| 1 | `list_videos` | none | `frames` aggregation | Lists indexed videos, frame counts, and whether the source file is on disk |
| 2 | `search_frames` | `query`; `video`, `start_sec`, `end_sec`, `zone`, `top_k=5` | FTS5 + vectors | Hybrid keyword/semantic frame retrieval with RRF |
| 3 | `search_nearby` | `lat`, `lon`; `radius_m=50`, `video`, `object_label`, `limit=10` | R*Tree + Haversine | Frames within a radius, sorted by distance |
| 4 | `get_timeline` | `video`, `start_sec`, `end_sec`, `zone`, `limit=12` | `frames` | Chronological captions/objects for a video or time window |
| 5 | `find_object` | `label`; `video`, `start_sec`, `end_sec`, `limit=12` | `frame_objects` | Frames containing a specific canonical label |
| 6 | `get_events` | `video`, `zone`, `object_label`, `start_sec`, `end_sec`, `limit=20` | `events` | Structured object/activity events logged during ingest |
| 7 | `get_alerts` | `video`, `severity`, `rule`, `limit=20` | `alerts` | Rule firings, filterable by severity/rule |
| 8 | `summarize_video` | `video` | frames + events + alerts | Compact video stats and evenly spaced caption samples |
| 9 | `inspect_frame` | `video`, `timestamp`, `question` | VLM + frame cache | On-demand VLM answer for one frame, cached per question |

### 6.4 Tool details

#### 1. `list_videos()`

Returns one row per indexed video:

```json
{"video": "flight2_tape1_clip2_part3.mp4", "indexed_frames": 60, "has_video_file": true}
```

It uses `video_counts()` (`GROUP BY video`), not a capped row scan, so counts remain correct as the index grows. Videos indexed from a Kaggle export still appear even if the source MP4 is absent (`has_video_file: false`). With an empty index it returns `{"error": "no indexed videos found; run captioning first"}`.

#### 2. `search_frames(query, video=None, start_sec=None, end_sec=None, zone=None, top_k=5)`

The primary retrieval tool. It:

- Embeds the query with the configured text embedder.
- Runs `query_hybrid()` with FTS5 and cosine candidates, fused by RRF.
- Filters weak vector-only hits: a row is kept if it has an FTS score, has no vector score, or has `vector_score >= 0.25`.
- Clamps `top_k` to `1..10`; returns a message if nothing matches.

Use it for open-ended questions such as “a yellow truck near the road” or “people standing near a building.” If embeddings are unavailable, it still returns lexical matches.

#### 3. `search_nearby(lat, lon, radius_m=50.0, video=None, object_label=None, limit=10)`

Runs a two-step spatial query:

1. R*Tree bounding-box candidate lookup.
2. Exact Haversine distance check and sort by `(distance_m, timestamp_sec)`.

`limit` is clamped to `1..25`. If the active backend has no `query_nearby` (LanceDB), it returns a message instead of failing. If no frames are inside the radius, it explains that footage may be unmapped or outside the radius.

#### 4. `get_timeline(video=None, start_sec=None, end_sec=None, zone=None, limit=12)`

Returns indexed frames in chronological order, optionally filtered by video, time window, and zone. `limit` is clamped to `1..30`. This is the tool for “what happened between 00:10 and 00:45?” and for building narrative summaries. With no video, it spans the index in video/time order.

#### 5. `find_object(label, video=None, start_sec=None, end_sec=None, limit=12)`

Looks up a canonical object label (`person`, `truck`, `car`, `motorcycle`, `bicycle`, `bus`) through the `frame_objects` table, with a caption `LIKE` fallback for caption-only runs. `limit` is clamped to `1..30`. Use it for exact counts and “show all truck events”; use `search_frames` when the question is semantic rather than label-based.

#### 6. `get_events(video=None, zone=None, object_label=None, start_sec=None, end_sec=None, limit=20)`

Reads structured events written during ingest. Filters compose: video, zone, canonical object label, and time window. `limit` is clamped to `1..50`. Returns raw event rows, including `count`, `detail`, `motion_score`, and coordinates. If nothing matches, returns `{"message": "no matching events logged"}`.

#### 7. `get_alerts(video=None, severity=None, rule=None, limit=20)`

Reads alert firings. Severity and rule matching are case-insensitive (`high`, `medium`, `low`; `sustained_presence`, `repeat_sighting`, `motion_activity`, `restricted_zone`, `after_hours`, `person_vehicle_proximity`). `limit` is clamped to `1..50`. This is the first tool for “was anything suspicious?”, “any loitering?”, or “show high-severity alerts.”

#### 8. `summarize_video(video)`

Builds a compact evidence bundle rather than calling an LLM itself:

- `indexed_frames` from the true count.
- `object_counts` aggregated from up to 50 events.
- Up to 20 alert messages.
- Up to 12 evenly spaced caption samples spanning the entire video.

The sampling walks `query_time` in pages of 200 rows and picks positions from `0` to `total - 1`, so a long clip is represented from start to finish instead of only its first seconds. The agent turns this bundle into the requested one-sentence summary.

#### 9. `inspect_frame(video, timestamp, question)`

The only tool that runs a vision model during a chat. It:

- Resolves the source video file and parses `timestamp` as seconds (`12.5`) or `mm:ss` (`00:12`).
- Uses the request-scoped `vlm_backend` if supplied, otherwise `settings.agent_inspect_backend` (default `smolvlm`).
- Extracts the frame through `FrameStore` (sequential decode, disk-cached JPEG).
- Calls `ask_at()` with `max_side=settings.default_max_side` (640).
- Returns `answer`, `evidence`, `confidence`, `unclear`, `parsed`, `raw`, `backend`, `model`, and `latency_ms`.
- Caches the full payload under `(filename, round(timestamp, 2), question.strip().lower(), backend)` in a 128-entry LRU.

Use it for details the captions cannot provide: exact counts, colors, whether a person is still present, or reading a sign. It is intentionally expensive; the prompt and cache both discourage repeated calls.

### 6.5 Tool routing guidance

| Question | First tool | Escalation |
|---|---|---|
| What footage exists? | `list_videos` | — |
| What happened in this clip? | `get_timeline` or `summarize_video` | `inspect_frame` for a specific moment |
| Were there any trucks? | `find_object` | `search_frames` for descriptions |
| Anything suspicious? | `get_alerts` | `get_events`, `get_timeline` |
| What was near this coordinate? | `search_nearby` | `inspect_frame` for visual confirmation |
| Exact color/count at 00:15? | `inspect_frame` | — |

---

## 7. API and job execution

### 7.1 Endpoints

| Method | Path | Type | Purpose |
|---|---|---|---|
| `GET` | `/health` | JSON | Liveness + available backends |
| `GET` | `/models` | JSON | Capabilities and defaults for the UI |
| `POST` | `/videos/upload` | multipart | Upload a video |
| `POST` | `/telemetry/upload` | multipart | Upload JSON/JSONL telemetry |
| `GET` | `/videos/file` | stream | Serve a video |
| `POST` | `/caption/jobs` | JSON | Start an async caption job |
| `GET` | `/caption/jobs/{id}` | JSON | Job snapshot |
| `POST` | `/caption/jobs/{id}/cancel` | JSON | Request cancellation |
| `GET` | `/caption/jobs/{id}/stream` | **SSE** | Replayable status/progress/frame/alert events |
| `POST` | `/caption` | JSON | Synchronous captioning |
| `POST` | `/chat` | JSON | Synchronous agent turn |
| `GET` | `/events` | JSON | Query events |
| `GET` | `/alerts` | JSON | Query alerts |
| `GET` | `/index/frames` | JSON | List indexed frames |
| `POST` | `/index/search` | JSON | Hybrid/object/time search |
| `POST` | `/ask` | JSON | Ask about a video frame |
| `POST` | `/ask-image` | JSON | Ask about a standalone image |

### 7.2 JobManager contract

- `ThreadPoolExecutor(max_workers=1)`; only one caption job may be queued or running. A second request gets `409`.
- Jobs live in memory. Uvicorn must run with `--workers 1`.
- Event history is a `deque(maxlen=5000)`; SSE clients can reconnect with `Last-Event-ID` and replay missed events.
- Event types: `status`, `progress`, `frame`, `alert`.
- Keepalive comments are sent every 15 seconds on idle streams.
- Cancellation sets a `threading.Event`; the pipeline checks it between frames and emits `cancelled`.

### 7.3 Frontend

The React workspace treats video as the primary object:

- Video player with timestamp seek.
- Tabs for response, frame captions, alerts, and events.
- Clicking a caption/event/alert seeks to its timestamp.
- Collapsible sequential tool-call trace for each answer.
- Cross-video dashboard with indexed counts and per-video drill-down.
- Zustand store, Zod-validated API payloads, Tailwind UI, light/dark themes.

Vite proxies `/api/*` to `http://localhost:8000`. The production nginx image proxies `/api/` to `backend:8000`.

---

## 8. Deployment topology

```text
Browser
  │
  ├── dev:  Vite :5173  ──/api──▶  FastAPI :8000
  └── prod: nginx :80  ──/api──▶  FastAPI :8000
                                      │
                                      ├── backend/data/index.db
                                      ├── backend/dataset/*.mp4
                                      ├── backend/models/*.pt
                                      └── Ollama :11434 (optional, host)
```

Docker Compose mounts `backend/data`, `backend/dataset`, and `backend/models` from the host and persists the Hugging Face cache in a named volume. The backend image runs one Uvicorn worker, matching the in-process job manager.

---

## 9. Design decisions and trade-offs

| Decision | Why | Cost |
|---|---|---|
| Ingest once, query many times | VLM inference is the bottleneck; captions/events are reusable | Stale index if video or rules change |
| Deterministic alert rules | Auditable, testable, no LLM hallucination in alerts | Thresholds need per-site tuning |
| SQLite as default | Single file, FTS5 + R*Tree + vectors in one place | Not horizontally scalable |
| LanceDB as alternative | Native ANN at larger scale | No spatial query; batching required |
| Motion gate | Avoid captioning static frames | Can miss slow, low-pixel-change activity |
| Shared checkpointer + trimming | Cross-video context without unbounded growth | Trimming can drop older evidence |
| Cached `inspect_frame` | Prevents slow retries and recursion loops | Up to 128 answers held in memory |
| Single-worker jobs | Avoid CPU/GPU thrash and lock contention | No parallel ingest |
| Synchronous `/chat` | Simple contract, one request per answer | No token streaming to the UI |

---

## 10. Known limits

- Single-process operation: no auth, tenancy, rate limiting, or horizontal scale.
- Alerts are 2D and threshold-based; no geofence polygons, altitude constraints, or cross-camera tracking.
- `search_nearby` is SQLite-only; LanceDB has no spatial implementation.
- The dataset, YOLO weights, and `index.db` are gitignored and must be supplied locally.
- Caption/VLM quality is model-dependent; the test suite validates orchestration, not perception accuracy.
- Qwen2.5-VL is available through the Ollama backend but is not the default inspect model.

---

## 11. Source map

| File | Read this for |
|---|---|
| `backend/src/app/service.py` | Sampling loop, telemetry pairing, batching, event/alert writes |
| `backend/src/app/telemetry.py` | Telemetry formats, generation, nearest-point pairing |
| `backend/src/app/captioning/registry.py` | Caption backend registry |
| `backend/src/app/captioning/detector.py` | YOLOv8 loading and detection |
| `backend/src/app/events/extractor.py` | Canonical labels and event extraction |
| `backend/src/app/events/rules.py` | Alert thresholds, state machine, cooldowns |
| `backend/src/app/events/store.py` | `events` / `alerts` schema and queries |
| `backend/src/app/index/base.py` | `FrameIndex` contract and RRF fusion |
| `backend/src/app/index/sqlite_index.py` | FTS5, R*Tree, cosine, schema, upserts |
| `backend/src/app/index/lancedb_index.py` | LanceDB batches, FTS fallback, ANN |
| `backend/src/app/agent/agent.py` | Agent construction, checkpointer, middleware, `chat()` |
| `backend/src/app/agent/tools.py` | All nine tools, caching, limits, video resolution |
| `backend/src/app/agent/models.py` | Provider registry and model construction |
| `backend/src/app/agent/prompts.py` | System prompt rules |
| `backend/src/app/jobs.py` | JobManager, SSE fan-out, cancellation |
| `backend/src/app/router.py` | REST/SSE endpoints and request wiring |
| `backend/src/app/vlm/` | FrameStore, answer parsing, VLM queries |
| `frontend/src/` | Workspace, dashboard, store, API client |

For verification details, see [`TESTING.md`](TESTING.md). For the model benchmark, see [`CAPTION_COMPARISON.md`](CAPTION_COMPARISON.md). For setup and usage, see the [root README](../README.md).
