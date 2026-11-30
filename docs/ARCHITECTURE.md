# SkyEye — System Architecture & Design Artifacts

SkyEye is a full-stack **Drone Security Analyst Agent** prototype that ingests drone video and GPS telemetry, extracts frame-level captions and aerial object detections, evaluates real-time security alert rules, indexes frames for hybrid lexical + semantic + geospatial search, and exposes a tool-calling LangChain analyst agent via FastAPI, CLI (`skyeye`), and a React/Vite workspace.

---

## 1. End-to-End Video RAG Pipeline

Heavy vision-language inference runs once during video ingestion (`caption_video`). Interactive queries operate against the persisted `index.db` / `events.db` store and only escalate to on-demand VLM inspection (`inspect_frame`) when indexed captions lack specific visual details.

```mermaid
flowchart LR
    V["Drone Video + GPS Telemetry"] --> S["Hybrid Frame Sampler<br/>(Interval OR Motion Gate)"]
    S --> P["Perception Layer<br/>(Florence-2 / SmolVLM / Moondream2 / Qwen2-VL / BLIP + YOLOv8)"]
    P --> E["Event Extractor & AlertRuleEngine<br/>(restricted_zone, sustained_presence, repeat_sighting,<br/>motion_activity, person_vehicle_proximity, after_hours)"]
    P --> I["Frame Index<br/>(SQLite FTS5 + R*Tree + Vector BLOBs / LanceDB)"]
    E --> ES["SQLite EventStore<br/>(events & alerts)"]
    I --> A["LangChain Analyst Agent<br/>(Shared InMemorySaver + ContextEditingMiddleware)"]
    ES --> A
    A <-->|"9 Tools + Cached inspect_frame"| P
    A --> API["FastAPI + SSE JobManager"]
    API <--> UI["React + Vite + Zustand UI"]
```

---

## 2. Agent Tool-Calling, Caching & Context Management

```mermaid
flowchart TD
    Q["User Query (UI / CLI / /chat)"] --> AG["LangChain Agent<br/>(Cerebras / NVIDIA / Groq / Ollama / OpenRouter)"]
    AG -->|"ContextEditingMiddleware<br/>(ClearToolUsesEdit)"| MEM["Shared InMemorySaver<br/>(Cross-provider thread history)"]
    AG --> T1["Retrieval Tools<br/>list_videos, search_frames,<br/>get_timeline, find_object, summarize_video"]
    AG --> T2["Security & Spatial Tools<br/>get_events, get_alerts, search_nearby"]
    AG --> T3["On-Demand VLM<br/>inspect_frame(video, timestamp)"]
    T1 --> DB["SQLite / LanceDB Index"]
    T2 --> DB
    T3 --> CACHE{"(video, frame) Cache Hit?"}
    CACHE -->|Yes| RET["Return Cached VLM Answer"]
    CACHE -->|No| VLM["Run VLM Backend (Qwen2-VL / Ollama / Florence-2)"]
    VLM --> CACHE
```

### Key Agent Design Decisions
- **Shared Checkpointer (`InMemorySaver`):** All LLM providers share a single checkpointer keyed by `session_id`, so switching providers mid-conversation (e.g., if Groq hits a rate limit) preserves conversation history without losing context.
- **Automatic Context Trimming:** `ContextEditingMiddleware` (`ClearToolUsesEdit`) prunes older tool-call payloads automatically so multi-turn conversations stay within free-tier token limits.
- **Per-`(video, frame)` `inspect_frame` Caching:** Local VLM inference is slow on CPU; if the VLM returned an unclear answer or timed out, the agent previously looped on `inspect_frame` until hitting a recursion error. Caching `(video, frame)` responses prevents redundant VLM calls and eliminates recursion loops.
- **Video-Agnostic Tools:** Tools resolve video names dynamically against `DATASET_DIR` or `index.db` (`_resolve_video_name`), enabling cross-video reasoning across a full day's patrol footage.

---

## 3. Storage & Geospatial Indexing Architecture

```mermaid
erDiagram
    FRAMES ||--o{ FRAME_OBJECTS : "has"
    FRAMES ||--|| FRAMES_FTS : "indexed in (FTS5 BM25)"
    FRAMES ||--|| FRAMES_RTREE : "indexed in (R*Tree lat/lon)"
    EVENTS }o--|| FRAMES : "derived from"
    ALERTS }o--|| FRAMES : "triggered at"

    FRAMES {
        int id PK
        string video
        int frame_index
        float timestamp_sec
        string caption
        float lat
        float lon
        float altitude
        string zone
        blob embedding
        blob image_embedding
    }
    FRAMES_RTREE {
        int frame_id PK
        float min_lon
        float max_lon
        float min_lat
        float max_lat
    }
    EVENTS {
        int id PK
        string video
        float timestamp_sec
        string zone
        string object_label
        int count
        float motion_score
    }
    ALERTS {
        int id PK
        string video
        float timestamp_sec
        string rule
        string severity
        string message
    }
```

### Storage & Retrieval Trade-offs
- **SQLite + FTS5 + R*Tree + NumPy (Default):** Zero-infrastructure single-file store (`index.db`) combining BM25 lexical search (`frames_fts`), normalized NumPy cosine similarity (`embedding`, `image_embedding`), Reciprocal Rank Fusion (`query_hybrid`), and bounding-box + Haversine proximity search (`frames_rtree` via `query_nearby`).
- **LanceDB Backend (`LanceDBFrameIndex`):** Abstracted behind `FrameIndex` for native ANN vector search and FTS. Benchmarking showed per-frame inserts caused severe write amplification on LanceDB; adding batch indexing (`upsert_frames`) resolved the bottleneck.
- **Decoupled Embedders:** Text and image embeddings are abstracted behind `Embedder` (`ollama` `embeddinggemma-2:740m` or `huggingface` `google/embeddinggemma-2`), allowing independent swapping (e.g., CLIP/SigLIP for image embeddings) without schema changes.

---

## 4. Backend Job Execution & Frontend Workspace Architecture

```mermaid
sequenceDiagram
    participant UI as React + Zustand UI
    participant API as FastAPI (/caption/jobs)
    participant JM as JobManager (ThreadPoolExecutor)
    participant PIPE as Video Pipeline (VLM + YOLO + Index)

    UI->>API: POST /caption/jobs (video, backends)
    API->>JM: Submit single-worker job
    JM-->>UI: SSE stream (/caption/jobs/{id}/stream)
    loop Per sampled frame
        PIPE->>PIPE: Motion gate -> VLM caption + YOLOv8
        PIPE->>PIPE: Extract events + evaluate AlertRuleEngine
        PIPE->>JM: Emit frame, progress, alert events
        JM-->>UI: SSE event (frame / progress / alert)
    end
    UI->>API: POST /chat (question, session_id)
    API-->>UI: Answer + sequential tool steps
```

### Concurrency & Scaling Path
- **Current Prototype:** Synchronous Python pipeline executed inside a single-worker `ThreadPoolExecutor` (`uvicorn --workers 1`) with thread locks on SQLite and model caches, streaming live updates over SSE (`JobManager`) and validating frontend payloads with **Zod** + **Zustand**.
- **Production Scaling Path:** Offload background jobs to **Celery** or **Taskiq** (async-native) with **Redis** as the broker/pub-sub layer while keeping the FastAPI SSE streaming contract unchanged.
- **GPU Offloading:** Heavy batch indexing of VIRAT aerial clips was offloaded to Kaggle T4 GPUs (`kaggle/`), exporting `index.db` for local interactive inference.
