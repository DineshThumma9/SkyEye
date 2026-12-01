# SkyEye — Drone Security Analyst Agent

SkyEye turns raw drone patrol footage into a searchable security record. It samples video, captions frames, detects people and vehicles, pairs GPS/altitude telemetry, evaluates deterministic alert rules, and indexes everything into a single SQLite file. A LangChain tool-calling analyst then answers questions over that index, escalating to a vision model only when the stored captions are not enough.

Built for the **FlytBase AI Engineer assignment**.

![SkyEye workspace](docs/artifacts/filled-ui.png)

---

## What it does

- **Ingest** — caption a video with Florence-2 (default), detect objects with an aerial YOLOv8 checkpoint, and pair each frame with the nearest telemetry point.
- **Alert** — evaluate `restricted_zone`, `sustained_presence`, `repeat_sighting`, `person_vehicle_proximity`, `motion_activity`, and `after_hours` rules with per-rule cooldowns.
- **Index** — store frames, captions, objects, telemetry, embeddings, events, and alerts in `backend/data/index.db`.
- **Search** — combine SQLite FTS5 BM25, cosine vector search, and Reciprocal Rank Fusion; filter by video, time range, zone, and object label.
- **Ask** — a 9-tool LangChain agent answers questions with citations back to video timestamps and can inspect a frame on demand.
- **Operate** — React/Zustand workspace, Typer + Rich CLI (`skyeye`), FastAPI API, and Docker Compose deployment.

### Demo materials

| Artifact | Location |
|---|---|
| Workspace with tool trace | [`docs/artifacts/filled-ui.png`](docs/artifacts/filled-ui.png) |
| Cross-video dashboard | [`docs/artifacts/dashboard.png`](docs/artifacts/dashboard.png) |
| CLI interactive menu | [`docs/artifacts/cli.png`](docs/artifacts/cli.png) |
| Light mode / empty states / model selector | [`docs/artifacts/`](docs/artifacts/) |
| Recorded walkthrough | `skyeye_demo_raw.mp4` (65 MB, shipped with the submission bundle; not tracked in git) |
| Technical report | [`docs/SkyEye_Report.pdf`](docs/SkyEye_Report.pdf) |

---

## Architecture

```mermaid
flowchart LR
    V["Drone video +<br/>GPS / altitude telemetry"] --> S["Hybrid sampler<br/>interval OR motion gate"]
    S --> P["Captioner + YOLOv8<br/>Florence-2 default"]
    P --> E["Event extractor +<br/>AlertRuleEngine"]
    P --> I[("SQLite index.db<br/>frames · FTS5 · R*Tree<br/>vectors · events · alerts")]
    E --> I
    I --> A["LangChain analyst agent<br/>9 tools · shared checkpointer<br/>context trimming"]
    A -->|"inspect_frame (cached)"| P
    A --> API["FastAPI<br/>/chat JSON · caption jobs SSE"]
    API --> UI["React + Zustand workspace"]
    API --> CLI["skyeye CLI"]
    J["JobManager<br/>single worker + SSE"] -.-> P
```

### Two-stage Video RAG

1. **Offline ingestion.** The expensive work happens once: sample frames, run the captioner and detector, embed captions and images, derive events/alerts, and upsert everything into the frame index. One caption pass feeds both the SQLite index and, when selected, LanceDB.
2. **Online querying.** `/chat` runs the agent over indexed data. `search_frames` uses hybrid FTS5 + vector retrieval with RRF; `get_timeline`, `get_events`, `get_alerts`, `find_object`, and `search_nearby` answer structured questions without touching a VLM. Only `inspect_frame` calls a vision model, and its results are cached by `(video, timestamp, question, backend)` to stop repeated slow calls and recursion loops.

### Storage model

`backend/data/index.db` is the system of record. It contains:

- `frames` — caption, timestamp, motion score, telemetry, objects, text/image embeddings.
- `frames_fts` — FTS5 index used for BM25 keyword search.
- `frames_rtree` — R*Tree index used for radius queries (`query_nearby`).
- `events` and `alerts` — structured detections and rule firings written during ingest.

LanceDB is an alternative frame index (`lancedb`), stored as a directory rather than a single file. There is no separate `events.db` in the running application.

---

## Stack

| Layer | Implementation |
|---|---|
| API | FastAPI, Uvicorn, Pydantic |
| Agent | LangChain `create_agent`, LangGraph `InMemorySaver`, `ContextEditingMiddleware` |
| Captioning | Florence-2, SmolVLM, SmolVLM2, Moondream2, Qwen2-VL, BLIP, Ollama, and remote VLMs (Gemini, Groq, NVIDIA, OpenRouter) |
| Detection | Ultralytics YOLOv8, VisDrone-tuned checkpoint |
| Index | SQLite FTS5 + R*Tree + NumPy cosine; LanceDB alternative |
| Embeddings | `embeddinggemma-2:740m` via Ollama, or `google/embeddinggemma-2` via Hugging Face |
| CLI | Typer + Rich |
| UI | React 19, TypeScript, Vite, Tailwind CSS, Zustand, Zod |
| Deployment | Docker, Docker Compose, nginx |

---

## Quick start

### Prerequisites

- Python **3.13+** and [`uv`](https://docs.astral.sh/uv/)
- Node.js **20+** and `npm`
- Optional: [Ollama](https://ollama.com/) for local embeddings and local LLM/VLM backends
- A drone video (`.mp4`, `.mov`, `.mkv`, `.avi`, `.webm`, `.m4v`) and, optionally, telemetry

### 1. Install the backend

```bash
git clone <your-repo-url> secdrone
cd secdrone/backend
uv sync
```

`uv sync` creates `backend/.venv` and installs the `skyeye` entry point.

### 2. Configure environment

```bash
cp .env.example .env
```

Set at least one agent provider. Groq is the default:

```env
AGENT_PROVIDER=groq
GROQ_API_KEY=your_key
```

For a fully local agent instead:

```env
AGENT_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=gemma4:e4b
```

### 3. Download models

From the repository root:

```bash
backend/.venv/bin/python scripts/download_models.py --only florence2,smolvlm
```

Optional local services:

```bash
ollama pull embeddinggemma-2:740m
ollama pull gemma4:e4b
```

### 4. Add a video and detector weights

The repo does **not** ship the VIRAT footage, database, or model weights (they are gitignored). Add them locally:

```text
backend/dataset/<clip>.mp4              # required for ingest
backend/dataset/<clip>.json             # optional telemetry (JSON array or JSONL)
backend/models/yolov8s-visdrone.pt      # aerial YOLOv8s checkpoint
```

- If no telemetry file is supplied, SkyEye generates deterministic simulated telemetry so events and spatial queries still work. Use real telemetry when you have it.
- Detection is **on by default**. If you do not have the VisDrone checkpoint, disable it with `skyeye caption ... --no-detect` or `"detect": false` in the API request.
- A different YOLO checkpoint can be passed through `detect_model`; the path is resolved relative to `backend/`.

### 5. Run the API

```bash
cd backend
uv run uvicorn src.app.app:app --app-dir src --host 0.0.0.0 --port 8000 --workers 1
```

Keep `--workers 1`: caption jobs and their SSE streams live in process memory.

### 6. Run the frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Vite proxies `/api/*` to `http://localhost:8000`.

### Docker Compose

```bash
docker compose up --build
```

- UI: `http://localhost:5173`
- API: `http://localhost:8000`
- `backend/data`, `backend/dataset`, and `backend/models` are mounted from the host.
- `backend/.env` is optional and loaded when present.
- Ollama is expected on the host at `http://localhost:11434` (`host.docker.internal` inside the container).

---

## Configuration

All defaults live in [`backend/src/app/config.py`](backend/src/app/config.py) and can be overridden through `backend/.env`.

| Setting | Default | Notes |
|---|---|---|
| `DEFAULT_BACKEND` | `florence2` | Ingest captioner |
| `DEFAULT_ASK_BACKEND` | `smolvlm` | On-demand VLM |
| `AGENT_INSPECT_BACKEND` | `smolvlm` | Model used by `inspect_frame` |
| `DEFAULT_INDEX_BACKEND` | `sqlite` | Alternative: `lancedb` |
| `DEFAULT_EMBEDDER_BACKEND` | `ollama` | `embeddinggemma-2:740m`; alternative: `huggingface` |
| `DEFAULT_INTERVAL` | `1.0` s | Sampling heartbeat |
| `DEFAULT_MOTION_THRESHOLD` | `0.015` | Changed-pixel fraction; `0` disables motion sampling |
| `DEFAULT_MIN_GAP_SEC` | `0.5` s | Cooldown between motion-triggered frames |
| `DEFAULT_MAX_SIDE` | `640` px | Frame resize limit |
| `DEFAULT_DETECT` | `true` | YOLOv8 detection during ingest |
| `DEFAULT_DETECT_MODEL` | `models/yolov8s-visdrone.pt` | Aerial checkpoint |
| `DEFAULT_DETECT_CONF` | `0.50` | Detection confidence |
| `AGENT_PROVIDER` | `groq` | `groq`, `ollama`, `cerebras`, `nvidia`, `openrouter`, `gemini`, `mistral`, `huggingface`, `cloudflare` |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Provider model override |
| `AGENT_RECURSION_LIMIT` | `16` | LangGraph recursion cap |

Qwen2.5-VL is supported as an optional local VLM through Ollama, but it is not the default `inspect_frame` backend. The default is SmolVLM.

---

## Usage

### CLI

```bash
cd backend

uv run skyeye                          # interactive menu
uv run skyeye status                   # dataset, indexed frames, available backends
uv run skyeye caption dataset/clip.mp4 --interval 1.0
uv run skyeye caption dataset/clip.mp4 --no-detect --max-frames 60
uv run skyeye search "truck near the main gate"
uv run skyeye ask "Is a person visible?" --video clip.mp4 --at 00:15
uv run skyeye ask "What is in this image?" --image path/to/frame.jpg
uv run skyeye chat --provider groq "Summarize the suspicious activity"
```

Run `uv run skyeye <command> --help` for all options.

### API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness and available backends |
| `GET` | `/models` | Backend capabilities and defaults for the UI |
| `POST` | `/videos/upload` | Upload a video into `backend/data/uploads` |
| `POST` | `/telemetry/upload` | Upload JSON/JSONL telemetry |
| `GET` | `/videos/file` | Stream a video by path/id |
| `POST` | `/caption/jobs` | Start an async caption job |
| `GET` | `/caption/jobs/{job_id}` | Job status and progress |
| `POST` | `/caption/jobs/{job_id}/cancel` | Cancel a running job |
| `GET` | `/caption/jobs/{job_id}/stream` | **SSE** progress, frame, and alert events |
| `POST` | `/caption` | Synchronous captioning (blocks until complete) |
| `POST` | `/chat` | **Synchronous JSON** agent response |
| `GET` | `/events` | Query events by video, zone, object, time |
| `GET` | `/alerts` | Query alerts by video, severity, rule |
| `GET` | `/index/frames` | List indexed frames |
| `POST` | `/index/search` | Hybrid/object/time/geo frame search |
| `POST` | `/ask` | Ask a VLM about a video frame |
| `POST` | `/ask-image` | Ask a VLM about a standalone image |

Example:

```bash
curl -s http://localhost:8000/chat \
  -H 'content-type: application/json' \
  -d '{"message":"Were there any people near the gate?","session_id":"demo"}'
```

`/chat` returns a normal JSON response. SSE is used only for caption-job progress.

---

## Agent tools (9)

| Tool | What it returns |
|---|---|
| `list_videos` | Indexed videos with frame counts and time coverage |
| `search_frames` | Hybrid semantic/keyword frame matches with timestamps |
| `search_nearby` | Frames within a radius of a coordinate, sorted by distance |
| `get_timeline` | Ordered captions/objects for a video or time window |
| `find_object` | Frames containing a label, with confidence and bbox |
| `get_events` | Structured events filtered by video, zone, label, time |
| `get_alerts` | Rule firings filtered by severity, rule, or video |
| `summarize_video` | One-sentence summary built from indexed evidence |
| `inspect_frame` | On-demand VLM answer for a specific timestamp (cached) |

The agent shares one `InMemorySaver` checkpointer across providers so switching models mid-conversation keeps context. `ContextEditingMiddleware` clears older tool payloads to stay inside token limits.

---

## Testing and benchmarks

### Automated tests — 27 passing

```bash
cd backend
uv run python -m unittest discover -s tests -v
```

Last verified result: **27 tests, OK, ~1.8 s**.

| Suite | Tests | Covers |
|---|---|---|
| `backend/tests/test_pipeline.py` | 16 | Telemetry pairing, SQLite/LanceDB search, hybrid sampling, YOLO integration, alert rules, anti-hallucination guards, VLM cache, provider registry, FastAPI routes, job lifecycle, CLI resolution |
| `backend/tests/test_assignment_suite.py` | 11 | R*Tree radius filtering and Haversine ordering, legacy DB backfill, spatial degradation, cooldowns, after-hours boundaries, inspect-frame caching, end-to-end ingest → API → `/chat`, SSE streaming/cancellation |

Most pipeline tests use dummy/mocked models; they validate orchestration, storage, and API behavior rather than model quality.

### Spatial demo

```bash
backend/.venv/bin/python scripts/spatial_demo.py
```

Indexes 31 synthetic patrol frames, triggers 11 alerts across 5 rules, and runs a 30 m radius query against the SQLite R*Tree index.

### Scalability benchmark

```bash
backend/.venv/bin/python scripts/scalability_test.py \
  --sizes 100,500,1000,5000,10000 \
  --backends sqlite,lancedb
```

Measures ingest throughput, event/alert volume, and median latency for time-range, object, semantic, hybrid, event, and alert queries.

### Frontend build

```bash
cd frontend
npm run build     # tsc -b && vite build
npm run lint      # oxlint
```

---

## Project structure

```text
secdrone/
├── backend/
│   ├── pyproject.toml              # Python 3.13+, uv, `skyeye` entry point
│   ├── src/app/
│   │   ├── app.py                  # FastAPI entrypoint + CORS
│   │   ├── router.py               # REST + SSE endpoints
│   │   ├── service.py              # sampling, captioning, detection, indexing
│   │   ├── jobs.py                 # in-process JobManager and SSE fan-out
│   │   ├── telemetry.py            # loaders, simulation, timestamp pairing
│   │   ├── cli.py                  # Typer + Rich CLI
│   │   ├── captioning/             # captioner registry, detector, model cache
│   │   ├── events/                 # extractor, AlertRuleEngine, EventStore
│   │   ├── index/                  # SQLite/LanceDB indexes and embedders
│   │   ├── vlm/                    # FrameStore, ask/answer parsing
│   │   └── agent/                  # LangChain agent, 9 tools, providers, prompts
│   └── tests/                      # 27 unittest tests
├── frontend/                       # React 19 + TypeScript + Vite workspace
├── docs/                           # architecture, testing, benchmarks, report
├── scripts/                        # model download, spatial demo, scalability
├── kaggle/                         # optional Kaggle T4 batch-ingest kernels
└── docker-compose.yml
```

`backend/data/`, `backend/dataset/`, and `backend/models/` are gitignored. A fresh clone contains code only; add your own footage and weights.

---

## Documentation

- [Architecture](docs/ARCHITECTURE.md) — component boundaries and data flow
- [Testing](docs/TESTING.md) — test matrix and verification notes
- [Caption comparison](docs/CAPTION_COMPARISON.md) — model benchmark and trade-offs
- [Events & alerts design](docs/events-alerts-design.md) — rule design notes
- [Technical report](docs/SkyEye_Report.pdf) — assignment write-up
- [Kaggle kernels](kaggle/README.md) — optional GPU batch ingestion

---

## Design decisions

- **SQLite stays the default.** A single file with FTS5, R*Tree, and vector BLOBs is zero-infrastructure and easy to inspect. LanceDB is available for ANN-scale workloads and becomes competitive with batched upserts.
- **Motion gate before inference.** Frames are sampled on an interval or when pixel change exceeds a threshold, which avoids paying VLM cost on static footage while still catching sudden movement.
- **Deterministic rules, not LLM judgement.** Alerts are produced by explicit thresholds and cooldowns. The LLM explains and retrieves; it does not decide whether an alert exists.
- **Grounded captions.** Florence-2 supplies structured `<OD>` boxes; YOLOv8 provides a second, aerial-tuned detection pass. `generate_telemetry()` leaves `zone=None` when zones are not supplied so the system does not invent locations.
- **Bounded VLM escalation.** The agent sees compact indexed evidence first. `inspect_frame` is cached, and context trimming prevents tool payloads from exhausting the model window.

---

## Limitations

- Optimized for single-machine, single-worker operation. `JobManager` is in-process; multi-tenant scale needs Redis + Celery/Taskiq while preserving the SSE contract.
- CPU inference is slow for full videos; the Kaggle kernels exist to offload batch ingestion to a T4.
- Alert thresholds are dataset-independent defaults, not tuned per site. Real deployments need per-property calibration.
- Geospatial queries use a 2D radius; polygons, altitude constraints, and cross-camera tracking are not implemented.
- Qwen2.5-VL/GGUF support is experimental. The tested local default is SmolVLM for `inspect_frame`.

---

## AI-assisted development

AI coding tools (OpenCode, Antigravity) were used for scaffolding, adapter boilerplate, test authoring, and review. Architecture, abstraction boundaries, dataset selection, alert semantics, UI layout, and the engineering trade-offs above were human-owned and verified against the running code and test suite.

---

## Acknowledgements

- **VIRAT** aerial video dataset for realistic drone footage.
- **VisDrone** for aerial detection data.
- Florence-2, SmolVLM, EmbeddingGemma, YOLOv8, LangChain/LangGraph, FastAPI, and the open-source tooling this prototype builds on.
