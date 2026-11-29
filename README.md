# SkyEye — Drone Security Analyst Agent

SkyEye is a full-stack **Drone Security Analyst Agent** prototype built for automated property monitoring. It ingests drone video and GPS telemetry, extracts frame-level captions and object detections, evaluates real-time security alert rules, indexes every frame for hybrid lexical + semantic search, and exposes a tool-calling LangChain analyst agent through a FastAPI backend, a unified CLI (`skyeye`), and a React/Vite web workspace.

---

## Architecture & Data Flow

```mermaid
flowchart LR
    V["Drone Video + Telemetry"] --> S["Hybrid Sampler<br/>(Interval OR Motion Gate)"]
    S --> P["Perception Layer<br/>(Florence-2 / SmolVLM / Moondream2 / Qwen2-VL / Ollama + YOLOv8)"]
    P --> E["Event Extractor & AlertRuleEngine<br/>(sustained_presence, repeat_sighting, motion, proximity, zone, after_hours)"]
    P --> I["Frame Index<br/>(SQLite FTS5 + Vector BLOBs / LanceDB)"]
    E --> I
    I --> A["LangChain Analyst Agent<br/>(Shared InMemorySaver + ContextEditingMiddleware)"]
    A <-->|"8 Tools + On-Demand VLM (inspect_frame)"| P
    A --> API["FastAPI + SSE Stream"]
    API <--> UI["React + Vite + Zustand UI"]
```

### Key Design Decisions

- **Two-Stage "Video RAG" Pipeline:** Heavy VLM inference runs once during video ingest (`caption_video`) and persists captions, bounding-box objects, telemetry, embeddings, events, and alerts into `backend/data/index.db`. Interactive `/chat` queries use fast SQLite FTS5 + cosine similarity + Reciprocal Rank Fusion (`query_hybrid`) and only escalate to `inspect_frame` (on-demand VLM) when captions lack visual detail (e.g., exact counts or colors).
- **Hybrid Interval + Motion Gatekeeper:** Frames are sampled on a configurable heartbeat (`interval`, default `1.0s`) **or** whenever pixel-diff motion exceeds `motion_threshold` (`0.015`) after `min_gap_sec`, reducing redundant VLM calls on static scenes without missing sudden activity.
- **Swappable Backends Across Every Layer:**
  - **Captioners / VLMs:** `florence2`, `smolvlm`, `smolvlm2`, `moondream2`, `qwen2vl`, `blip`, `ollama`.
  - **Object Detector:** Optional `YOLOv8` (`models/yolov8s-visdrone.pt`) running in the same frame loop as the VLM.
  - **Index & Embeddings:** `sqlite` (default, single-file FTS5 + NumPy vector search) and `lancedb`; `ollama` (`embeddinggemma-2:740m`) or `huggingface` (`google/embeddinggemma-2`) for text and image embeddings.
  - **Agent LLMs:** Swappable via TopBar, CLI, or `.env` across `groq`, `cerebras`, `nvidia`, `openrouter`, `ollama`, `gemini`, `mistral`, `huggingface`, and `cloudflare`.
- **Shared Thread Checkpointer & Automatic Context Trimming:** All LLM providers share one `InMemorySaver` checkpointer so switching providers mid-conversation (e.g., if Groq hits a rate limit) preserves context, while `ContextEditingMiddleware` (`ClearToolUsesEdit`) clears older tool payloads automatically to stay within token budgets.
- **In-Process Bounded Job Worker + SSE:** Captioning jobs run on a single-worker `ThreadPoolExecutor` (`uvicorn --workers 1`) and stream live `status`, `progress`, `frame`, and `alert` events over Server-Sent Events (`/caption/jobs/{job_id}/stream`), avoiding external broker overhead for single-machine GPU/CPU execution.

---

## Project Structure

```text
secdrone/
├── backend/
│   ├── pyproject.toml           # Python 3.13+ dependencies & `skyeye` script
│   ├── src/app/
│   │   ├── app.py               # FastAPI entrypoint
│   │   ├── router.py            # REST + SSE endpoints
│   │   ├── service.py           # Video sampling, captioning, detection & indexing loop
│   │   ├── jobs.py              # In-process JobManager with SSE fan-out & cancellation
│   │   ├── telemetry.py         # Telemetry loader, deterministic simulator & pairing
│   │   ├── cli.py               # `skyeye` Typer + Rich CLI
│   │   ├── captioning/          # Swappable VLM backends + YOLOv8 detector + thread-safe cache
│   │   ├── events/              # Object event extractor, AlertRuleEngine & SQLite EventStore
│   │   ├── index/               # SQLiteFrameIndex, LanceDBFrameIndex & embedders
│   │   ├── vlm/                 # FrameStore cache, structured JSON parser & ask_at/ask_search
│   │   └── agent/               # Multi-provider LangChain agent, 8 tools & prompts
│   └── tests/
│       └── test_pipeline.py     # 15 automated unit/integration tests
├── frontend/                    # React 19 + TypeScript + Vite + Tailwind + Zustand UI
├── docs/                        # Requirements, caption benchmarks & event/alert design docs
└── kaggle/                      # Kaggle T4 batch indexing scripts for VIRAT clips
```

---

## Setup & Running

### Prerequisites

- **Python 3.13+** and [`uv`](https://docs.astral.sh/uv/)
- **Node.js 20+** and `npm`
- Optional local inference: [Ollama](https://ollama.com/) (`ollama pull embeddinggemma-2:740m`, `ollama pull gemma4:e4b`)

### 1. Backend Setup

```bash
cd backend
uv sync
```

Create `backend/.env` with at least one LLM provider key (and optional overrides):

```env
AGENT_PROVIDER=groq
GROQ_API_KEY=your_groq_key

# Optional standby / alternative LLM providers
CEREBRAS_API_KEY=your_cerebras_key
CEREBRAS_MODEL=llama-3.3-70b
NVIDIA_API_KEY=your_nvidia_key
NVIDIA_MODEL=meta/llama-3.3-70b-instruct
OPENROUTER_API_KEY=your_openrouter_key
OPENROUTER_MODEL=openai/gpt-4o-mini
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=gemma4:e4b
```

Start the FastAPI server (must use `--workers 1` for in-memory job tracking):

```bash
.venv/bin/uvicorn src.app.app:app --app-dir src --host 0.0.0.0 --port 8000 --workers 1
```

### 2. Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Use the TopBar selectors to choose the **Blip Model** (ingest captioner), **VLM** (`inspect_frame` model), **Embedder Model**, and **LLM** provider.

### 3. CLI Usage (`skyeye`)

```bash
cd backend
.venv/bin/skyeye --help
.venv/bin/skyeye status
.venv/bin/skyeye caption dataset/jojo.mp4 --backend florence2 --interval 1.0
.venv/bin/skyeye search "truck"
.venv/bin/skyeye chat --provider cerebras "What suspicious activity occurred?"
```

---

## Testing & Validation

### Backend Tests (15 tests)

Run the automated test suite from `backend/`:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Coverage in [backend/tests/test_pipeline.py](backend/tests/test_pipeline.py) includes:
- Telemetry generation, JSONL loading, and nearest-timestamp pairing.
- `SQLiteFrameIndex` and `LanceDBFrameIndex` upserts (including special characters), time/object/semantic/FTS5/hybrid RRF queries, and multi-video ID isolation.
- Hybrid interval + motion-triggered captioning loop and optional YOLOv8 detection integration.
- `EventStore` and `AlertRuleEngine` (`sustained_presence`, `repeat_sighting`, `motion_activity`, `after_hours`, `person_vehicle_proximity`, and anti-hallucination `zone=None` guards).
- `JobManager` conflict and error state transitions.
- `FrameStore` extraction, `parse_answer` JSON/fallback parsing, `ask_at`, `agent.chat`, multi-provider model registry, and FastAPI `/health`, `/index/*`, and `/videos/*` endpoints.

### Frontend Typecheck & Production Build

```bash
cd frontend
npm run build
```

Runs `tsc -b && vite build` to verify TypeScript types and bundle integrity.

---

## AI-Assisted Development Notes

AI coding tools were used throughout development to accelerate iteration while keeping human ownership over architecture and verification:
- **Scaffolding & Rapid Prototyping:** Generated initial FastAPI router boilerplate, Zustand store slices, and PyTorch/Transformers captioning wrappers, then refactored into swappable registries (`captioning/registry.py`, `index/registry.py`, `agent/models.py`).
- **Benchmarking & Prompt Tuning:** Compared BLIP, Florence-2, SmolVLM, Moondream2, and Qwen2-VL outputs on sample clips ([docs/CAPTION_COMPARISON.md](docs/CAPTION_COMPARISON.md)) and tuned agent/VLM prompts to eliminate fabricated zone labels and redundant frame re-inspections.
- **Codebase Auditing & Hardening:** Ran structured audits to catch and fix concurrency/locking issues (thread-safe model caches, LanceDB FTS fallback lock), context-window overflow (`ContextEditingMiddleware`), and missing test coverage.
