#!/usr/bin/env python3
"""Sections 5–6 of the SkyEye report."""

from __future__ import annotations

import report_style as S


def section_agent(doc) -> None:
    S.h1(
        doc,
        "05",
        "Agent design",
        "An analyst with nine narrow tools",
        break_before=True,
    )
    S.lead(
        doc,
        "The agent is deliberately boring: a tool-calling LangChain agent over a fixed index, with a prompt "
        "that forbids unsupported claims. It does not decide whether an alert exists, and it does not watch "
        "video by default. It retrieves evidence, cites it, and escalates to a VLM only when the evidence is "
        "insufficient.",
    )

    S.h2(doc, "5.1  Runtime composition")
    S.code_block(
        doc,
        [
            "create_agent(",
            "    model=build_model(provider, model),",
            "    tools=TOOLS,",
            "    system_prompt=SYSTEM_PROMPT,",
            "    middleware=[",
            "        ContextEditingMiddleware(",
            "            edits=[ClearToolUsesEdit(trigger=4000, keep=3)],",
            "            token_count_method=\"approximate\",",
            "        )",
            "    ],",
            "    checkpointer=_CHECKPOINTER,",
            "    name=\"skyeye_analyst\",",
            ")",
        ],
        size=7.1,
    )
    S.table(
        doc,
        ["Concern", "Implementation"],
        [
            ["Agent cache", "`_AGENTS[(provider, model)]`, guarded by a lock"],
            ["Memory", "One shared `InMemorySaver`, keyed by `thread_id=session_id`"],
            ["Cross-provider continuity", "Same checkpointer when the provider or model changes"],
            ["Context trimming", "`ClearToolUsesEdit` at about 4,000 tokens; keeps 3 recent tool uses"],
            ["Recursion cap", "`settings.agent_recursion_limit`, default 16"],
            ["Inspect backend", "Request-scoped `ContextVar` from `vlm_backend`, reset in `finally`"],
            ["Response", "`answer`, `session_id`, `provider`, `model`, `tool_calls`, `message_count`"],
        ],
        widths=[1.75, 5.25],
        number=8,
        caption="Agent runtime. The model is cached per provider/model pair, while the checkpointer is shared across pairs.",
        first_col_bold=True,
    )
    S.body(
        doc,
        "The agent is cached per `(provider, model)` pair. The checkpointer is shared across those agents, so "
        "switching from Groq to Ollama mid-conversation does not lose the thread. That choice is intentional: "
        "the tools are video-agnostic, and the index is the single source of truth, so cross-video reasoning "
        "should survive a model switch.",
    )

    S.h2(doc, "5.2  Providers")
    S.body(
        doc,
        "`build_model(provider, model)` resolves a model name in this order: explicit request override, then "
        "`AGENT_MODEL`, then the provider-specific setting. The default provider is Groq with "
        "`openai/gpt-oss-120b`; local Ollama defaults to `gemma4:e4b`.",
    )
    S.body(
        doc,
        "Registered providers: `groq`, `ollama`, `cerebras`, `nvidia`, `openrouter`, `gemini`, `mistral`, "
        "`huggingface`, and `cloudflare`. Temperature defaults to 0.0, timeout to 60 s, and max output tokens "
        "to 2,048. The provider abstraction is what makes the demo portable: a free-tier API, a local model, "
        "or a remote OpenAI-compatible endpoint all sit behind the same `build_model()` call.",
    )

    S.h2(doc, "5.3  Prompt contract")
    S.body(doc, "The system prompt is the behavioural contract:")
    S.bullet(
        doc,
        "**Ground every factual claim in tool output.** Never invent objects, people, timestamps, zones, or events.",
    )
    S.bullet(
        doc,
        "**Cite only timestamps returned by tools**, as `[video @ mm:ss | zone]` or `[video @ mm:ss]` when no zone exists.",
    )
    S.bullet(
        doc,
        "**Start with cheap index tools.** Use `inspect_frame` only when captions are insufficient.",
    )
    S.bullet(
        doc,
        "**Call `inspect_frame` at most once per `(video, timestamp)`.** Do not rephrase and retry the same frame.",
    )
    S.bullet(
        doc,
        "**Say what is missing** when tools return nothing relevant, instead of guessing.",
    )
    S.bullet(
        doc,
        "**Add a recommended action only when alerts or security-relevant observations exist.**",
    )
    S.bullet(
        doc,
        "**Keep answers to 3–6 sentences** unless a summary or detailed timeline is requested.",
    )
    S.body(
        doc,
        "The prompt is paired with tool-level guardrails: compact outputs, clamped limits, explicit empty-result "
        "messages, and a cache that makes repeated VLM calls cheap. Prompt rules alone would not stop a model "
        "from retrying a slow tool; the cache does.",
        before=2,
    )

    S.h2(doc, "5.4  The nine tools")
    S.table(
        doc,
        ["#", "Tool", "What it does", "Key limits"],
        [
            ["1", "`list_videos`", "Lists indexed videos, frame counts, and whether the source file is on disk", "`GROUP BY`; uncapped"],
            ["2", "`search_frames`", "Hybrid FTS + vector search with RRF; filters by video, time, and zone", "`top_k` 1–10"],
            ["3", "`search_nearby`", "Frames within a radius of a coordinate, sorted by Haversine distance", "Default 50 m; limit 1–25"],
            ["4", "`get_timeline`", "Chronological captions and objects for a video or time window", "Limit 1–30"],
            ["5", "`find_object`", "Frames containing a canonical label such as person, truck, or car", "Limit 1–30"],
            ["6", "`get_events`", "Structured events filtered by video, zone, object label, and time", "Limit 1–50"],
            ["7", "`get_alerts`", "Rule firings filtered by severity, rule, or video", "Limit 1–50"],
            ["8", "`summarize_video`", "Frame count, object counts, alert sample, and 12 evenly spaced captions", "One video"],
            ["9", "`inspect_frame`", "On-demand VLM answer for one timestamp, cached per question", "128-entry cache; expensive"],
        ],
        widths=[0.3, 1.35, 3.55, 1.8],
        number=9,
        caption="The complete tool surface. The agent can answer most questions without invoking a VLM.",
        font_size=7.8,
        aligns=[S.WD_ALIGN_PARAGRAPH.CENTER, S.WD_ALIGN_PARAGRAPH.LEFT, S.WD_ALIGN_PARAGRAPH.LEFT, S.WD_ALIGN_PARAGRAPH.LEFT],
    )

    S.h2(doc, "5.5  Tool contract")
    S.body(
        doc,
        "All tools are video-agnostic: a video argument can be a path, filename, stem, or indexed name. "
        "`_resolve_video_name()` tries the filesystem, exact index names, a unique stem, then a unique prefix; "
        "ambiguous prefixes raise a descriptive error. Index tools pass rows through `_slim()`, which keeps "
        "timestamps, zones, coordinates, captions, labels, and scores while dropping bounding boxes, confidence "
        "values, and raw telemetry JSON. The context window is a finite resource; the tool layer protects it.",
    )
    S.bullet(
        doc,
        "**Limits** are clamped by `_limit()`; invalid values fall back to the default rather than reaching SQL.",
    )
    S.bullet(
        doc,
        "**Empty results** return an explanatory message instead of an empty list where that would be ambiguous.",
    )
    S.bullet(
        doc,
        "**Failure isolation** returns an error payload for query, event, summary, spatial, and VLM tools. "
        "`list_videos` is the exception: a database failure propagates.",
    )

    S.h2(doc, "5.6  The inspect_frame cache")
    S.body(
        doc,
        "`inspect_frame` is the only expensive tool. Its cache key is `(filename, round(timestamp, 2), "
        "question.strip().lower(), backend)` and the store is an `OrderedDict` bounded to 128 entries. Two "
        "semantically identical calls — `00:05` vs `5.0`, `How many trucks?` vs `\" how many trucks? \"` — hit "
        "the same entry.",
    )
    S.code_block(
        doc,
        [
            "cache_key = (path.name, ts_sec, question.strip().lower(), backend)",
            "with _INSPECT_LOCK:",
            "    cached = _INSPECT_CACHE.get(cache_key)",
            "    if cached is not None:",
            "        _INSPECT_CACHE.move_to_end(cache_key)",
            "        return cached",
        ],
        size=7.1,
    )
    S.body(
        doc,
        "This is not a micro-optimization. On CPU, a VLM call can take tens of seconds. If the model retries the "
        "same frame until LangGraph reaches its recursion limit, the user sees a failure and the machine spends "
        "minutes on duplicate work. The cache breaks that loop; the recursion cap is the backstop.",
    )
    S.body(
        doc,
        "The tool returns `answer`, `evidence`, `confidence`, `unclear`, `parsed`, `raw`, `backend`, `model`, and "
        "`latency_ms`. `FrameStore` resolves the requested timestamp to the nearest extracted frame, decodes "
        "sequentially, and caches JPEGs on disk. The default inspect backend is SmolVLM; the recorded demo uses "
        "Qwen2.5-VL through Ollama to show the backend is swappable.",
    )

    S.h2(doc, "5.7  Routing guidance")
    S.table(
        doc,
        ["Question", "First tool", "Escalation"],
        [
            ["What footage exists?", "`list_videos`", "—"],
            ["What happened in this clip?", "`get_timeline` or `summarize_video`", "`inspect_frame` for one moment"],
            ["Were there any trucks?", "`find_object`", "`search_frames` for descriptions"],
            ["Anything suspicious?", "`get_alerts`", "`get_events`, `get_timeline`"],
            ["What was near this coordinate?", "`search_nearby`", "`inspect_frame` for confirmation"],
            ["Exact color or count at 00:15?", "`inspect_frame`", "—"],
        ],
        widths=[2.45, 2.25, 2.3],
        number=10,
        caption="Typical routing. The prompt encourages the cheapest tool that can answer the question.",
    )


def section_evolution(doc) -> None:
    S.h1(doc, "06", "Design evolution", "What I tried, what broke, what stayed")
    S.lead(
        doc,
        "Most of the engineering work was not writing the happy path. It was choosing models on evidence, "
        "finding write amplification in LanceDB, and fixing agent loops that only appeared under CPU latency.",
    )

    S.h2(doc, "6.1  Captioner selection: CLIP vs BLIP, then Florence-2")
    S.body(
        doc,
        "I started by comparing CLIP and BLIP. CLIP is an embedding model, not a captioner: it is useful for "
        "similarity, but it cannot produce the frame-level descriptions the event log needs. BLIP could, so I "
        "ran 16-, 24-, and 40-frame experiments with `Salesforce/blip-image-captioning-base`. It was fast, but "
        "the captions were monotonic, lacked spatial detail, and hallucinated objects.",
    )
    S.body(
        doc,
        "To make the choice evidence-based, I benchmarked five backends on identical pixels: frame 153 of "
        "`drisyam.mp4` at 8.958 s, CPU-only, 12 GB RAM. The probe question was deliberately adversarial: does "
        "the frame show a laptop?",
    )
    S.table(
        doc,
        ["Backend", "Model", "Laptop?", "Cold latency", "Role"],
        [
            ["`blip`", "Salesforce/blip-image-captioning-base", "Yes (wrong)", "11.2 s", "Retired baseline"],
            ["`florence2`", "microsoft/Florence-2-base", "No", "23.1 s (+3.0 s `<OD>`)", "Default ingest captioner"],
            ["`smolvlm`", "HuggingFaceTB/SmolVLM-500M-Instruct", "No", "98.3 s", "Default inspect VLM"],
            ["`moondream2`", "vikhyatk/moondream2", "No", "467.9 s", "Optional high-detail"],
            ["`qwen2vl`", "Qwen/Qwen2-VL-2B-Instruct", "No", "1486.5 s*", "Optional high-detail"],
        ],
        widths=[0.8, 2.0, 0.85, 1.45, 1.9],
        number=11,
        caption="Caption benchmark on one identical frame. Cold latency includes model load; Qwen2-VL also includes a 4:45 first-time download.",
        font_size=7.7,
    )
    S.body(
        doc,
        "Florence-2 won the default slot because it was the fastest backend that returned structured boxes and "
        "OCR, and its 23.1 s cold latency plus a 3.0 s `<OD>` pass was still far below SmolVLM's 98.3 s. Pairing "
        "Florence-2 with an aerial YOLO pass gave grounded objects at lower total cost than SmolVLM alone. "
        "SmolVLM became the default on-demand inspector; Qwen2-VL is available but not the default.",
    )
    S.body(
        doc,
        "The trade-off is honest: Florence-2 can still hallucinate. The mitigations are independent detection, "
        "a prompt that forbids unsupported claims, and an explicit VLM escalation path — not the assumption that "
        "any captioner is always right.",
    )

    S.h2(doc, "6.2  Aerial detection: generic YOLO to VisDrone")
    S.body(
        doc,
        "Relying on captioner boxes was not portable across backends, and sending every frame to an LLM was too "
        "slow. I integrated YOLOv8 into the frame loop. The generic checkpoint produced noisy detections on "
        "top-down footage; switching to the VisDrone-tuned `yolov8s-visdrone.pt` (~22 MB) reduced false positives "
        "with little latency cost. Detection confidence is 0.50, and boxes are stored for the UI but stripped "
        "before rows reach the LLM.",
    )

    S.h2(doc, "6.3  LanceDB: the batching insight")
    S.body(
        doc,
        "I added LanceDB for native ANN, but in the first scalability runs it was slower than SQLite as N grew. "
        "The cause was the write path: inserting one frame at a time forced LanceDB to create and compact "
        "fragments on every row. Batching `upsert_frames` calls (32 frames by default) removed that write "
        "amplification.",
    )
    S.body(
        doc,
        "The result changed the role of the two backends. SQLite stayed the default for a single inspectable file "
        "and for R*Tree spatial queries. LanceDB became the scale path, and the benchmark exists to catch a "
        "regression if the write path regresses to per-row inserts.",
    )

    S.h2(doc, "6.4  Context: global checkpointer plus trimming")
    S.body(
        doc,
        "A per-video checkpointer keeps context small but blinds the agent to cross-video patterns. A global "
        "checkpointer enables cross-video reasoning but grows without bound; with a free-tier provider, it hit "
        "token limits on ordinary chats. I kept one shared `InMemorySaver` and added `ContextEditingMiddleware` "
        "with `ClearToolUsesEdit(trigger=4000, keep=3)`.",
    )
    S.body(
        doc,
        "That combination preserves the thread and drops older tool payloads. It also fixed a subtler failure: "
        "after switching providers, the agent would ask which video was meant even though the previous turn had "
        "named it. Sharing the checkpointer across provider-specific agents removed that discontinuity.",
    )

    S.h2(doc, "6.5  The recursion loop")
    S.body(
        doc,
        "On CPU, `inspect_frame` can time out or return `unclear=true`. Early versions retried the same frame "
        "until LangGraph hit its recursion limit. The fix was two-layered: normalize and cache the tool result, "
        "and cap recursion at 16. The cache handles the common case; the cap contains the pathological one.",
    )

    S.h2(doc, "6.6  Safety and grounding")
    S.body(doc, "Three guards are worth calling out because they prevent plausible-but-false output:")
    S.bullet(doc, "**No invented zones.** `generate_telemetry()` leaves `zone=None` unless zones are supplied.")
    S.bullet(doc, "**Path safety.** `safe_resolve()` confines upload and video serving to approved roots; duplicate uploads are renamed rather than overwritten.")
    S.bullet(doc, "**Citation discipline.** The prompt only permits timestamps returned by tools, and the UI renders them as seekable references.")

    S.h2(doc, "6.7  Trade-offs")
    S.table(
        doc,
        ["Decision", "Why", "Cost"],
        [
            ["Ingest once, query many", "VLM inference is the bottleneck; captions and events are reusable", "Index goes stale if video or rules change"],
            ["Deterministic alerts", "Auditable and testable; no LLM in the alert path", "Thresholds need per-site tuning"],
            ["SQLite default", "One file with FTS5, R*Tree, and vectors; easy to inspect", "Not horizontally scalable"],
            ["LanceDB alternative", "Native ANN at larger scale", "No spatial query; batching required"],
            ["Motion gate", "Avoid captioning static frames", "Can miss slow, low-pixel-change activity"],
            ["Shared checkpointer + trimming", "Cross-video context without unbounded growth", "Trimming can drop older evidence"],
            ["Cached inspect_frame", "Prevents slow retries and recursion loops", "Up to 128 answers held in memory"],
            ["Single-worker jobs", "Avoid CPU/GPU thrash and lock contention", "No parallel ingest"],
        ],
        widths=[1.8, 3.1, 2.1],
        number=12,
        caption="The decisions that shaped the system, with their explicit costs.",
        first_col_bold=True,
    )
