#!/usr/bin/env python3
"""Cover and sections 1–2 of the SkyEye report."""

from __future__ import annotations

from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

import report_style as S


def _cell_line(cell, text: str, size: float, color: str, bold: bool = False, before: float = 0, after: float = 0):
    p = cell.paragraphs[0] if not cell.paragraphs[0].text and not cell.paragraphs[0].runs else cell.add_paragraph()
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.05
    run = p.add_run(text)
    run.bold = bold
    run.font.size = Pt(size)
    run.font.color.rgb = S.rgb(color)
    S.set_run_font(run)
    return p


def cover(doc) -> None:
    panel = doc.add_table(rows=1, cols=1)
    panel.autofit = False
    panel.alignment = WD_TABLE_ALIGNMENT.CENTER
    S.table_width(panel)
    S.no_borders(panel)
    row = panel.rows[0]
    S.cant_split(row)
    S.row_height(row, 3.25)
    cell = row.cells[0]
    cell.width = Inches(S.CONTENT_WIDTH)
    S.shade_cell(cell, S.NAVY)
    S.cell_margins(cell, 0.34, 0.36, 0.32, 0.36)
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(8)
    run = p.add_run("FLYTBASE  ·  AI ENGINEER ASSIGNMENT  ·  TECHNICAL REPORT")
    run.bold = True
    run.font.size = Pt(7.2)
    run.font.color.rgb = S.rgb("93C5FD")
    S.set_run_font(run)
    S.letter_space(run, 34)

    p = cell.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 0.95
    run = p.add_run("SkyEye")
    run.bold = True
    run.font.size = Pt(43)
    run.font.color.rgb = S.rgb(S.WHITE)
    S.set_run_font(run)

    p = cell.add_paragraph()
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(12)
    run = p.add_run("A Drone Security Analyst Agent")
    run.font.size = Pt(16)
    run.font.color.rgb = S.rgb("E2E8F0")
    S.set_run_font(run)

    p = cell.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(12)
    p.paragraph_format.line_spacing = 1.28
    run = p.add_run(
        "Two-stage video intelligence: ingest once, store everything, query many times."
    )
    run.font.size = Pt(10.2)
    run.font.color.rgb = S.rgb("CBD5E1")
    S.set_run_font(run)

    p = cell.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    run = p.add_run("INGEST ONCE   ·   STORE EVERYTHING   ·   QUERY MANY TIMES")
    run.bold = True
    run.font.size = Pt(7.4)
    run.font.color.rgb = S.rgb("93C5FD")
    S.set_run_font(run)
    S.letter_space(run, 20)

    S.spacer(doc, 8)

    stats = doc.add_table(rows=1, cols=4)
    stats.autofit = False
    stats.alignment = WD_TABLE_ALIGNMENT.CENTER
    S.table_width(stats)
    S.table_borders(stats, top=S.LINE, bottom=S.LINE, inside=None, vertical=S.LINE_LIGHT)
    values = [
        ("9", "AGENT TOOLS"),
        ("6", "ALERT RULES"),
        ("27", "TESTS PASSING"),
        ("1", "SQLITE INDEX"),
    ]
    for index, (number, label) in enumerate(values):
        cell = stats.rows[0].cells[index]
        cell.width = Inches(S.CONTENT_WIDTH / 4)
        S.shade_cell(cell, S.PAPER)
        S.cell_margins(cell, 0.09, 0.05, 0.08, 0.05)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run(number)
        run.bold = True
        run.font.size = Pt(18)
        run.font.color.rgb = S.rgb(S.NAVY)
        S.set_run_font(run)
        p = cell.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run(label)
        run.bold = True
        run.font.size = Pt(6.3)
        run.font.color.rgb = S.rgb(S.MUTED)
        S.set_run_font(run)
        S.letter_space(run, 16)

    S.spacer(doc, 10)

    S.body(
        doc,
        "SkyEye converts drone patrol footage and telemetry into a queryable security record. "
        "It samples frames by interval or motion, captions them with Florence-2, grounds detections "
        "with an aerial YOLOv8 checkpoint, evaluates deterministic alert rules, and indexes frames, "
        "events, and alerts in one SQLite file. A LangChain agent answers questions over that index "
        "through nine tools and escalates to a vision model only when visual verification is required.",
        size=9.3,
        after=8,
    )

    label = doc.add_paragraph()
    label.paragraph_format.space_before = Pt(0)
    label.paragraph_format.space_after = Pt(4)
    run = label.add_run("CONTENTS")
    run.bold = True
    run.font.size = Pt(6.8)
    run.font.color.rgb = S.rgb(S.BLUE)
    S.set_run_font(run)
    S.letter_space(run, 28)

    items = [
        ("01", "Problem and specification", "06", "Design evolution"),
        ("02", "System architecture", "07", "Product surface"),
        ("03", "Ingestion pipeline", "08", "Verification and results"),
        ("04", "Storage and retrieval", "09", "AI-assisted development"),
        ("05", "Agent design and tools", "10", "Limits and roadmap"),
        ("", "", "", "Appendix — Reproduction"),
    ]
    toc = doc.add_table(rows=len(items), cols=4)
    toc.autofit = False
    toc.alignment = WD_TABLE_ALIGNMENT.CENTER
    S.table_width(toc)
    S.no_borders(toc)
    widths = [0.3, 3.15, 0.3, 3.05]
    for row in toc.rows:
        S.cant_split(row)
        for c, width in enumerate(widths):
            row.cells[c].width = Inches(width)
            S.cell_margins(row.cells[c], 0.012, 0.0, 0.012, 0.04)
    for r, (n1, t1, n2, t2) in enumerate(items):
        for c, text in ((0, n1), (1, t1), (2, n2), (3, t2)):
            cell = toc.rows[r].cells[c]
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            run = p.add_run(text)
            run.font.size = Pt(8.0)
            if c in (0, 2):
                run.bold = True
                run.font.color.rgb = S.rgb(S.BLUE)
            else:
                run.font.color.rgb = S.rgb(S.SLATE)
            S.set_run_font(run)

    S.spacer(doc, 10)

    meta = doc.add_paragraph()
    meta.paragraph_format.space_before = Pt(0)
    meta.paragraph_format.space_after = Pt(2)
    S.paragraph_border(meta, "top", S.LINE, 4, 4)
    for label_text, value_text, gap in (
        ("AUTHOR  ", "Dinesh Thumma", "      "),
        ("DATE  ", "December 1, 2026", ""),
    ):
        run = meta.add_run(label_text)
        run.bold = True
        run.font.size = Pt(6.4)
        run.font.color.rgb = S.rgb(S.MUTED)
        S.set_run_font(run)
        run = meta.add_run(value_text + gap)
        run.font.size = Pt(8.2)
        run.font.color.rgb = S.rgb(S.NAVY)
        S.set_run_font(run)

    meta2 = doc.add_paragraph()
    meta2.paragraph_format.space_before = Pt(0)
    meta2.paragraph_format.space_after = Pt(0)
    for label_text, value_text, gap in (
        ("REPOSITORY  ", "secdrone", "      "),
        ("WALKTHROUGH  ", "skyeye_demo_final.mp4  ·  2:13", ""),
    ):
        run = meta2.add_run(label_text)
        run.bold = True
        run.font.size = Pt(6.4)
        run.font.color.rgb = S.rgb(S.MUTED)
        S.set_run_font(run)
        run = meta2.add_run(value_text + gap)
        run.font.size = Pt(8.0)
        run.font.color.rgb = S.rgb(S.SLATE)
        S.set_run_font(run)


def section_problem(doc) -> None:
    S.h1(doc, "01", "Problem & specification", "A patrol becomes a queryable security record", break_before=True)
    S.lead(
        doc,
        "A docked drone monitoring a fixed property produces hours of video and a telemetry stream, "
        "but no searchable record. Review is manual, alerts are reactive, and evidence is scattered "
        "across files. SkyEye turns each patrol into a structured, cited security log that an operator "
        "can question in natural language.",
    )

    S.h2(doc, "1.1  Value to a property owner")
    S.body(
        doc,
        "The product is not a live video wall. It is an analyst that has already watched the footage: "
        "it surfaces what happened, where, and when; flags rule violations as they occur; and lets an "
        "owner audit a day of patrols without scrubbing a timeline.",
    )
    S.bullet(
        doc,
        "**Automated monitoring** — every sampled frame is captioned, detected, geotagged, and stored, "
        "so coverage does not depend on a human watching.",
    )
    S.bullet(
        doc,
        "**Evidence with provenance** — answers cite a video, timestamp, and zone; alerts are generated "
        "by explicit rules, not model judgement.",
    )
    S.bullet(
        doc,
        "**Post-flight auditability** — hybrid search, timelines, object lookup, and event/alert queries "
        "support investigations after the drone lands.",
    )
    S.bullet(
        doc,
        "**Bounded operating cost** — heavy vision inference happens once at ingest; most questions are "
        "answered from SQLite, and VLM calls are explicit and cached.",
    )

    S.h2(doc, "1.2  Key requirements")
    S.numbered(
        doc,
        1,
        "**Multimodal ingestion and logging.** Pair sampled frames with GPS/altitude telemetry, caption "
        "each frame, detect people and vehicles with an aerial detector, and persist time, zone, objects, "
        "and evidence.",
    )
    S.numbered(
        doc,
        2,
        "**Deterministic security alerting.** Evaluate behavioural rules for restricted zones, sustained "
        "presence, repeat sightings, person-vehicle proximity, motion spikes, and after-hours activity, "
        "with cooldowns so operators are not flooded.",
    )
    S.numbered(
        doc,
        3,
        "**Frame-level indexing and conversational QA (bonus).** Index every frame for lexical, semantic, "
        "and spatial retrieval; expose timeline, object, event, and alert queries; support one-sentence "
        "summaries and multi-turn follow-up with on-demand VLM inspection.",
    )
    S.body(
        doc,
        "The prototype also has to be operable: a single-command setup, a UI and CLI, reproducible tests, "
        "and a demo. Those are treated as product requirements, not extras.",
        before=2,
    )

    S.h2(doc, "1.3  Assumptions")
    S.bullet(
        doc,
        "**Fixed property, one drone.** The prototype assumes a docked drone flying repeated patrols over "
        "one site; multi-site tenancy is out of scope.",
    )
    S.bullet(
        doc,
        "**Aerial footage is the target.** VIRAT is used because its top-down perspective, camera jitter, "
        "and clutter are closer to docked-drone surveillance than ground-level video.",
    )
    S.bullet(
        doc,
        "**Telemetry is optional.** If no telemetry is supplied, a deterministic patrol loop is generated. "
        "Zones stay `None` unless explicitly provided, so the system does not invent a location.",
    )
    S.bullet(
        doc,
        "**Consumer hardware.** Model choices favour CPU throughput and bounded memory: a 12 GB RAM, "
        "CPU-only machine is the reference environment.",
    )
    S.bullet(
        doc,
        "**Alerts are assistive.** Rules flag activity for human review; they do not autonomously dispatch "
        "or enforce.",
    )

    S.h2(doc, "1.4  Core principle")
    S.callout(
        doc,
        "Two-stage video RAG",
        "Heavy perception runs once during ingest and is persisted. Interactive questions run over the "
        "index first; a vision model is an explicit escalation, not the default query path. This is the "
        "difference between a demo that can answer one question and a system that can answer many "
        "questions over the same footage.",
    )


def section_architecture(doc) -> None:
    S.h1(doc, "02", "System architecture", "Two stages, one index, one service", break_before=True)
    S.lead(
        doc,
        "SkyEye is a two-stage video RAG system. Stage One converts video and telemetry into indexed "
        "evidence. Stage Two lets a LangChain agent query that evidence. Both stages share one FastAPI "
        "service, one SQLite system of record, and one React/CLI surface.",
    )
    S.figure(
        doc,
        "architecture.png",
        7.0,
        1,
        "As-built architecture. Stage One writes frames, embeddings, events, and alerts to one SQLite index; "
        "Stage Two queries that index through nine tools and escalates to a VLM only for frame inspection.",
    )

    S.h2(doc, "2.1  Stage One — ingest once")
    S.body(
        doc,
        "Ingest is a batch pipeline with a live progress stream. `caption_video()` samples frames, runs "
        "Florence-2 and the aerial detector, pairs each frame with the nearest telemetry point, extracts "
        "events, evaluates alert rules, embeds captions and images in batches, and upserts everything into "
        "the index. The same pass writes a JSONL caption log and, when configured, the LanceDB index.",
    )
    S.bullet(doc, "Sampling is **interval OR motion**; static scenes do not pay model cost.")
    S.bullet(doc, "Detection is **independent of captioning**; YOLO supplies grounded boxes, while the caption supplies language.")
    S.bullet(doc, "Alerts are evaluated **in the same frame loop**, so they fire during ingest rather than after a second pass.")
    S.bullet(doc, "Writes are **batched** (`batch_size=32` by default), then committed once per batch.")
    S.bullet(doc, "A `JobManager` runs the pass in a single worker and streams `status`, `progress`, `frame`, and `alert` events over SSE.")

    S.h2(doc, "2.2  Stage Two — query many times")
    S.body(
        doc,
        "`POST /chat` is a synchronous JSON request. The agent loads the session thread from a shared "
        "`InMemorySaver`, chooses tools, reads the index, and returns a final answer plus a tool-call trace. "
        "`inspect_frame` is the only tool that invokes a VLM; it extracts a frame through `FrameStore`, asks "
        "the configured backend, and caches the result.",
    )
    S.callout(
        doc,
        "SSE is only for jobs",
        "Caption jobs stream over SSE; `/chat` does not. Keeping the agent response as one JSON body makes "
        "the API simple to test and the UI simple to reason about. Token streaming would be a separate contract.",
        fill=S.GREEN_PALE,
        edge=S.GREEN,
    )

    S.h2(doc, "2.3  Component responsibilities")
    S.table(
        doc,
        ["Layer", "Module", "Responsibility"],
        [
            ["API", "`app.py`, `router.py`", "REST endpoints, SSE job streams, CORS, request validation"],
            ["Ingest", "`service.py`", "Sampling, telemetry pairing, captioning, detection, batching, event/alert writes"],
            ["Perception", "`captioning/`", "Captioner registry, VLM backends, YOLOv8 detector, model cache"],
            ["Events", "`events/`", "Object normalization, six alert rules, event/alert store"],
            ["Index", "`index/`", "FrameIndex contract, SQLite/LanceDB, text/image embedders"],
            ["VLM queries", "`vlm/`", "FrameStore, answer parsing, point/search queries"],
            ["Agent", "`agent/`", "Nine tools, provider registry, prompt, checkpointer, middleware"],
            ["Jobs", "`jobs.py`", "Single-worker pool, job state, SSE fan-out, cancellation"],
            ["Surface", "`frontend/`, `cli.py`", "React workspace, Typer + Rich CLI"],
        ],
        widths=[1.05, 1.55, 4.4],
        number=1,
        caption="Component boundaries. Each layer has a narrow contract and can be replaced without rewriting the pipeline.",
        first_col_bold=True,
    )

    S.h2(doc, "2.4  Storage model")
    S.body(
        doc,
        "`backend/data/index.db` is the system of record. It holds `frames`, `frame_objects`, `frames_fts` "
        "(FTS5), `frames_rtree` (R*Tree), `events`, and `alerts`. WAL mode is enabled; a process-wide lock "
        "and a per-connection lock serialize writes. There is no separate `events.db` in the running application.",
    )
    S.body(
        doc,
        "LanceDB is an alternative `FrameIndex` stored as a directory. It implements lexical and vector "
        "retrieval, but not `query_nearby`; `search_nearby` returns a graceful message rather than pretending "
        "the query ran.",
    )

    S.h2(doc, "2.5  Request paths")
    S.table(
        doc,
        ["Path", "Flow"],
        [
            ["Ingest", "`POST /caption/jobs` → `JobManager` → `caption_video()` → SQLite + JSONL → SSE `frame`/`alert` → `done`"],
            ["Query", "`POST /chat` → cached agent → tools → `index.db` → optional `inspect_frame` → JSON answer + trace"],
        ],
        widths=[1.1, 5.9],
        number=2,
        caption="The two request paths. Only the ingest path streams; the query path returns one JSON response.",
        first_col_bold=True,
    )
