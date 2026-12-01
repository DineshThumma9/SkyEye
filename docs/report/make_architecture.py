#!/usr/bin/env python3
"""Render the compact, print-ready architecture figure for the report."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MPath
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "artifacts" / "architecture.png"

INK = "#0f172a"
MUTED = "#475569"
LINE = "#94a3b8"
PANEL = "#f8fafc"
BLUE = "#dbeafe"
BLUE_EDGE = "#3b82f6"
AMBER = "#fef3c7"
AMBER_EDGE = "#d97706"
GREEN = "#dcfce7"
GREEN_EDGE = "#16a34a"
PINK = "#fce7f3"
PINK_EDGE = "#db2777"
SLATE = "#e2e8f0"


def box(ax, x, y, w, h, title, sub=None, fc="#ffffff", ec=LINE, lw=1.3):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        linewidth=lw, edgecolor=ec, facecolor=fc, zorder=3,
    )
    ax.add_patch(patch)
    if sub:
        ax.text(
            x + w / 2, y + h * 0.63, title,
            ha="center", va="center", fontsize=9.6, fontweight="bold",
            color=INK, zorder=4,
        )
        ax.text(
            x + w / 2, y + h * 0.27, sub,
            ha="center", va="center", fontsize=8.0, color=MUTED,
            linespacing=1.25, zorder=4,
        )
    else:
        ax.text(
            x + w / 2, y + h / 2, title,
            ha="center", va="center", fontsize=9.8, fontweight="bold",
            color=INK, zorder=4,
        )


def arrow(ax, start, end, color=MUTED, style="-|>", rad=0.0, ls="-", lw=1.4):
    patch = FancyArrowPatch(
        start, end,
        arrowstyle=style, mutation_scale=13,
        linewidth=lw, color=color, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=4, shrinkB=4, zorder=2,
    )
    ax.add_patch(patch)


def main() -> None:
    fig, ax = plt.subplots(figsize=(13.4, 6.1), dpi=300)
    ax.set_xlim(0, 13.4)
    ax.set_ylim(0, 6.1)
    ax.axis("off")

    # Stage panels
    for x, title, color in (
        (0.18, "STAGE 1  ·  INGEST ONCE", "#eff6ff"),
        (7.02, "STAGE 2  ·  QUERY MANY TIMES", "#fffbeb"),
    ):
        ax.add_patch(
            FancyBboxPatch(
                (x, 1.12), 6.2, 4.72,
                boxstyle="round,pad=0.02,rounding_size=0.16",
                linewidth=1.0, edgecolor="#cbd5e1", facecolor=color,
                linestyle=(0, (5, 4)), alpha=0.65, zorder=0,
            )
        )
        ax.text(
            x + 0.18, 5.62, title,
            ha="left", va="center", fontsize=9.2, fontweight="bold",
            color=MUTED, zorder=5,
        )

    # Stage 1 nodes
    x1, w1 = 0.95, 4.65
    box(ax, x1, 4.62, w1, 0.68, "Drone video + optional telemetry", None, SLATE)
    box(ax, x1, 3.64, w1, 0.68, "Hybrid sampler", "fixed interval OR motion gate", BLUE, BLUE_EDGE)
    box(ax, x1, 2.66, w1, 0.72, "Florence-2 captioner + aerial YOLOv8", "captions, object boxes, zones", BLUE, BLUE_EDGE)
    box(ax, x1, 1.68, w1, 0.68, "Event extractor + alert rules", "events and deterministic alerts", AMBER, AMBER_EDGE)

    for y1, y2 in ((4.62, 4.32), (3.64, 3.38), (2.66, 2.36)):
        arrow(ax, (x1 + w1 / 2, y1), (x1 + w1 / 2, y2))

    # Stage 2 nodes
    x2, w2 = 7.55, 5.15
    box(ax, x2, 4.62, w2, 0.68, "React workspace  /  skyeye CLI", None, SLATE)
    box(ax, x2, 3.64, w2, 0.68, "FastAPI", "/chat  ·  /events  ·  /alerts  ·  jobs + SSE", BLUE, BLUE_EDGE)
    box(ax, x2, 2.66, w2, 0.72, "LangChain analyst agent", "9 tools  ·  shared memory  ·  context trimming", AMBER, AMBER_EDGE)
    box(ax, x2, 1.68, w2, 0.68, "On-demand VLM", "SmolVLM default  ·  128-entry answer cache", PINK, PINK_EDGE)

    for y1, y2 in ((4.62, 4.32), (3.64, 3.38), (2.66, 2.36)):
        arrow(ax, (x2 + w2 / 2, y1), (x2 + w2 / 2, y2))

    # Shared store
    db_x, db_y, db_w, db_h = 5.05, 0.12, 3.25, 0.72
    box(
        ax, db_x, db_y, db_w, db_h,
        "SQLite index.db",
        "frames · FTS5 · R*Tree · vectors · events · alerts",
        GREEN, GREEN_EDGE, lw=1.6,
    )

    # Writes from stage 1
    arrow(ax, (x1 + w1 / 2, 1.68), (db_x + 0.55, db_y + db_h), rad=-0.12)
    ax.text(3.55, 1.03, "batched frames + alerts", ha="center", va="center", fontsize=7.8, color=MUTED, style="italic")

    # Stage 2 reads/writes: route around the VLM box so the arrow stays legible.
    route_x = 6.72
    path = MPath(
        [
            (db_x, db_y + db_h / 2),
            (route_x, db_y + db_h / 2),
            (route_x, 3.02),
            (x2, 3.02),
        ],
        [MPath.MOVETO, MPath.LINETO, MPath.LINETO, MPath.LINETO],
    )
    ax.add_patch(
        FancyArrowPatch(
            path=path, arrowstyle="<|-|>", mutation_scale=13,
            linewidth=1.4, color=MUTED, zorder=2,
        )
    )
    ax.text(
        route_x - 0.14, 1.92, "9 tools\nread / write",
        ha="center", va="center", fontsize=7.1, color=MUTED,
        style="italic", rotation=90, linespacing=1.15,
    )

    # Annotations
    ax.text(0.25, 0.12, "Heavy perception runs once; queries reuse the index.", fontsize=7.6, color=MUTED, style="italic")
    ax.text(13.15, 0.12, "One file · one worker · SSE for jobs", fontsize=7.6, color=MUTED, ha="right", style="italic")

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.02)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
