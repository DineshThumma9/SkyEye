"""Unified Typer + Rich CLI (`skyeye`) for Drone Security Analyst."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.json import JSON
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.table import Table

from .agent import chat as agent_chat
from .captioning import available_backends
from .config import (
    ASK_BACKENDS,
    BACKEND_DIR,
    DATASET_DIR,
    DEFAULT_ASK_BACKEND,
    DEFAULT_BACKEND,
    FRAMES_DIR,
    settings,
)
from .index import (
    available_embedders,
    available_image_embedders,
    available_index_backends,
    get_embedder,
    get_index,
)
from .service import caption_video
from .vlm import ask_at, ask_image, ask_search

VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".webm")

console = Console()
cli = typer.Typer(
    name="skyeye",
    help="Unified CLI for Drone Security Analyst (run with no args for interactive menu).",
    rich_markup_mode="rich",
)


def _list_videos() -> list[Path]:
    if not DATASET_DIR.exists():
        return []
    return sorted(
        p for p in DATASET_DIR.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    )


def _list_frames(limit: int = 20) -> list[Path]:
    if not FRAMES_DIR.exists():
        return []
    files = [
        p
        for p in FRAMES_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files[:limit]


def resolve_video(name_or_path: str) -> Path:
    """Resolve a full path, relative path, filename, or video stem (e.g. `jojo`)."""
    raw = Path(name_or_path)
    candidates = [raw, BACKEND_DIR / raw, DATASET_DIR / raw]
    if not raw.suffix:
        candidates.extend(DATASET_DIR / f"{name_or_path}{ext}" for ext in VIDEO_EXTS)

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"video not found: {name_or_path!r} (checked {DATASET_DIR})"
    )


def _prompt_choice(title: str, options: list[str], default: int = 1) -> str:
    table = Table(show_header=False, box=None, padding=(0, 1))
    for idx, opt in enumerate(options, start=1):
        tag = "[dim](default)[/dim]" if idx == default else ""
        table.add_row(f"[cyan]{idx}.[/cyan]", f"{opt} {tag}")
    console.print(table)

    while True:
        raw = Prompt.ask(title, default=str(default)).strip()
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return options[int(raw) - 1]
        if raw in options:
            return raw
        console.print(f"[red]Enter 1-{len(options)} or a valid option name.[/red]")


def _pick_video() -> Path:
    videos = _list_videos()
    if not videos:
        return resolve_video(Prompt.ask("Video path"))
    labels = [v.name for v in videos] + ["<enter custom path>"]
    choice = _prompt_choice("Select video", labels, default=1)
    if choice == "<enter custom path>":
        return resolve_video(Prompt.ask("Video path"))
    return DATASET_DIR / choice


def _pick_ask_backend() -> str:
    preferred = "ollama" if "ollama" in ASK_BACKENDS else DEFAULT_ASK_BACKEND
    return _prompt_choice(
        "Select VLM backend",
        ASK_BACKENDS,
        default=ASK_BACKENDS.index(preferred) + 1,
    )


def _render_search_results(rows: list[dict], title: str) -> None:
    if not rows:
        console.print("[yellow]No matching frames found.[/yellow]")
        return
    table = Table(title=title, show_lines=True)
    table.add_column("Time", style="cyan", no_wrap=True)
    table.add_column("Zone", style="magenta", no_wrap=True)
    table.add_column("Trigger", style="green", no_wrap=True)
    table.add_column("Score", justify="right", style="yellow", no_wrap=True)
    table.add_column("Caption")
    for row in rows:
        zone = (row.get("telemetry") or {}).get("zone", "-")
        score = f"{row['score']:.4f}" if "score" in row else "-"
        table.add_row(
            str(row.get("timestamp", "-")),
            str(zone),
            str(row.get("trigger", "-")),
            score,
            str(row.get("caption", "")),
        )
    console.print(table)


def _interactive_caption() -> None:
    video = _pick_video()
    backends = available_backends()
    backend = _prompt_choice(
        "Caption backend", backends, default=backends.index(DEFAULT_BACKEND) + 1
    )
    interval = float(Prompt.ask("Interval seconds", default=str(settings.default_interval)))
    motion_threshold = float(
        Prompt.ask(
            "Motion threshold (0 disables)",
            default=str(settings.default_motion_threshold),
        )
    )
    max_side_raw = Prompt.ask(
        "Max side pixels (0 disables)", default=str(settings.default_max_side)
    )
    max_frames_raw = Prompt.ask("Max frames (blank for all)", default="")
    caption_video(
        video_path=video,
        interval=interval,
        max_frames=int(max_frames_raw) if max_frames_raw else None,
        backend=backend,
        max_side=int(max_side_raw) or None,
        motion_threshold=motion_threshold,
    )


def _run_interactive_ask(ask_fn) -> None:
    question = Prompt.ask("Question", default="What is happening in this frame?")
    backend = _pick_ask_backend()
    verify = Confirm.ask("Verify objects with Florence-2 <OD>?", default=True)
    with console.status("[bold cyan]Running VLM...[/bold cyan]"):
        res = ask_fn(question, backend, verify)
    console.print(Panel(JSON.from_data(res), title="VLM Response", border_style="cyan"))


def _interactive_ask_video() -> None:
    video = _pick_video()
    ts = Prompt.ask("Timestamp (seconds or mm:ss, blank to search captions)", default="")
    _run_interactive_ask(
        lambda q, b, v: ask_at(video, q, ts, backend=b, verify=v)
        if ts
        else ask_search(video, q, backend=b, verify=v)
    )


def _interactive_ask_image() -> None:
    frames = _list_frames()
    if frames:
        labels = [str(f.relative_to(BACKEND_DIR)) for f in frames] + [
            "<enter custom path>"
        ]
        choice = _prompt_choice("Select frame", labels, default=1)
        path = (
            Path(Prompt.ask("Image path"))
            if choice == "<enter custom path>"
            else BACKEND_DIR / choice
        )
    else:
        path = Path(Prompt.ask("Image path"))
    _run_interactive_ask(lambda q, b, v: ask_image(path, q, backend=b, verify=v))


def _interactive_search() -> None:
    mode = _prompt_choice("Search mode", ["semantic", "object", "time"], default=1)
    videos = _list_videos()
    video_filter: str | None = None
    if videos:
        v_labels = ["<all videos>"] + [v.name for v in videos]
        picked = _prompt_choice("Filter by video", v_labels, default=1)
        if picked != "<all videos>":
            video_filter = picked

    store = get_index("sqlite")
    if mode == "semantic":
        query = Prompt.ask("Semantic query")
        top_k = int(Prompt.ask("Top K", default="5"))
        with console.status("[bold cyan]Embedding & searching...[/bold cyan]"):
            vec = get_embedder("ollama").embed_one(query)
            rows = store.query_semantic(vec.tolist(), top_k=top_k, video=video_filter)
        _render_search_results(rows, f"Semantic Search: {query!r}")
    elif mode == "object":
        label = Prompt.ask("Object label (e.g. truck, person)")
        rows = store.query_object(label=label, video=video_filter)
        _render_search_results(rows, f"Object Filter: {label!r}")
    else:
        start_raw = Prompt.ask("Start seconds (blank for beginning)", default="")
        end_raw = Prompt.ask("End seconds (blank for end)", default="")
        rows = store.query_time(
            start_sec=float(start_raw) if start_raw else None,
            end_sec=float(end_raw) if end_raw else None,
            video=video_filter,
        )
        _render_search_results(rows, "Time Range Results")


def _interactive_agent_chat(
    provider: str | None = None,
    model: str | None = None,
    session: str = "cli",
) -> None:
    console.print("[dim]Agent chat. Type 'exit' or leave blank to quit.[/dim]")
    while True:
        question = Prompt.ask("You", default="").strip()
        if not question or question.lower() in {"exit", "quit"}:
            return
        try:
            with console.status("[bold cyan]Analyst thinking...[/bold cyan]"):
                result = agent_chat(
                    question,
                    session_id=session,
                    provider=provider,
                    model=model,
                )
        except Exception as exc:
            console.print(f"[red]Error:[/red] {exc}")
            continue
        console.print(Panel(result["answer"], title="SkyEye", border_style="cyan"))
        if result["tool_calls"]:
            names = ", ".join(
                call.get("name") or "?" for call in result["tool_calls"]
            )
            console.print(f"[dim]tools: {names}[/dim]")


def _interactive_menu() -> None:
    actions = [
        "Process video (caption + motion + telemetry + index)",
        "Ask VLM about a video timestamp",
        "Ask VLM about a standalone image/frame",
        "Search index (semantic / object / time)",
        "Chat with analyst agent",
        "Show status",
        "Exit",
    ]
    while True:
        console.print(Panel.fit("[bold cyan]skyeye[/bold cyan] — Drone Security Analyst"))
        choice = _prompt_choice("Choose action", actions, default=1)
        try:
            if choice.startswith("Process video"):
                _interactive_caption()
            elif choice.startswith("Ask VLM about a video"):
                _interactive_ask_video()
            elif choice.startswith("Ask VLM about a standalone"):
                _interactive_ask_image()
            elif choice.startswith("Search index"):
                _interactive_search()
            elif choice.startswith("Chat with analyst"):
                _interactive_agent_chat()
            elif choice == "Show status":
                status()
            else:
                return
        except (KeyboardInterrupt, EOFError):
            console.print()
            return
        except Exception as exc:
            console.print(f"[red]Error:[/red] {exc}")


@cli.callback(invoke_without_command=True)
def root(ctx: typer.Context) -> None:
    """Launch the interactive menu when no subcommand is provided."""
    if ctx.invoked_subcommand is None:
        _interactive_menu()


@cli.command()
def status() -> None:
    """Show dataset videos, indexed frame counts, and available backends."""
    videos = _list_videos()
    store = get_index("sqlite")

    vid_table = Table(title="Dataset & Index Status")
    vid_table.add_column("Video", style="cyan")
    vid_table.add_column("Indexed Frames", justify="right", style="green")
    for v in videos:
        vid_table.add_row(v.name, str(store.count(v.name)))
    vid_table.add_row("[bold]Total[/bold]", f"[bold]{store.count()}[/bold]")
    console.print(vid_table)

    cfg = Table(show_header=False, box=None)
    cfg.add_row("[cyan]Caption backends:[/cyan]", ", ".join(available_backends()))
    cfg.add_row("[cyan]Ask backends:[/cyan]", ", ".join(ASK_BACKENDS))
    cfg.add_row("[cyan]Index backends:[/cyan]", ", ".join(available_index_backends()))
    cfg.add_row("[cyan]Embedders:[/cyan]", ", ".join(available_embedders()))
    cfg.add_row("[cyan]Image embedders:[/cyan]", ", ".join(available_image_embedders()))
    console.print(Panel(cfg, title="Available Components", border_style="dim"))


@cli.command()
def chat(
    question: Optional[str] = typer.Argument(
        None, help="Question for the analyst agent"
    ),
    provider: str = typer.Option(
        settings.agent_provider, help="Agent provider: groq or ollama"
    ),
    model: Optional[str] = typer.Option(None, help="Override the model id"),
    session: str = typer.Option("cli", help="Conversation id for follow-up memory"),
) -> None:
    """Chat with the SkyEye analyst agent (tools + system prompt)."""
    if not question:
        _interactive_agent_chat(provider=provider, model=model, session=session)
        return

    try:
        with console.status("[bold cyan]Analyst thinking...[/bold cyan]"):
            result = agent_chat(
                question,
                session_id=session,
                provider=provider,
                model=model,
            )
    except Exception as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(1) from exc

    console.print(Panel(result["answer"], title="SkyEye", border_style="cyan"))
    if result["tool_calls"]:
        names = ", ".join(
            call.get("name") or "?" for call in result["tool_calls"]
        )
        console.print(f"[dim]tools: {names}[/dim]")


@cli.command()
def caption(
    video: Optional[str] = typer.Argument(
        None, help="Video path, filename, or stem (e.g. jojo)"
    ),
    interval: float = typer.Option(
        settings.default_interval, help="Heartbeat interval in seconds"
    ),
    max_frames: Optional[int] = typer.Option(None, help="Stop after N sampled frames"),
    backend: str = typer.Option(DEFAULT_BACKEND, help="Captioning backend"),
    model: Optional[str] = typer.Option(
        None, "--model", help="Model id or local path (overrides backend default)"
    ),
    dtype: Optional[str] = typer.Option(
        None, "--dtype", help="float32, float16, or bfloat16 (backend default)"
    ),
    max_side: int = typer.Option(
        settings.default_max_side, help="Max side pixels (0 disables)"
    ),
    motion_threshold: float = typer.Option(
        settings.default_motion_threshold,
        help="Changed-pixel fraction for motion trigger (0 disables)",
    ),
    min_gap: float = typer.Option(
        settings.default_min_gap_sec, help="Cooldown seconds between motion triggers"
    ),
    no_embed: bool = typer.Option(False, "--no-embed", help="Skip text embeddings"),
    no_image_embed: bool = typer.Option(
        False, "--no-image-embed", help="Skip image embeddings"
    ),
    detect: bool = typer.Option(
        settings.default_detect, "--detect/--no-detect", help="Run optional YOLO object detection"
    ),
) -> None:
    """Caption a video on interval OR motion, pair telemetry, and index."""
    target = resolve_video(video) if video else _pick_video()
    caption_video(
        video_path=target,
        interval=interval,
        max_frames=max_frames,
        backend=backend,
        model_id=model,
        dtype=dtype,
        max_side=max_side or None,
        motion_threshold=motion_threshold,
        min_gap_sec=min_gap,
        embed=not no_embed,
        embed_image=not no_image_embed,
        detect=detect,
    )


@cli.command()
def ask(
    question: str = typer.Argument(..., help="Question to ask the VLM"),
    video: Optional[str] = typer.Option(None, help="Video path, filename, or stem"),
    at: Optional[str] = typer.Option(None, help="Timestamp (seconds or mm:ss)"),
    image: Optional[str] = typer.Option(None, help="Standalone image path"),
    backend: str = typer.Option("ollama", help="Q&A VLM backend"),
    max_side: int = typer.Option(640, help="Max side pixels (0 disables)"),
    verify: bool = typer.Option(False, "--verify", help="Also run Florence-2 <OD>"),
) -> None:
    """Ask a VLM about a video frame, caption search, or standalone image."""
    with console.status("[bold cyan]Running VLM...[/bold cyan]"):
        if image:
            res = ask_image(
                image,
                question,
                backend=backend,
                max_side=max_side or None,
                verify=verify,
            )
        else:
            target = resolve_video(video) if video else _pick_video()
            if at is not None:
                res = ask_at(
                    target,
                    question,
                    at,
                    backend=backend,
                    max_side=max_side or None,
                    verify=verify,
                )
            else:
                res = ask_search(
                    target,
                    question,
                    backend=backend,
                    max_side=max_side or None,
                    verify=verify,
                )
    console.print(Panel(JSON.from_data(res), title="VLM Response", border_style="cyan"))


@cli.command()
def search(
    query: Optional[str] = typer.Argument(None, help="Semantic query text"),
    video: Optional[str] = typer.Option(None, help="Filter by video name/stem"),
    object_label: Optional[str] = typer.Option(None, "--object", help="Object label"),
    start: Optional[float] = typer.Option(None, help="Start seconds"),
    end: Optional[float] = typer.Option(None, help="End seconds"),
    zone: Optional[str] = typer.Option(None, help="Filter by telemetry zone"),
    modality: str = typer.Option("text", help="Embedding modality: text or image"),
    top_k: int = typer.Option(5, help="Max results"),
) -> None:
    """Search indexed frames by semantics, object label, or time range."""
    store = get_index("sqlite")
    video_name = resolve_video(video).name if video else None
    if query:
        with console.status("[bold cyan]Searching...[/bold cyan]"):
            vec = get_embedder("ollama").embed_one(query)
            rows = store.query_semantic(
                vec.tolist(),
                top_k=top_k,
                video=video_name,
                start_sec=start,
                end_sec=end,
                zone=zone,
                object_label=object_label,
                modality=modality,
            )
        _render_search_results(rows, f"Semantic Search: {query!r}")
    elif object_label:
        rows = store.query_object(
            label=object_label,
            video=video_name,
            start_sec=start,
            end_sec=end,
            limit=top_k,
        )
        _render_search_results(rows, f"Object Filter: {object_label!r}")
    else:
        rows = store.query_time(
            start_sec=start,
            end_sec=end,
            video=video_name,
            zone=zone,
            limit=top_k,
        )
        _render_search_results(rows, "Time Range Results")


def main() -> None:
    cli()


if __name__ == "__main__":
    main()
