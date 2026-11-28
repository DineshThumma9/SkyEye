#!/usr/bin/env python3
"""Caption a video at a fixed interval with BLIP and keep timestamps.

Example:
    .venv/bin/python scripts/caption_video.py dataset/kaylani.mp4 --interval 1.0

Outputs (under backend/data by default):
    data/frames/<video>/frame_00001.jpg ...
    data/captions/<video>_captions.jsonl
    data/captions/<video>_captions.csv
    data/captions/<video>_meta.json
    data/captions/<video>_captions.html
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import subprocess
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=True, capture_output=True, text=True)


def probe(video: Path) -> dict:
    out = run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,codec_name",
            "-show_entries",
            "format=duration,size",
            "-of",
            "json",
            str(video),
        ]
    )
    data = json.loads(out.stdout)
    stream = data["streams"][0]
    fmt = data["format"]
    num, den = stream["r_frame_rate"].split("/")
    return {
        "width": stream["width"],
        "height": stream["height"],
        "fps": float(num) / float(den),
        "codec": stream["codec_name"],
        "duration_sec": float(fmt["duration"]),
        "size_bytes": int(fmt["size"]),
    }


def extract_frames(
    video: Path,
    frames_dir: Path,
    interval: float,
    width: int,
    max_frames: int | None,
) -> list[Path]:
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old in frames_dir.glob("frame_*.jpg"):
        old.unlink()

    fps = 1.0 / interval
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video),
        "-vf",
        f"fps={fps:g},scale={width}:-2",
        "-q:v",
        "2",
    ]
    if max_frames:
        cmd += ["-frames:v", str(max_frames)]
    cmd.append(str(frames_dir / "frame_%05d.jpg"))
    run(cmd)
    return sorted(frames_dir.glob("frame_*.jpg"))


def format_ts(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:05.2f}"


def write_html(path: Path, rows: list[dict], meta: dict, frames_dir: Path) -> None:
    items = []
    for row in rows:
        rel = Path(row["frame_path"]).relative_to(frames_dir.parent)
        items.append(
            f"""
            <figure>
              <img src="{html.escape(str(rel))}" loading="lazy" alt="frame {row['frame_id']}">
              <figcaption>
                <span class="ts">{html.escape(row['timestamp'])}</span>
                <span class="cap">{html.escape(row['caption'])}</span>
                <span class="lat">{row['latency_ms']:.0f} ms</span>
              </figcaption>
            </figure>"""
        )

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>BLIP captions — {html.escape(Path(meta['video']).name)}</title>
<style>
  :root {{ color-scheme: dark; }}
  body {{ margin: 0; padding: 24px; background: #111; color: #eee;
         font: 15px/1.45 system-ui, -apple-system, Segoe UI, sans-serif; }}
  h1 {{ font-size: 20px; margin: 0 0 4px; }}
  .meta {{ color: #999; margin-bottom: 20px; font-size: 13px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
           gap: 16px; }}
  figure {{ margin: 0; background: #1b1b1b; border: 1px solid #2a2a2a;
            border-radius: 10px; overflow: hidden; }}
  img {{ width: 100%; display: block; aspect-ratio: 16/10; object-fit: cover; }}
  figcaption {{ padding: 10px 12px; display: flex; flex-direction: column; gap: 4px; }}
  .ts {{ color: #7dd3fc; font-variant-numeric: tabular-nums; font-size: 12px; }}
  .cap {{ color: #f4f4f4; }}
  .lat {{ color: #777; font-size: 11px; }}
</style>
</head>
<body>
  <h1>BLIP captions — {html.escape(Path(meta['video']).name)}</h1>
  <div class="meta">
    {meta['width']}×{meta['height']} · {meta['duration_sec']:.1f}s ·
    every {meta['interval_sec']}s · {len(rows)} frames ·
    model: {html.escape(meta['model'])}
  </div>
  <div class="grid">{''.join(items)}
  </div>
</body>
</html>
"""
    path.write_text(doc, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--interval", type=float, default=1.0, help="seconds between frames")
    parser.add_argument("--width", type=int, default=960, help="saved frame width")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--model", default="Salesforce/blip-image-captioning-base")
    parser.add_argument("--out", type=Path, default=Path("data/captions"))
    parser.add_argument("--frames-dir", type=Path, default=Path("data/frames"))
    parser.add_argument("--prompt", default=None, help="optional BLIP text prompt")
    parser.add_argument("--max-new-tokens", type=int, default=30)
    args = parser.parse_args()

    if not args.video.exists():
        sys.exit(f"video not found: {args.video}")

    meta = probe(args.video)
    stem = args.video.stem
    frames_dir = args.frames_dir / stem
    args.out.mkdir(parents=True, exist_ok=True)

    print(
        f"video: {args.video} "
        f"({meta['duration_sec']:.1f}s, {meta['width']}x{meta['height']}, {meta['fps']:.2f} fps)"
    )
    print(f"extracting frames every {args.interval}s -> {frames_dir}")
    t0 = time.perf_counter()
    frames = extract_frames(
        args.video, frames_dir, args.interval, args.width, args.max_frames
    )
    print(f"extracted {len(frames)} frames in {time.perf_counter() - t0:.1f}s")
    if not frames:
        sys.exit("no frames extracted")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"loading {args.model} on {device} ...")
    t0 = time.perf_counter()
    processor = BlipProcessor.from_pretrained(args.model)
    try:
        model = BlipForConditionalGeneration.from_pretrained(
            args.model, dtype=torch.float32
        )
    except TypeError:
        model = BlipForConditionalGeneration.from_pretrained(
            args.model, torch_dtype=torch.float32
        )
    model.to(device)
    model.eval()
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    print(f"model loaded in {time.perf_counter() - t0:.1f}s")

    rows: list[dict] = []
    t_start = time.perf_counter()
    for i, frame_path in enumerate(frames):
        ts = i * args.interval
        image = Image.open(frame_path).convert("RGB")
        if args.prompt:
            inputs = processor(images=image, text=args.prompt, return_tensors="pt")
        else:
            inputs = processor(images=image, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        t0 = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=args.max_new_tokens)
        latency = time.perf_counter() - t0
        caption = processor.decode(output[0], skip_special_tokens=True).strip()

        row = {
            "video": args.video.name,
            "frame_id": i,
            "timestamp_sec": round(ts, 3),
            "timestamp": format_ts(ts),
            "frame_path": str(frame_path),
            "caption": caption,
            "latency_ms": round(latency * 1000, 1),
        }
        rows.append(row)
        print(f"[{i + 1}/{len(frames)}] {row['timestamp']}  {caption}  ({latency * 1000:.0f} ms)")

    jsonl_path = args.out / f"{stem}_captions.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    csv_path = args.out / f"{stem}_captions.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    total = time.perf_counter() - t_start
    summary = {
        **meta,
        "video": str(args.video),
        "interval_sec": args.interval,
        "frames": len(rows),
        "model": args.model,
        "device": device,
        "total_sec": round(total, 2),
        "avg_latency_ms": round(sum(r["latency_ms"] for r in rows) / len(rows), 1),
    }
    meta_path = args.out / f"{stem}_meta.json"
    meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    html_path = args.out / f"{stem}_captions.html"
    write_html(html_path, rows, summary, frames_dir)

    print(f"\nwrote {jsonl_path}")
    print(f"wrote {csv_path}")
    print(f"wrote {meta_path}")
    print(f"wrote {html_path}")
    print(
        f"done: {len(rows)} captions in {total:.1f}s "
        f"({total / len(rows):.2f}s/frame)"
    )


if __name__ == "__main__":
    main()
