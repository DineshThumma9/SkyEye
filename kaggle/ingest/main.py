"""Kaggle ingest: caption the 15 VIRAT slices with cached Florence-2, export index.db."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
import zipfile
from pathlib import Path

# The app pins transformers <4.50 (Florence-2 remote code); Kaggle ships newer.
subprocess.run(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "transformers==4.49.0",
        "huggingface-hub>=0.26,<1.0",
        "pydantic-settings",
        "einops",
        "timm",
        "accelerate",
        "opencv-python-headless",
        "lancedb>=0.41.0",
        "pyarrow",
    ],
    check=True,
)

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input/secdrone-ingest-data")
MODEL_ROOT = Path("/kaggle/input/notebooks/ductdynamic/secdrone-model-cache/models")
FLORENCE = MODEL_ROOT / "florence2-base"

# Kaggle uploads directories as archives, so unpack them into the working dir.
SRC_ROOT = WORK / "backend_src"
VIDEO_ROOT = WORK / "videos"
for archive, target in (
    (INPUT / "src.zip", SRC_ROOT),
    (INPUT / "videos.zip", VIDEO_ROOT),
):
    if not archive.exists():
        raise FileNotFoundError(archive)
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(target)

# Config reads these at import time, so set them before importing the app.
os.environ["DATA_DIR"] = str(WORK / "data")
sys.path.insert(0, str(SRC_ROOT))

from app.index import clear_index_cache, get_index  # noqa: E402
from app.index.base import FrameRecord  # noqa: E402
from app.service import caption_video  # noqa: E402

if not (FLORENCE / "config.json").exists():
    raise FileNotFoundError(f"cached Florence-2 weights missing: {FLORENCE}")

videos = sorted(VIDEO_ROOT.glob("flight2_tape1_clip?/*.mp4"))
if len(videos) != 15:
    raise RuntimeError(f"expected 15 clips, found {len(videos)}")
print(f"found {len(videos)} clips", flush=True)

started = time.time()
summary: list[dict] = []
for video in videos:
    t0 = time.time()
    rows = caption_video(
        video_path=video,
        interval=2.0,
        max_frames=30,
        backend="florence2",
        model_id=str(FLORENCE),
        dtype="float16",
        max_side=640,
        motion_threshold=0,  # drone camera moves; sample on interval only
        min_gap_sec=0,
        embed=False,
        embed_image=False,
    )
    elapsed = round(time.time() - t0, 1)
    summary.append(
        {"video": video.name, "frames": len(rows), "seconds": elapsed}
    )
    print(f"done {video.name}: {len(rows)} frames in {elapsed}s", flush=True)

# Build a parallel LanceDB index from the same JSONL output. One caption pass,
# two stores; Lance vectors stay zero (no on-Kaggle embedder available).
lance_dir = WORK / "lance_index"
lance = get_index("lancedb", db_path=lance_dir)
lance_count = 0
for jsonl in sorted((WORK / "data" / "captions").glob("*_florence2_captions.jsonl")):
    for line in jsonl.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        lance.upsert_frame(
            FrameRecord(
                video=row["video"],
                frame_index=row["frame_index"],
                timestamp_sec=row["timestamp_sec"],
                timestamp=row["timestamp"],
                frame_path=row.get("frame_path"),
                caption=row["caption"],
                backend=row["backend"],
                model=row["model"],
                task=row.get("task"),
                trigger=row.get("trigger", "interval"),
                motion_score=row.get("motion_score", 0.0),
                objects=row.get("objects") or [],
                telemetry=row.get("telemetry"),
            )
        )
        lance_count += 1
shutil.make_archive(str(WORK / "lance_index"), "zip", lance_dir)
print(f"lancedb: {lance_count} frames", flush=True)

# Flush SQLite/WAL, then produce a standalone, portable copy.
clear_index_cache()
db = WORK / "data" / "index.db"
out = WORK / "virat.db"
if not db.exists():
    raise FileNotFoundError(db)
con = sqlite3.connect(db)
con.execute("PRAGMA wal_checkpoint(TRUNCATE);")
con.execute(f"VACUUM INTO '{out}'")
con.close()

manifest = {
    "source_videos": summary,
    "total_frames": sum(s["frames"] for s in summary),
    "lance_frames": lance_count,
    "elapsed_sec": round(time.time() - started, 1),
    "db_bytes": out.stat().st_size,
}
(WORK / "ingest_manifest.json").write_text(json.dumps(manifest, indent=2))
print(json.dumps(manifest, indent=2), flush=True)
