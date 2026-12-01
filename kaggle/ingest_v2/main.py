"""Kaggle ingest v2: full-rate Moondream2 captions + HF embeddings + both indexes.

Separate kernel/output from the first batch so it is not disturbed.
"""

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

subprocess.run(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "sentence-transformers==6.3.0",
        "pydantic-settings",
        "opencv-python-headless",
        "lancedb>=0.41.0",
        "pyarrow",
    ],
    check=True,
)

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input/secdrone-ingest-data")
MOONDREAM = Path(
    "/kaggle/input/notebooks/ductdynamic/secdrone-model-cache/models/moondream2-2025-06-21"
)
EMBED_MODEL = Path(
    "/kaggle/input/notebooks/ductdynamic/secdrone-embed-cache/models/embeddinggemma-2"
)

for archive, target in (
    (INPUT / "src.zip", WORK / "backend_src"),
    (INPUT / "videos.zip", WORK / "videos"),
):
    if not archive.exists():
        raise FileNotFoundError(archive)
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(target)

os.environ["DATA_DIR"] = str(WORK / "data_v2")
sys.path.insert(0, str(WORK / "backend_src"))

from app.index import clear_index_cache, get_embedder, get_index  # noqa: E402
from app.index.base import FrameRecord  # noqa: E402
from app.service import caption_video  # noqa: E402

for path in (MOONDREAM / "config.json", EMBED_MODEL / "config.json"):
    if not path.exists():
        raise FileNotFoundError(f"cached model missing: {path}")

videos = sorted((WORK / "videos").glob("flight2_tape1_clip?/*.mp4"))
if len(videos) != 15:
    raise RuntimeError(f"expected 15 clips, found {len(videos)}")
print(f"found {len(videos)} clips", flush=True)

started = time.time()
summary: list[dict] = []
for video in videos:
    t0 = time.time()
    rows = caption_video(
        video_path=video,
        interval=1.0,
        max_frames=None,  # take every interval sample
        backend="moondream2",
        model_id=str(MOONDREAM),
        dtype="float16",  # T4 has no native bf16
        max_side=640,
        motion_threshold=0,
        min_gap_sec=0,
        embed=True,
        embedder_backend="huggingface",
        embed_model=str(EMBED_MODEL),
        embed_image=True,
        image_embedder_backend="huggingface",
        image_embed_model=str(EMBED_MODEL),
    )
    elapsed = round(time.time() - t0, 1)
    summary.append({"video": video.name, "frames": len(rows), "seconds": elapsed})
    print(f"done {video.name}: {len(rows)} frames in {elapsed}s", flush=True)

# Replay the same records into LanceDB (vectors included) — one caption pass.
lance_dir = WORK / "lance_v2"
lance = get_index("lancedb", db_path=lance_dir)
text_embedder = get_embedder("huggingface", str(EMBED_MODEL))
lance_count = 0
for jsonl in sorted((WORK / "data_v2" / "captions").glob("*_moondream2_captions.jsonl")):
    for line in jsonl.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        record = FrameRecord(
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
        record.embedding = text_embedder.embed_one(record.index_text()).tolist()
        record.embed_model = str(EMBED_MODEL)
        lance.upsert_frame(record)
        lance_count += 1
shutil.make_archive(str(WORK / "lance_v2"), "zip", lance_dir)
print(f"lancedb: {lance_count} frames", flush=True)

clear_index_cache()
db = WORK / "data_v2" / "index.db"
out = WORK / "virat_v2.db"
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
(WORK / "ingest_v2_manifest.json").write_text(json.dumps(manifest, indent=2))
print(json.dumps(manifest, indent=2), flush=True)
