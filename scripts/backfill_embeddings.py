"""Backfill text vectors for frames that arrived without embeddings.

The Kaggle ingest runs with embeddings off (the only embedder in this repo is
local Ollama, which is not available in a Kaggle kernel). This script fills the
gap afterwards using the same Ollama model, so semantic search stays in the
same vector space as the existing frames.

    cd backend && uv run python ../scripts/backfill_embeddings.py
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import ollama

DB = Path(__file__).resolve().parents[1] / "backend" / "data" / "index.db"
MODEL = "embeddinggemma-2:740m"
BATCH = 16


def index_text(video: str, timestamp: str, zone: str, objects: list, caption: str) -> str:
    parts = [f"[{timestamp}]", f"video={video}"]
    if zone:
        parts.append(f"zone={zone}")
    labels = [
        str(obj.get("label", "")).strip() for obj in objects if obj.get("label")
    ]
    if labels:
        parts.append(f"objects={', '.join(dict.fromkeys(labels))}")
    parts.append(caption)
    return " | ".join(parts)


def main() -> None:
    con = sqlite3.connect(DB)
    rows = con.execute(
        """SELECT id, video, timestamp, caption, zone, objects_json
           FROM frames WHERE embedding IS NULL ORDER BY id"""
    ).fetchall()
    print(f"{len(rows)} frames need embeddings", flush=True)
    if not rows:
        return

    for start in range(0, len(rows), BATCH):
        chunk = rows[start : start + BATCH]
        texts = []
        for _, video, timestamp, caption, zone, objects_json in chunk:
            objects = json.loads(objects_json) if objects_json else []
            texts.append(index_text(video, timestamp, zone or "", objects, caption))

        resp = ollama.embed(model=MODEL, input=texts)
        vectors = resp.get("embeddings") or []
        if len(vectors) != len(chunk):
            raise RuntimeError(
                f"Ollama returned {len(vectors)} vectors for {len(chunk)} texts"
            )

        for (row_id, *_), vec in zip(chunk, vectors):
            arr = np.asarray(vec, dtype=np.float32)
            norm = float(np.linalg.norm(arr))
            if norm > 0:
                arr = arr / norm
            con.execute(
                "UPDATE frames SET embedding = ?, embed_dim = ?, embed_model = ? "
                "WHERE id = ?",
                (arr.tobytes(), int(arr.size), MODEL, row_id),
            )
        con.commit()
        print(f"embedded {min(start + BATCH, len(rows))}/{len(rows)}", flush=True)

    con.close()
    print("done", flush=True)


if __name__ == "__main__":
    main()
