#!/usr/bin/env python3
"""Pre-download SkyEye Hugging Face (and optional Ollama) models.

Usage (from backend/ or repo root):
  backend/.venv/bin/python scripts/download_models.py
  backend/.venv/bin/python scripts/download_models.py --only florence2,smolvlm
  backend/.venv/bin/python scripts/download_models.py --ollama
  backend/.venv/bin/python scripts/download_models.py --dry-run
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

HF_MODELS: dict[str, str] = {
    "florence2": "microsoft/Florence-2-base",
    "smolvlm": "HuggingFaceTB/SmolVLM-500M-Instruct",
    "embeddinggemma": "google/embeddinggemma-2",
    "gemma4": "google/gemma-4-E4B-it",
}

OLLAMA_MODELS: tuple[str, ...] = (
    "embeddinggemma-2:740m",
    "gemma4:e4b",
)


def _hf_token() -> str | None:
    token = os.getenv("HUGGINGFACE_API_KEY") or os.getenv("HF_TOKEN")
    if token:
        return token
    env_file = BACKEND_DIR / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            if key.strip() in {"HUGGINGFACE_API_KEY", "HF_TOKEN"} and val.strip():
                return val.strip().strip("\"'")
    return None


def download_hf(keys: list[str], dry_run: bool = False) -> None:
    from huggingface_hub import snapshot_download

    token = _hf_token()
    for key in keys:
        repo_id = HF_MODELS[key]
        print(f"[hf] {key}: {repo_id}", flush=True)
        if dry_run:
            continue
        try:
            path = snapshot_download(repo_id=repo_id, token=token)
            print(f"  -> cached at {path}", flush=True)
        except Exception as exc:
            print(
                f"  !! failed to download {repo_id}: {exc}\n"
                "     (If gated, accept the license on Hugging Face and set HUGGINGFACE_API_KEY in backend/.env)",
                file=sys.stderr,
                flush=True,
            )


def pull_ollama(dry_run: bool = False) -> None:
    if shutil.which("ollama") is None:
        print("[ollama] `ollama` CLI not found on PATH; skipping ollama pull", flush=True)
        return
    for model in OLLAMA_MODELS:
        print(f"[ollama] pulling {model}", flush=True)
        if dry_run:
            continue
        subprocess.run(["ollama", "pull", model], check=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download SkyEye models")
    parser.add_argument(
        "--only",
        default=",".join(HF_MODELS),
        help=f"Comma-separated HF models to download (default: {','.join(HF_MODELS)})",
    )
    parser.add_argument(
        "--ollama",
        action="store_true",
        help="Also pull Ollama models (embeddinggemma-2:740m, gemma4:e4b)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be downloaded without fetching weights",
    )
    args = parser.parse_args()

    selected = [k.strip() for k in args.only.split(",") if k.strip()]
    unknown = [k for k in selected if k not in HF_MODELS]
    if unknown:
        raise SystemExit(
            f"Unknown model key(s): {', '.join(unknown)}. Choose from: {', '.join(HF_MODELS)}"
        )

    download_hf(selected, dry_run=args.dry_run)
    if args.ollama:
        pull_ollama(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
