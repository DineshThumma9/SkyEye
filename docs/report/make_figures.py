#!/usr/bin/env python3
"""Prepare print crops for the report figures."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "docs" / "artifacts"
OUT = ROOT / "docs" / "report" / "assets"


def crop(name: str, box: tuple[int, int, int, int], out_name: str) -> None:
    im = Image.open(SRC / name).convert("RGB")
    im = im.crop(box)
    im = ImageOps.expand(im, border=2, fill="#cbd5e1")
    OUT.mkdir(parents=True, exist_ok=True)
    im.save(OUT / out_name, optimize=True)
    print(f"{out_name}: {im.size[0]}x{im.size[1]}")


def main() -> None:
    crop("filled-ui.png", (0, 58, 1920, 1180), "workspace.png")
    crop("dashboard.png", (0, 58, 1920, 1180), "dashboard.png")
    crop("cli.png", (0, 90, 800, 380), "cli-menu.png")


if __name__ == "__main__":
    main()
