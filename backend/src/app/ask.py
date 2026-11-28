"""Ask a VLM about a timestamp, or search the caption index.

Usage:
    python src/app/ask.py "is there a laptop?" --video dataset/drisyam.mp4 --at 8.96
    python src/app/ask.py "when does someone enter?" --video dataset/drisyam.mp4 --top-k 5
    python src/app/ask.py "what is happening?" --image data/frames/drisyam/f000153.jpg --verify
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

try:  # imported as a package
    from .captioning import BACKENDS
    from .vlm import ask_at, ask_image, ask_search
except ImportError:  # run as a script (python src/app/ask.py)
    from captioning import BACKENDS
    from vlm import ask_at, ask_image, ask_search

ASK_BACKENDS = sorted(name for name, cls in BACKENDS.items() if cls.supports_ask)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ask a VLM about one frame/image or search the caption index"
    )
    parser.add_argument("question")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--image", type=Path, help="Standalone image file to inspect")
    parser.add_argument(
        "--at",
        default=None,
        help="Timestamp: seconds, mm:ss, or hh:mm:ss. Omit to search captions.",
    )
    parser.add_argument("--backend", default="smolvlm", choices=ASK_BACKENDS)
    parser.add_argument(
        "--caption-backend",
        default="florence2",
        help="Caption index used by search mode",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--model", default=None)
    parser.add_argument(
        "--dtype",
        default=None,
        choices=["float32", "float16", "bfloat16"],
    )
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument(
        "--max-side",
        type=int,
        default=640,
        help="Downscale frames before the VLM (0 disables)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Also run Florence-2 <OD> on the frame to return detected object boxes",
    )
    args = parser.parse_args()

    if args.image is not None:
        result = ask_image(
            image_path=args.image,
            question=args.question,
            backend=args.backend,
            model_id=args.model,
            dtype=args.dtype,
            max_new_tokens=args.max_new_tokens,
            max_side=args.max_side or None,
            verify=args.verify,
        )
    elif args.at is not None:
        result = ask_at(
            video_path=args.video,
            question=args.question,
            timestamp=args.at,
            backend=args.backend,
            model_id=args.model,
            dtype=args.dtype,
            max_new_tokens=args.max_new_tokens,
            max_side=args.max_side or None,
            verify=args.verify,
        )
    else:
        result = ask_search(
            video_path=args.video,
            question=args.question,
            backend=args.backend,
            caption_backend=args.caption_backend,
            top_k=args.top_k,
            model_id=args.model,
            dtype=args.dtype,
            max_new_tokens=args.max_new_tokens,
            max_side=args.max_side or None,
            verify=args.verify,
        )

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
