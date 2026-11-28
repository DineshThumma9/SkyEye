"""Frame-level Q&A over the swappable captioning/VLM backends."""

from .answer import ParsedAnswer, parse_answer
from .ask import ask_at, ask_image, ask_search, bm25_rank, load_captions
from .frames import FrameRef, FrameStore, get_frame_store
from .prompts import point_prompt

__all__ = [
    "FrameRef",
    "FrameStore",
    "ParsedAnswer",
    "ask_at",
    "ask_image",
    "ask_search",
    "bm25_rank",
    "get_frame_store",
    "load_captions",
    "parse_answer",
    "point_prompt",
]
