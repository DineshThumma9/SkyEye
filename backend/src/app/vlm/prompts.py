"""Prompt contracts for frame-level Q&A."""

from __future__ import annotations

POINT_PROMPT = """You are a security analyst reviewing one frame from a video.

Frame timestamp: {timestamp}
Question: {question}

Answer only from what is visible in this frame. Do not guess.
- Describe what is clearly visible to answer the question.
- If a queried object is clearly NOT in the frame, state that it is absent and set "unclear" to false.
- Only set "unclear" to true if the frame is too blurry, dark, or cropped to tell.
- Keep "answer" to 1-2 concrete sentences and list specific visual observations in "evidence".

Return valid JSON only using this schema (replace placeholders with your observations):
{{"answer": "<1-2 sentence answer>", "evidence": ["<visible detail 1>", "<visible detail 2>"], "confidence": 0.9, "unclear": false}}"""


def point_prompt(timestamp: str, question: str) -> str:
    return POINT_PROMPT.format(timestamp=timestamp, question=question)
