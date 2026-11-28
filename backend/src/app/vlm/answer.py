"""Parse a VLM's JSON answer, with a plain-text fallback."""

from __future__ import annotations

import json
from dataclasses import dataclass, field


@dataclass
class ParsedAnswer:
    answer: str
    evidence: list[str] = field(default_factory=list)
    confidence: float | None = None
    unclear: bool = False
    raw: str = ""
    parsed: bool = False


def _as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "1"}
    return bool(value)


def _as_confidence(value) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, min(1.0, number))


def parse_answer(text: str) -> ParsedAnswer:
    """Extract the first JSON object; if that fails, keep the raw text."""
    raw = text or ""
    start = raw.find("{")
    if start >= 0:
        try:
            data, _ = json.JSONDecoder().raw_decode(raw[start:])
        except json.JSONDecodeError:
            data = None
        if isinstance(data, dict):
            evidence = data.get("evidence", [])
            if isinstance(evidence, str):
                evidence = [evidence]
            elif not isinstance(evidence, list):
                evidence = [str(evidence)]
            return ParsedAnswer(
                answer=str(data.get("answer", "")).strip() or raw.strip(),
                evidence=[str(item) for item in evidence],
                confidence=_as_confidence(data.get("confidence")),
                unclear=_as_bool(data.get("unclear", False)),
                raw=raw,
                parsed=True,
            )

    return ParsedAnswer(answer=raw.strip(), raw=raw, parsed=False)
