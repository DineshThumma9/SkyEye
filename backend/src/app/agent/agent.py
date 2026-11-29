"""Minimal LangChain tool-calling analyst agent."""

from __future__ import annotations

import threading
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import ClearToolUsesEdit, ContextEditingMiddleware
from langgraph.checkpoint.memory import InMemorySaver

from ..config import settings
from .models import build_model, normalize_provider, resolve_model_name
from .prompts import SYSTEM_PROMPT
from .tools import TOOLS, _INSPECT_BACKEND


_AGENTS: dict[tuple[str, str], Any] = {}
_CHECKPOINTER = InMemorySaver()
_LOCK = threading.Lock()


def get_agent(provider: str | None = None, model: str | None = None):
    """Build (and cache) one tool-calling agent per provider/model pair."""
    provider = normalize_provider(provider)
    key = (provider, resolve_model_name(provider, model))
    with _LOCK:
        if key not in _AGENTS:
            _AGENTS[key] = create_agent(
                model=build_model(provider, model),
                tools=TOOLS,
                system_prompt=SYSTEM_PROMPT,
                middleware=[
                    ContextEditingMiddleware(
                        edits=[ClearToolUsesEdit(trigger=4000, keep=3)],
                        token_count_method="approximate",
                    )
                ],
                checkpointer=_CHECKPOINTER,
                name="skyeye_analyst",
            )
        return _AGENTS[key]


def reset_agent(provider: str | None = None, model: str | None = None) -> None:
    provider = normalize_provider(provider)
    with _LOCK:
        _AGENTS.pop((provider, resolve_model_name(provider, model)), None)


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text") or block.get("content") or ""))
        return "".join(parts)
    return str(content)


def chat(
    message: str,
    session_id: str = "default",
    provider: str | None = None,
    model: str | None = None,
    vlm_backend: str | None = None,
) -> dict[str, Any]:
    """Run one user turn through the agent and return the final answer."""
    provider = normalize_provider(provider)
    agent = get_agent(provider=provider, model=model)
    token = _INSPECT_BACKEND.set(vlm_backend)
    try:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": message}]},
            config={
                "configurable": {"thread_id": session_id},
                "recursion_limit": settings.agent_recursion_limit,
            },
        )
    finally:
        _INSPECT_BACKEND.reset(token)
    messages = result["messages"]
    final = messages[-1]

    tool_calls: list[dict[str, Any]] = []
    for item in messages:
        for call in getattr(item, "tool_calls", None) or []:
            tool_calls.append(
                {"name": call.get("name"), "args": call.get("args")}
            )

    return {
        "answer": _text(final.content),
        "session_id": session_id,
        "provider": provider,
        "model": resolve_model_name(provider, model),
        "tool_calls": tool_calls,
        "message_count": len(messages),
    }
