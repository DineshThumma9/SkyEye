"""Minimal LangChain tool-calling analyst agent."""

from __future__ import annotations

import threading
from typing import Any

from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from ..config import settings
from .prompts import SYSTEM_PROMPT
from .tools import TOOLS

_DEFAULT_MODELS = {
    "groq": "openai/gpt-oss-120b",
    "ollama": "gemma4:e4b",
}

_AGENTS: dict[tuple[str, str], Any] = {}
_LOCK = threading.Lock()


def _normalize_provider(provider: str | None) -> str:
    value = (provider or settings.agent_provider).strip().lower()
    return "ollama" if value == "local" else value


def _model_id(provider: str, model: str | None) -> str:
    if model:
        return model
    if settings.agent_model:
        return settings.agent_model
    if provider not in _DEFAULT_MODELS:
        raise ValueError(
            f"unknown agent provider {provider!r}; use 'groq' or 'ollama'"
        )
    return _DEFAULT_MODELS[provider]


def _build_model(provider: str, model: str | None):
    model_id = _model_id(provider, model)
    if provider == "groq":
        from langchain_groq import ChatGroq

        if not settings.groq_api_key:
            raise RuntimeError("GROQ_API_KEY is not set in backend/.env")
        return ChatGroq(
            model=model_id,
            api_key=settings.groq_api_key,
            temperature=settings.agent_temperature,
        )
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=model_id,
            base_url=settings.agent_ollama_url,
            temperature=settings.agent_temperature,
        )
    raise ValueError(
        f"unknown agent provider {provider!r}; use 'groq' or 'ollama'"
    )


def get_agent(provider: str | None = None, model: str | None = None):
    """Build (and cache) one tool-calling agent per provider/model pair."""
    provider = _normalize_provider(provider)
    key = (provider, _model_id(provider, model))
    with _LOCK:
        if key not in _AGENTS:
            _AGENTS[key] = create_agent(
                model=_build_model(provider, model),
                tools=TOOLS,
                system_prompt=SYSTEM_PROMPT,
                checkpointer=InMemorySaver(),
                name="skyeye_analyst",
            )
        return _AGENTS[key]


def reset_agent(provider: str | None = None, model: str | None = None) -> None:
    provider = _normalize_provider(provider)
    with _LOCK:
        _AGENTS.pop((provider, _model_id(provider, model)), None)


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
) -> dict[str, Any]:
    """Run one user turn through the agent and return the final answer."""
    provider = _normalize_provider(provider)
    agent = get_agent(provider=provider, model=model)
    result = agent.invoke(
        {"messages": [{"role": "user", "content": message}]},
        config={
            "configurable": {"thread_id": session_id},
            "recursion_limit": settings.agent_recursion_limit,
        },
    )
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
        "model": _model_id(provider, model),
        "tool_calls": tool_calls,
        "message_count": len(messages),
    }
