"""Swappable LangChain chat model builders for the analyst agent."""

from __future__ import annotations

import socket
import types
from collections.abc import Callable

import aiohttp
import httpx
from langchain_core.language_models.chat_models import BaseChatModel

from ..config import settings

_ORIG_GETADDRINFO = socket.getaddrinfo


def _ipv4_first(*args, **kwargs):
    infos = _ORIG_GETADDRINFO(*args, **kwargs)
    return sorted(infos, key=lambda info: info[0] != socket.AF_INET)


def _prefer_ipv4() -> None:
    if socket.getaddrinfo is _ORIG_GETADDRINFO:
        socket.getaddrinfo = _ipv4_first


def _ollama_headers() -> dict[str, str]:
    if settings.ollama_api_key:
        return {"Authorization": f"Bearer {settings.ollama_api_key}"}
    return {}


def _require_key(value: str | None, env_name: str) -> str:
    if not value:
        raise RuntimeError(f"{env_name} is not set in backend/.env")
    return value


def _groq_model(model_name: str) -> BaseChatModel:
    from langchain_groq import ChatGroq

    return ChatGroq(
        model=model_name,
        api_key=_require_key(settings.groq_api_key, "GROQ_API_KEY"),
        temperature=settings.agent_temperature,
        timeout=settings.llm_timeout,
        max_tokens=settings.llm_max_tokens,
    )


def _ollama_model(model_name: str) -> BaseChatModel:
    from langchain_ollama import ChatOllama

    headers = _ollama_headers()
    return ChatOllama(
        model=model_name,
        base_url=settings.agent_ollama_url,
        temperature=settings.agent_temperature,
        num_predict=settings.llm_max_tokens,
        timeout=settings.llm_timeout,
        sync_client_kwargs={
            "headers": headers,
            "transport": httpx.HTTPTransport(retries=3),
        },
        async_client_kwargs={
            "headers": headers,
            "transport": httpx.AsyncHTTPTransport(retries=3),
        },
    )


def _nvidia_model(model_name: str) -> BaseChatModel:
    from langchain_nvidia_ai_endpoints import ChatNVIDIA

    # NAT64 DNS returns IPv6 first; sort IPv4 first but keep IPv6 as fallback.
    _prefer_ipv4()
    model = ChatNVIDIA(
        model=model_name,
        api_key=_require_key(settings.nvidia_api_key, "NVIDIA_API_KEY"),
        temperature=settings.agent_temperature,
        max_completion_tokens=settings.llm_max_tokens,
        timeout=settings.llm_timeout,
    )
    # uvloop resolves through libuv, bypassing the getaddrinfo patch above.
    client = model._async_client

    def _ipv4_session(self):
        connector = aiohttp.TCPConnector(
            ssl=self._build_ssl_context(),
            family=socket.AF_INET,
        )
        timeout = aiohttp.ClientTimeout(
            connect=self.timeout,
            sock_connect=self.timeout,
            sock_read=self.timeout,
        )
        return aiohttp.ClientSession(connector=connector, timeout=timeout)

    client.get_async_session_fn = types.MethodType(_ipv4_session, client)
    return model


def _openrouter_model(model_name: str) -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model_name,
        base_url="https://openrouter.ai/api/v1",
        api_key=_require_key(settings.openrouter_api_key, "OPENROUTER_API_KEY"),
        temperature=settings.agent_temperature,
        timeout=settings.llm_timeout,
        max_tokens=settings.llm_max_tokens,
    )


def _cerebras_model(model_name: str) -> BaseChatModel:
    from langchain_cerebras import ChatCerebras

    return ChatCerebras(
        model=model_name,
        api_key=_require_key(settings.cerebras_api_key, "CEREBRAS_API_KEY"),
        temperature=settings.agent_temperature,
        timeout=settings.llm_timeout,
        max_tokens=settings.llm_max_tokens,
    )


def _mistral_model(model_name: str) -> BaseChatModel:
    from langchain_mistralai import ChatMistralAI

    return ChatMistralAI(
        model=model_name,
        api_key=_require_key(settings.mistral_api_key, "MISTRALAI_API_KEY"),
        temperature=settings.agent_temperature,
        timeout=settings.llm_timeout,
        max_tokens=settings.llm_max_tokens,
    )


def _gemini_model(model_name: str) -> BaseChatModel:
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=_require_key(settings.gemini_api_key, "GEMINI_API_KEY"),
        temperature=settings.agent_temperature,
    )


def _huggingface_model(model_name: str) -> BaseChatModel:
    from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

    return ChatHuggingFace(
        llm=HuggingFaceEndpoint(
            repo_id=model_name,
            task="text-generation",
            huggingfacehub_api_token=_require_key(
                settings.huggingface_api_key, "HUGGINGFACE_API_KEY"
            ),
            max_new_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout,
        )
    )


def _cloudflare_model(model_name: str) -> BaseChatModel:
    from langchain_cloudflare import ChatCloudflareWorkersAI

    return ChatCloudflareWorkersAI(
        model=model_name,
        api_token=_require_key(settings.cloudflare_api_key, "CLOUDFARE_API_KEY"),
        account_id=_require_key(
            settings.cloudflare_account_id, "CLOUDFARE_WORKER_ID"
        ),
        request_timeout=settings.llm_timeout,
        max_tokens=settings.llm_max_tokens,
    )


PROVIDERS: dict[str, Callable[[str], BaseChatModel]] = {
    "groq": _groq_model,
    "ollama": _ollama_model,
    "nvidia": _nvidia_model,
    "openrouter": _openrouter_model,
    "cerebras": _cerebras_model,
    "mistral": _mistral_model,
    "gemini": _gemini_model,
    "huggingface": _huggingface_model,
    "cloudflare": _cloudflare_model,
}


def available_providers() -> list[str]:
    return sorted(PROVIDERS)


def normalize_provider(provider: str | None) -> str:
    value = (provider or settings.agent_provider).strip().lower()
    return "ollama" if value == "local" else value


def resolve_model_name(provider: str, override_model: str | None = None) -> str:
    """Explicit override first, then AGENT_MODEL, then provider default in .env."""
    if override_model:
        return override_model
    if settings.agent_model:
        return settings.agent_model
    provider_default = getattr(settings, f"{provider}_model", None)
    if provider_default:
        return provider_default
    raise ValueError(
        f"no model configured for provider {provider!r}; "
        f"set {provider.upper()}_MODEL in backend/.env or pass model="
    )


def build_model(
    provider: str | None = None,
    model: str | None = None,
) -> BaseChatModel:
    key = normalize_provider(provider)
    if key not in PROVIDERS:
        raise ValueError(
            f"unknown agent provider {key!r}; available: {', '.join(available_providers())}"
        )
    return PROVIDERS[key](resolve_model_name(key, model))
