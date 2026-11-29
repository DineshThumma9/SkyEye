"""Centralized configuration and paths (reads backend/.env once)."""

from __future__ import annotations

from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from .captioning import BACKENDS

BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data_dir: Path = BACKEND_DIR / "data"
    dataset_dir: Path = BACKEND_DIR / "dataset"

    default_backend: str = "florence2"
    default_ask_backend: str = "smolvlm"
    default_index_backend: str = "sqlite"
    default_embedder_backend: str = "ollama"
    default_embed_model: str | None = None
    default_image_embedder_backend: str = "ollama"
    default_image_embed_model: str | None = None

    default_max_side: int = 640
    default_interval: float = 1.0
    default_motion_threshold: float = 0.015
    default_min_gap_sec: float = 0.5
    default_motion_check_every: int = 2
    default_detect: bool = True
    default_detect_model: str = "models/yolov8s-visdrone.pt"
    default_detect_conf: float = 0.50

    # Analyst agent (LangChain). Groq is the fast default; Ollama is local.
    agent_provider: str = Field(
        default="groq",
        validation_alias=AliasChoices("agent_provider", "llm_provider"),
    )
    agent_model: str | None = Field(
        default=None,
        validation_alias=AliasChoices("agent_model", "llm_model"),
    )
    agent_temperature: float = 0.0
    agent_ollama_url: str = Field(
        default="http://localhost:11434",
        validation_alias=AliasChoices("agent_ollama_url", "ollama_base_url"),
    )
    agent_inspect_backend: str = "smolvlm"
    agent_recursion_limit: int = 16

    llm_timeout: float = 60.0
    llm_max_tokens: int = 2048

    groq_model: str = "openai/gpt-oss-120b"
    ollama_model: str = "gemma4:e4b"
    nvidia_model: str | None = None
    openrouter_model: str | None = None
    cerebras_model: str | None = None
    mistral_model: str | None = None
    gemini_model: str | None = None
    huggingface_model: str | None = None
    cloudflare_model: str | None = None

    groq_api_key: str | None = None
    nvidia_api_key: str | None = None
    openrouter_api_key: str | None = None
    cerebras_api_key: str | None = None
    mistral_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("mistral_api_key", "mistralai_api_key"),
    )
    gemini_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("gemini_api_key", "google_api_key"),
    )
    huggingface_api_key: str | None = None
    cloudflare_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("cloudflare_api_key", "cloudfare_api_key"),
    )
    cloudflare_account_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("cloudflare_account_id", "cloudfare_worker_id"),
    )
    ollama_api_key: str | None = None


settings = Settings()

DATA_DIR = settings.data_dir
DATASET_DIR = settings.dataset_dir
CAPTIONS_DIR = DATA_DIR / "captions"
FRAMES_DIR = DATA_DIR / "frames"
DEFAULT_DB_PATH = DATA_DIR / "index.db"

DEFAULT_BACKEND = settings.default_backend
DEFAULT_ASK_BACKEND = settings.default_ask_backend
DEFAULT_INDEX_BACKEND = settings.default_index_backend
DEFAULT_EMBEDDER_BACKEND = settings.default_embedder_backend
DEFAULT_EMBED_MODEL = settings.default_embed_model
DEFAULT_MAX_SIDE = settings.default_max_side

ASK_BACKENDS = sorted(name for name, cls in BACKENDS.items() if cls.supports_ask)
