from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(_PROJECT_ROOT / ".env")


class PathsConfig(BaseModel):
    log_dir: str = "logs"


class ChunkingConfig(BaseModel):
    small_doc_word_threshold: int = 1500
    chunk_size_tokens: int = 500
    chunk_overlap_tokens: int = 75
    separators: list[str] = Field(default_factory=lambda: ["\n\n", "\n", ". ", " ", ""])


class EmbeddingConfig(BaseModel):
    provider: str = "hash"  # hash | openai | ollama | voyage | jina
    model_name: str = "text-embedding-3-small"
    api_key_env: str = "OPENAI_API_KEY"
    base_url: str = "https://api.openai.com/v1"
    dimension: int = 384
    normalize_embeddings: bool = True
    batch_size: int = 32
    ollama_model: str = "nomic-embed-text"
    ollama_base_url: str = "http://localhost:11434"


class UploadConfig(BaseModel):
    max_file_mb: float = 10
    max_pages: int = 40
    max_words: int = 25000


class RetrievalConfig(BaseModel):
    top_k: int = 5


class LLMConfig(BaseModel):
    provider: str = "ollama"
    model_name: str = "qwen2.5:7b"
    api_key_env: str = "GROQ_API_KEY"
    base_url: str = "http://localhost:11434/v1"
    temperature: float = 0.0
    max_tokens: int = 1024
    analysis_max_tokens: int = 4096
    chat_max_tokens: int = 1024
    request_timeout_seconds: int = 120
    max_retries: int = 4
    use_json_response_format: bool = False
    reasoning_effort: str = "low"


class GroqDefaults(BaseModel):
    model_name: str = "openai/gpt-oss-20b"
    base_url: str = "https://api.groq.com/openai/v1"
    api_key_env: str = "GROQ_API_KEY"


class OllamaDefaults(BaseModel):
    base_url: str = "http://localhost:11434"
    default_model: str = "qwen2.5:7b"


class GuardrailsConfig(BaseModel):
    enabled: bool = True
    strip_injection: bool = True
    verify_citations: bool = True
    strict_refusal: bool = True


class ObservabilityConfig(BaseModel):
    langsmith_project: str = "clauseplain"
    trace_inputs: bool = True


class AppConfig(BaseModel):
    paths: PathsConfig = Field(default_factory=PathsConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    upload: UploadConfig = Field(default_factory=UploadConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    groq: GroqDefaults = Field(default_factory=GroqDefaults)
    ollama: OllamaDefaults = Field(default_factory=OllamaDefaults)
    guardrails: GuardrailsConfig = Field(default_factory=GuardrailsConfig)
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)
    log_level: str = "INFO"


_CACHED_CONFIG: AppConfig | None = None


def resolve_secret(name: str) -> str:
    value = (os.getenv(name) or "").strip()
    if value:
        return value
    try:
        import streamlit as st

        secret = st.secrets.get(name)
        if secret:
            text = str(secret).strip()
            os.environ[name] = text
            return text
    except Exception:
        return ""
    return ""


def apply_env_overrides(raw: dict[str, Any]) -> dict[str, Any]:
    data = dict(raw)
    llm = dict(data.get("llm") or {})
    embedding = dict(data.get("embedding") or {})

    # Prefer explicit provider env for local-vs-prod parity.
    if os.getenv("LLM_PROVIDER"):
        llm["provider"] = os.environ["LLM_PROVIDER"].strip().lower()
    if os.getenv("GROQ_MODEL"):
        llm["model_name"] = os.environ["GROQ_MODEL"]
    if os.getenv("OLLAMA_MODEL"):
        if llm.get("provider", "ollama") == "ollama":
            llm["model_name"] = os.environ["OLLAMA_MODEL"]
    if os.getenv("GROQ_BASE_URL"):
        llm["base_url"] = os.environ["GROQ_BASE_URL"].rstrip("/")
    if os.getenv("OLLAMA_BASE_URL"):
        root = os.environ["OLLAMA_BASE_URL"].rstrip("/")
        root = root.removesuffix("/v1")
        if llm.get("provider", "ollama") == "ollama":
            llm["base_url"] = f"{root}/v1"
        ollama = dict(data.get("ollama") or {})
        ollama["base_url"] = root
        data["ollama"] = ollama
        embedding["ollama_base_url"] = root

    if os.getenv("EMBEDDING_PROVIDER"):
        embedding["provider"] = os.environ["EMBEDDING_PROVIDER"].strip().lower()
    if os.getenv("EMBEDDING_MODEL"):
        embedding["model_name"] = os.environ["EMBEDDING_MODEL"]
    if os.getenv("EMBEDDING_BASE_URL"):
        embedding["base_url"] = os.environ["EMBEDDING_BASE_URL"].rstrip("/")

    # Production on Vercel: default to Groq if no LLM_PROVIDER set and GROQ key present.
    if os.getenv("VERCEL") and not os.getenv("LLM_PROVIDER"):
        llm["provider"] = "groq"
        groq = data.get("groq") or {}
        llm["model_name"] = groq.get("model_name") or "openai/gpt-oss-20b"
        llm["base_url"] = groq.get("base_url") or "https://api.groq.com/openai/v1"
        llm["api_key_env"] = groq.get("api_key_env") or "GROQ_API_KEY"
        if not os.getenv("EMBEDDING_PROVIDER"):
            embedding["provider"] = "openai"

    data["llm"] = llm
    data["embedding"] = embedding
    return data


def load_config(config_path: str = "configs/config.yaml", force_reload: bool = False) -> AppConfig:
    global _CACHED_CONFIG
    if _CACHED_CONFIG is not None and not force_reload:
        return _CACHED_CONFIG

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found at '{config_path}'.")

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    _CACHED_CONFIG = AppConfig(**apply_env_overrides(raw))
    return _CACHED_CONFIG


def llm_config_for_provider(
    config: AppConfig,
    provider: str,
    model_name: str | None = None,
) -> LLMConfig:
    """Build a per-request LLMConfig for groq or ollama."""
    provider = provider.strip().lower()
    if provider == "groq":
        return config.llm.model_copy(
            update={
                "provider": "groq",
                "model_name": model_name or config.groq.model_name,
                "base_url": config.groq.base_url,
                "api_key_env": config.groq.api_key_env,
            }
        )
    if provider == "ollama":
        root = config.ollama.base_url.rstrip("/")
        return config.llm.model_copy(
            update={
                "provider": "ollama",
                "model_name": model_name or config.ollama.default_model,
                "base_url": f"{root}/v1",
                "api_key_env": "OLLAMA_API_KEY",
            }
        )
    raise ValueError(f"Unsupported provider: {provider}")
