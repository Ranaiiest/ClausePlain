"""LangChain ChatOpenAI pointed at Groq (OpenAI-compatible) — traced by LangSmith."""
from __future__ import annotations

from functools import lru_cache

from langchain_openai import ChatOpenAI

from src.utils.config import LLMConfig, resolve_secret


@lru_cache(maxsize=4)
def _cached_chat_model(
    model_name: str,
    base_url: str,
    api_key: str,
    temperature: float,
    max_tokens: int,
    timeout: int,
) -> ChatOpenAI:
    return ChatOpenAI(
        model=model_name,
        api_key=api_key,
        base_url=base_url.rstrip("/"),
        temperature=temperature if "gpt-oss" not in model_name else 1.0,
        max_tokens=max_tokens,
        timeout=timeout,
        max_retries=2,
    )


def build_chat_model(config: LLMConfig, *, max_tokens: int | None = None) -> ChatOpenAI:
    """Build a LangChain chat model for Groq. Calls show up in LangSmith when tracing is on."""
    api_key = resolve_secret(config.api_key_env)
    if not api_key:
        raise ValueError(f"Missing API key env: {config.api_key_env}")
    return _cached_chat_model(
        config.model_name,
        config.base_url,
        api_key,
        float(config.temperature),
        int(max_tokens if max_tokens is not None else config.max_tokens),
        int(config.request_timeout_seconds),
    )
