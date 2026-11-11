"""Enable LangSmith tracing for LangChain / CrewAI / LlamaIndex LLM calls."""
from __future__ import annotations

import os

from src.utils.config import resolve_secret
from src.utils.logger import get_logger

logger = get_logger(__name__)

_CONFIGURED = False


def tracing_enabled() -> bool:
    key = resolve_secret("LANGSMITH_API_KEY") or resolve_secret("LANGCHAIN_API_KEY")
    flag = (os.getenv("LANGCHAIN_TRACING_V2") or os.getenv("LANGSMITH_TRACING") or "").lower()
    return bool(key) and flag in ("1", "true", "yes", "on")


def configure_langsmith(project_name: str = "clauseplain") -> bool:
    """Set LangSmith env vars once. Returns True if tracing is active."""
    global _CONFIGURED
    if _CONFIGURED:
        return tracing_enabled()

    api_key = resolve_secret("LANGSMITH_API_KEY") or resolve_secret("LANGCHAIN_API_KEY")
    if not api_key:
        logger.info("LangSmith tracing off — set LANGSMITH_API_KEY to enable.")
        _CONFIGURED = True
        return False

    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    os.environ["LANGCHAIN_API_KEY"] = api_key
    os.environ.setdefault("LANGSMITH_API_KEY", api_key)
    os.environ.setdefault("LANGCHAIN_PROJECT", project_name)
    os.environ.setdefault("LANGSMITH_PROJECT", project_name)

    _CONFIGURED = True
    logger.info("LangSmith tracing enabled · project='{}'", project_name)
    return True
