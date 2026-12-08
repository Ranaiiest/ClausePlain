from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any, TypeVar

from src.utils.config import resolve_secret
from src.utils.logger import get_logger

logger = get_logger(__name__)

F = TypeVar("F", bound=Callable[..., Any])

try:
    from langsmith import traceable as _ls_traceable
    from langsmith.run_helpers import get_current_run_tree
    from langsmith.wrappers import wrap_openai as _ls_wrap_openai

    _SDK = True
except Exception:  # pragma: no cover - langsmith is in requirements
    _SDK = False

_FALSY = ("0", "false", "no", "off")


def _api_key() -> str:
    return resolve_secret("LANGSMITH_API_KEY") or resolve_secret("LANGCHAIN_API_KEY")


def tracing_enabled() -> bool:
    if not _SDK or not _api_key():
        return False
    flag = (os.getenv("LANGSMITH_TRACING") or os.getenv("LANGCHAIN_TRACING_V2") or "true").lower()
    return flag not in _FALSY


def configure_tracing(project_name: str = "clauseplain", *, trace_inputs: bool = True) -> bool:
    """Export LangSmith env vars from config. Returns True if tracing is active."""
    if not tracing_enabled():
        logger.info("LangSmith tracing off — set LANGSMITH_API_KEY to enable.")
        return False

    os.environ["LANGSMITH_API_KEY"] = _api_key()
    os.environ.setdefault("LANGSMITH_TRACING", "true")
    os.environ.setdefault("LANGSMITH_PROJECT", project_name)
    if trace_inputs:
        os.environ.pop("LANGSMITH_HIDE_INPUTS", None)
        os.environ.pop("LANGSMITH_HIDE_OUTPUTS", None)
    else:
        os.environ["LANGSMITH_HIDE_INPUTS"] = "true"
        os.environ["LANGSMITH_HIDE_OUTPUTS"] = "true"
    logger.info(
        "LangSmith tracing on · project='{}' · inputs {}",
        os.environ["LANGSMITH_PROJECT"],
        "visible" if trace_inputs else "hidden",
    )
    return True


def traceable(name: str, *, run_type: str = "chain", **kwargs: Any) -> Callable[[F], F]:
    """`langsmith.traceable` when the SDK is present; identity decorator otherwise."""
    if not _SDK:
        return lambda fn: fn
    return _ls_traceable(name=name, run_type=run_type, **kwargs)


def wrap_llm_client(client: Any) -> Any:
    """Trace every chat.completions call (Groq / Ollama / OpenAI-compatible)."""
    if not tracing_enabled():
        return client
    return _ls_wrap_openai(client)


def annotate(*, tags: list[str] | None = None, **metadata: Any) -> None:
    """Attach metadata / tags to the current run (no-op outside a trace)."""
    if not _SDK or not tracing_enabled():
        return
    try:
        run = get_current_run_tree()
    except Exception:
        return
    if run is None:
        return
    clean = {k: v for k, v in metadata.items() if v is not None}
    if clean:
        run.add_metadata(clean)
    if tags:
        run.add_tags(tags)
