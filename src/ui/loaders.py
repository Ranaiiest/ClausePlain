"""Lightweight status helpers for the Streamlit app."""
from __future__ import annotations

from pathlib import Path

import yaml

from src.utils.config import apply_env_overrides, resolve_secret

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "config.yaml"


def load_config_dict() -> dict:
    if not CONFIG_PATH.exists():
        return {}
    with CONFIG_PATH.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return apply_env_overrides(raw)


def llm_status() -> tuple[bool, str]:
    import src.utils.config  # noqa: F401  # loads .env

    key = resolve_secret("GROQ_API_KEY")
    if not key:
        return False, "Add GROQ_API_KEY in .env or Streamlit secrets"
    if not key.startswith("gsk_"):
        return False, "GROQ_API_KEY should start with gsk_"
    model = resolve_secret("GROQ_MODEL") or "openai/gpt-oss-20b"
    return True, f"Groq ready · {model}"


def agentic_status() -> str:
    cfg = load_config_dict()
    agentic = cfg.get("agentic") or {}
    if not agentic.get("enabled", True):
        return "Classic RAG only"
    from src.agents.crew import crewai_available
    from src.observability.langsmith_setup import tracing_enabled

    analysis = "CrewAI analysis" if crewai_available() else "LangChain multi-agent analysis"
    bits = [analysis, "LlamaIndex + LangChain Ask"]
    if tracing_enabled():
        bits.append("LangSmith on")
    else:
        bits.append("LangSmith off (add LANGSMITH_API_KEY)")
    return " · ".join(bits)
