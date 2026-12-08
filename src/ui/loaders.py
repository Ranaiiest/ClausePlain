from __future__ import annotations

import os
from pathlib import Path

import requests
import yaml

from src.utils.config import apply_env_overrides, resolve_secret

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "config.yaml"

GROQ_MODELS = [
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
]
GROQ_BASE_URL = "https://api.groq.com/openai/v1"


def load_config_dict() -> dict:
    if not CONFIG_PATH.exists():
        return {}
    with CONFIG_PATH.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return apply_env_overrides(raw)


def available_groq_models() -> list[str]:
    models = list(GROQ_MODELS)
    override = (os.getenv("GROQ_MODEL") or "").strip()
    if override and override not in models:
        models.insert(0, override)
    return models


def ollama_root_url() -> str:
    raw = (os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434").strip().rstrip("/")
    raw = raw.removesuffix("/v1")
    return raw


def ollama_openai_base_url() -> str:
    return f"{ollama_root_url()}/v1"


def ollama_status(timeout: float = 0.8) -> tuple[bool, list[str]]:
    """Check if local Ollama is running and return its installed model names."""
    try:
        resp = requests.get(f"{ollama_root_url()}/api/tags", timeout=timeout)
        if resp.status_code != 200:
            return False, []
        data = resp.json() or {}
        names = [
            str(m["name"]).strip()
            for m in (data.get("models") or [])
            if isinstance(m, dict) and m.get("name")
        ]
        return True, names
    except Exception:
        return False, []


def llm_status() -> tuple[bool, str]:
    import src.utils.config  # noqa: F401  # loads .env

    key = resolve_secret("GROQ_API_KEY")
    if not key:
        return False, "Add GROQ_API_KEY in .env or Streamlit secrets"
    if not key.startswith("gsk_"):
        return False, "GROQ_API_KEY should start with gsk_"
    model = resolve_secret("GROQ_MODEL") or "openai/gpt-oss-20b"
    return True, f"Groq ready · {model}"


def tracing_status() -> str:
    from src.observability.tracing import tracing_enabled

    if tracing_enabled():
        return "LangSmith tracing on"
    return "LangSmith tracing off (add LANGSMITH_API_KEY)"
