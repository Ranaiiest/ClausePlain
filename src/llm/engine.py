from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass

import requests
from openai import APIError, APITimeoutError, BadRequestError, NotFoundError, OpenAI, RateLimitError

from src.observability.tracing import wrap_llm_client
from src.utils.config import LLMConfig, resolve_secret
from src.utils.logger import get_logger

logger = get_logger(__name__)

_JSON_SYSTEM = (
    "You analyze legal documents. Reply with a single JSON object only. "
    "Never invent wording that is not in the provided excerpts."
)

_GROQ_CHAT_FALLBACKS = (
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
)


class LLMEngineError(Exception):
    """Raised when the LLM backend fails after exhausting retries."""


@dataclass
class LLMResponse:
    text: str
    latency_seconds: float
    model_name: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLMEngine(ABC):
    @abstractmethod
    def generate(
        self,
        prompt: str,
        *,
        json_mode: bool = False,
        max_tokens: int | None = None,
        system: str | None = None,
    ) -> LLMResponse:
        raise NotImplementedError

    def stream(
        self,
        prompt: str,
        *,
        max_tokens: int | None = None,
        system: str | None = None,
    ) -> Iterator[str]:
        """Yield text deltas. Default falls back to one-shot generate."""
        resp = self.generate(prompt, json_mode=False, max_tokens=max_tokens, system=system)
        if resp.text:
            yield resp.text


def _is_model_missing(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "model_not_found" in text or "does not exist" in text or "do not have access" in text


class OpenAIEngine(LLMEngine):
    def __init__(self, config: LLMConfig):
        self.config = config
        self._model = config.model_name
        api_key = resolve_secret(config.api_key_env)
        if not api_key and config.provider == "ollama":
            api_key = "ollama"
        if not api_key:
            raise LLMEngineError(
                f"Missing API key. Set {config.api_key_env} in .env (or use provider=ollama)."
            )
        kwargs: dict = {
            "api_key": api_key,
            "timeout": config.request_timeout_seconds,
        }
        if config.base_url:
            kwargs["base_url"] = config.base_url.rstrip("/")
        self._client = wrap_llm_client(OpenAI(**kwargs))
        self._tried_models: set[str] = {config.model_name}

    def _ollama_chat_url(self) -> str:
        root = (self.config.base_url or "http://localhost:11434").rstrip("/").removesuffix("/v1")
        return f"{root}/api/chat"

    def _ollama_generate(
        self, messages: list[dict], token_budget: int, *, json_mode: bool
    ) -> LLMResponse:
        payload: dict = {
            "model": self._model,
            "messages": messages,
            "stream": False,
            "options": {
                "num_ctx": 16384,
                "temperature": self.config.temperature,
                "num_predict": token_budget,
            },
        }
        if json_mode:
            payload["format"] = "json"
        start = time.perf_counter()
        resp = requests.post(
            self._ollama_chat_url(),
            json=payload,
            timeout=self.config.request_timeout_seconds,
        )
        if resp.status_code >= 400:
            raise LLMEngineError(f"Ollama error {resp.status_code}: {resp.text}")
        data = resp.json()
        elapsed = time.perf_counter() - start
        text = ((data.get("message") or {}).get("content")) or ""
        return LLMResponse(
            text=text,
            latency_seconds=round(elapsed, 4),
            model_name=self._model,
            prompt_tokens=int(data.get("prompt_eval_count") or 0),
            completion_tokens=int(data.get("eval_count") or 0),
        )

    def _ollama_stream(self, messages: list[dict], token_budget: int) -> Iterator[str]:
        payload = {
            "model": self._model,
            "messages": messages,
            "stream": True,
            "options": {
                "num_ctx": 16384,
                "temperature": self.config.temperature,
                "num_predict": token_budget,
            },
        }
        with requests.post(
            self._ollama_chat_url(),
            json=payload,
            stream=True,
            timeout=self.config.request_timeout_seconds,
        ) as resp:
            if resp.status_code >= 400:
                raise LLMEngineError(f"Ollama error {resp.status_code}: {resp.text}")
            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                chunk = json.loads(line)
                delta = ((chunk.get("message") or {}).get("content")) or ""
                if delta:
                    yield delta
                if chunk.get("done"):
                    break

    def _apply_model_kwargs(self, kwargs: dict) -> None:
        kwargs["model"] = self._model
        if "gpt-oss" in self._model:
            kwargs["temperature"] = 1
            if self.config.reasoning_effort:
                kwargs["reasoning_effort"] = self.config.reasoning_effort
        else:
            kwargs["temperature"] = self.config.temperature
            kwargs.pop("reasoning_effort", None)

    def _next_fallback_model(self) -> str | None:
        if self.config.provider != "groq":
            return None
        for name in _GROQ_CHAT_FALLBACKS:
            if name not in self._tried_models:
                return name
        return None

    def _switch_model(self, nxt: str, kwargs: dict) -> None:
        logger.warning("Switching model '{}' → '{}'.", self._model, nxt)
        self._model = nxt
        self._tried_models.add(nxt)
        self._apply_model_kwargs(kwargs)

    def generate(
        self,
        prompt: str,
        *,
        json_mode: bool = False,
        max_tokens: int | None = None,
        system: str | None = None,
    ) -> LLMResponse:
        messages = [{"role": "user", "content": prompt}]
        if json_mode:
            messages.insert(0, {"role": "system", "content": system or _JSON_SYSTEM})
        elif system:
            messages.insert(0, {"role": "system", "content": system})

        token_budget = max_tokens if max_tokens is not None else self.config.max_tokens
        if self.config.provider == "ollama":
            return self._ollama_generate(messages, token_budget, json_mode=json_mode)

        enforce_json = json_mode and self.config.use_json_response_format
        kwargs: dict = {
            "model": self._model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_completion_tokens": token_budget,
        }
        if "gpt-oss" in self._model:
            kwargs["temperature"] = 1
            if self.config.reasoning_effort:
                kwargs["reasoning_effort"] = self.config.reasoning_effort
        if enforce_json:
            kwargs["response_format"] = {"type": "json_object"}

        last_error: Exception | None = None
        for attempt in range(1, self.config.max_retries + 1):
            self._apply_model_kwargs(kwargs)
            start = time.perf_counter()
            try:
                completion = self._client.chat.completions.create(**kwargs)
                elapsed = time.perf_counter() - start
                choice = completion.choices[0].message.content or ""
                if not choice.strip():
                    extra = getattr(completion.choices[0].message, "reasoning", None)
                    if extra:
                        choice = str(extra)
                usage = getattr(completion, "usage", None)
                return LLMResponse(
                    text=choice,
                    latency_seconds=round(elapsed, 4),
                    model_name=self._model,
                    prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
                    completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
                )
            except BadRequestError as exc:
                last_error = exc
                if enforce_json and "response_format" in kwargs:
                    kwargs.pop("response_format")
                    enforce_json = False
                    continue
                if attempt < self.config.max_retries:
                    time.sleep(min(2**attempt, 8))
            except RateLimitError as exc:
                last_error = exc
                nxt = self._next_fallback_model()
                if nxt:
                    self._switch_model(nxt, kwargs)
                    continue
                raise LLMEngineError(f"Rate limit exhausted: {exc}") from exc
            except (NotFoundError, APIError, APITimeoutError, OSError) as exc:
                last_error = exc
                if _is_model_missing(exc):
                    nxt = self._next_fallback_model()
                    if nxt:
                        self._switch_model(nxt, kwargs)
                        continue
                    raise LLMEngineError(f"Model unavailable: {exc}") from exc
                if attempt < self.config.max_retries:
                    time.sleep(min(2**attempt, 8))

        detail = str(last_error)
        if "<html" in detail.lower():
            detail = "the model provider returned an HTML page (a proxy or firewall may be blocking it)"
        raise LLMEngineError(
            f"LLM generation failed after {self.config.max_retries} attempts: {detail[:300]}"
        )

    def stream(
        self,
        prompt: str,
        *,
        max_tokens: int | None = None,
        system: str | None = None,
    ) -> Iterator[str]:
        messages = [{"role": "user", "content": prompt}]
        if system:
            messages.insert(0, {"role": "system", "content": system})
        token_budget = max_tokens if max_tokens is not None else self.config.max_tokens
        if self.config.provider == "ollama":
            yield from self._ollama_stream(messages, token_budget)
            return

        kwargs: dict = {
            "model": self._model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_completion_tokens": token_budget,
            "stream": True,
        }
        if "gpt-oss" in self._model:
            kwargs["temperature"] = 1
            if self.config.reasoning_effort:
                kwargs["reasoning_effort"] = self.config.reasoning_effort
        self._apply_model_kwargs(kwargs)
        stream = self._client.chat.completions.create(**kwargs)
        for event in stream:
            try:
                delta = event.choices[0].delta.content
            except Exception:
                delta = None
            if delta:
                yield delta


def build_llm_engine(config: LLMConfig) -> LLMEngine:
    if config.provider in ("groq", "ollama", "openai", "openai_compatible"):
        return OpenAIEngine(config)
    raise ValueError(f"Unsupported LLM provider: '{config.provider}'")
