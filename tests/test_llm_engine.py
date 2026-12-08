from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.llm.engine import LLMEngineError, LLMResponse, OpenAIEngine, build_llm_engine
from src.utils.config import LLMConfig


def test_build_llm_engine_rejects_unknown_provider():
    with pytest.raises(ValueError, match="Unsupported"):
        build_llm_engine(LLMConfig(provider="not-a-real-provider"))


def test_engine_requires_api_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(LLMEngineError, match="Missing API key"):
        OpenAIEngine(LLMConfig(provider="groq", api_key_env="GROQ_API_KEY"))


def _groq_cfg() -> LLMConfig:
    return LLMConfig(
        provider="groq",
        model_name="openai/gpt-oss-20b",
        api_key_env="GROQ_API_KEY",
        base_url="https://api.groq.com/openai/v1",
    )


def test_engine_json_mode_uses_prompt_not_groq_schema(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"clause_found": false}'))]
    )
    with patch("src.llm.engine.OpenAI", return_value=mock_client):
        engine = OpenAIEngine(_groq_cfg())
        result = engine.generate("prompt", json_mode=True)

    assert isinstance(result, LLMResponse)
    assert "clause_found" in result.text
    kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert "response_format" not in kwargs
    assert kwargs["reasoning_effort"] == "low"
    assert kwargs["temperature"] == 1
    assert kwargs["max_completion_tokens"] == 1024
    assert kwargs["model"] == "openai/gpt-oss-20b"


def test_engine_respects_max_tokens_override(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))]
    )
    with patch("src.llm.engine.OpenAI", return_value=mock_client):
        engine = OpenAIEngine(_groq_cfg())
        engine.generate("prompt", json_mode=True, max_tokens=4096)

    kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert kwargs["max_completion_tokens"] == 4096


def test_engine_summary_is_plain_text(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="A short summary."))]
    )
    with patch("src.llm.engine.OpenAI", return_value=mock_client):
        engine = OpenAIEngine(_groq_cfg())
        result = engine.generate("summarize", json_mode=False)

    kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert "response_format" not in kwargs
    assert "extra_body" not in kwargs
    assert result.text == "A short summary."


def test_engine_ollama_uses_native_api_chat_with_num_ctx_16384(monkeypatch):
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    cfg = LLMConfig(
        provider="ollama",
        model_name="qwen2.5:7b",
        api_key_env="OLLAMA_API_KEY",
        base_url="http://localhost:11434/v1",
    )
    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = {
        "message": {"content": '{"ok": true}'},
        "prompt_eval_count": 120,
        "eval_count": 15,
    }
    mock_stream_resp = MagicMock(status_code=200)
    mock_stream_resp.__enter__.return_value = mock_stream_resp
    mock_stream_resp.iter_lines.return_value = [
        '{"message": {"content": "hi"}, "done": false}',
        '{"message": {"content": ""}, "done": true}',
    ]
    with patch("src.llm.engine.requests.post", side_effect=[mock_resp, mock_stream_resp]) as post:
        engine = OpenAIEngine(cfg)
        res = engine.generate("prompt", json_mode=True)
        tokens = list(engine.stream("hello"))

    assert res.text == '{"ok": true}'
    assert tokens == ["hi"]
    assert post.call_args_list[0].args[0] == "http://localhost:11434/api/chat"
    assert post.call_args_list[0].kwargs["json"]["options"]["num_ctx"] == 16384
    assert post.call_args_list[0].kwargs["json"]["format"] == "json"
    assert post.call_args_list[1].args[0] == "http://localhost:11434/api/chat"
    assert post.call_args_list[1].kwargs["json"]["options"]["num_ctx"] == 16384
