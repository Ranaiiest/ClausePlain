from src.observability.langsmith_setup import configure_langsmith, tracing_enabled


def test_tracing_off_without_key(monkeypatch):
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.delenv("LANGCHAIN_API_KEY", raising=False)
    monkeypatch.delenv("LANGCHAIN_TRACING_V2", raising=False)
    # Reset module latch so the test is deterministic
    import src.observability.langsmith_setup as mod

    mod._CONFIGURED = False
    assert configure_langsmith("test-project") is False
    assert tracing_enabled() is False


def test_tracing_on_with_key(monkeypatch):
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2_test_key")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    import src.observability.langsmith_setup as mod

    mod._CONFIGURED = False
    assert configure_langsmith("clauseplain-test") is True
    assert tracing_enabled() is True
