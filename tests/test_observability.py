import os

import pytest

from src.guardrails.refusal import enforce_refusal
from src.observability import tracing


@pytest.fixture(autouse=True)
def restore_env():
    snapshot = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(snapshot)


@pytest.fixture
def no_key(monkeypatch):
    for name in ("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY", "LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
        monkeypatch.delenv(name, raising=False)


def test_tracing_off_without_key(no_key):
    assert tracing.tracing_enabled() is False
    assert tracing.configure_tracing("test-project") is False


def test_wrap_llm_client_is_identity_without_key(no_key):
    client = object()
    assert tracing.wrap_llm_client(client) is client


def test_annotate_is_safe_outside_a_trace(no_key):
    tracing.annotate(contract_id="c1", tags=["x"])


def test_traced_functions_still_return_values_without_key(no_key):
    out = enforce_refusal("The salary is definitely $1,000,000 forever.", "Notice period is 60 days.")
    assert "can't find" in out.lower()


def test_tracing_on_with_key(monkeypatch):
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2_test_key")
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    monkeypatch.delenv("LANGCHAIN_TRACING_V2", raising=False)
    monkeypatch.delenv("LANGSMITH_PROJECT", raising=False)
    assert tracing.tracing_enabled() is True
    assert tracing.configure_tracing("clauseplain-test") is True
    import os

    assert os.environ["LANGSMITH_PROJECT"] == "clauseplain-test"


def test_explicit_false_flag_disables_tracing(monkeypatch):
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2_test_key")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    assert tracing.tracing_enabled() is False


def test_trace_inputs_false_hides_payloads(monkeypatch):
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2_test_key")
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    tracing.configure_tracing("clauseplain-test", trace_inputs=False)
    import os

    assert os.environ["LANGSMITH_HIDE_INPUTS"] == "true"
    assert os.environ["LANGSMITH_HIDE_OUTPUTS"] == "true"
