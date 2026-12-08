from collections.abc import Iterator

import pytest

from src.llm.engine import LLMEngine, LLMResponse
from src.product.workspace import DocumentWorkspace
from src.utils.config import AppConfig

NDA = (
    "MUTUAL NON-DISCLOSURE AGREEMENT. This Agreement is entered into between Acme Corp "
    "(the Disclosing Party) and Beta LLC (the Receiving Party). The Receiving Party shall "
    "keep all Confidential Information secret for a period of three (3) years. Either party "
    "may terminate this Agreement with thirty (30) days written notice. This Agreement is "
    "governed by the laws of the State of Delaware. The parties agree to the obligations, "
    "warranties, and indemnification terms set forth herein."
)


class FakeLLM(LLMEngine):
    def __init__(self, chunks: list[str]):
        self.chunks = chunks

    def generate(self, prompt, *, json_mode=False, max_tokens=None, system=None) -> LLMResponse:
        return LLMResponse(text="".join(self.chunks), latency_seconds=0.01, model_name="fake")

    def stream(self, prompt, *, max_tokens=None, system=None) -> Iterator[str]:
        yield from self.chunks


@pytest.fixture
def workspace(monkeypatch):
    for name in ("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    cfg = AppConfig()
    cfg.llm.provider = "ollama"
    ws = DocumentWorkspace(cfg)
    ws.ingest_batch(
        tenant_id="t1",
        contract_id="nda_1",
        title="NDA",
        pages=[NDA],
        page_start=1,
        page_end=1,
        total_pages=1,
        is_final=True,
    )
    return ws


def _use(ws: DocumentWorkspace, chunks: list[str]) -> None:
    ws.llm = FakeLLM(chunks)
    ws.chat.llm = ws.llm
    ws.analyzer.llm = ws.llm


def test_stream_events_grounded_answer(workspace):
    _use(workspace, ["Confidential Information ", "stays secret for three (3) years."])
    events = list(
        workspace.ask_stream_events("nda_1", "NDA", "How long is confidentiality?", tenant_id="t1")
    )
    types = [e["type"] for e in events]
    assert types[0] == "citations"
    assert events[0]["citations"], "expected retrieved passages"
    assert types.count("token") == 2
    assert "replace" not in types
    assert events[-1] == {"type": "done", "answer": "Confidential Information stays secret for three (3) years."}


def test_stream_events_replaces_ungrounded_answer(workspace):
    _use(workspace, ["The CEO earns ", "$9,000,000 in stock bonuses."])
    events = list(workspace.ask_stream_events("nda_1", "NDA", "What is the CEO salary?", tenant_id="t1"))
    types = [e["type"] for e in events]
    assert "replace" in types
    assert "can't find" in events[-1]["answer"].lower()


def test_stream_events_scoped_to_tenant(workspace):
    _use(workspace, ["anything"])
    events = list(
        workspace.ask_stream_events("nda_1", "NDA", "Who are the parties?", tenant_id="other")
    )
    assert events[0]["citations"] == []
