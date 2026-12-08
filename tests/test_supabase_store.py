from unittest.mock import MagicMock, patch

import numpy as np

from src.preprocessing.schemas import Chunk
from src.storage.factory import build_document_store, build_vector_store
from src.storage.memory import MemoryDocumentStore, MemoryVectorStore
from src.storage.supabase_store import (
    SupabaseDocumentStore,
    SupabaseVectorStore,
    supabase_configured,
)


def test_factory_falls_back_to_memory_without_supabase_env(monkeypatch):
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SECRET_KEY", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_ROLE_KEY", raising=False)
    assert supabase_configured() is False
    assert isinstance(build_vector_store(), MemoryVectorStore)
    assert isinstance(build_document_store(), MemoryDocumentStore)


def test_factory_selects_supabase_when_env_set(monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "https://demo.supabase.co")
    monkeypatch.setenv("SUPABASE_SECRET_KEY", "sb_secret_test")
    assert supabase_configured() is True
    assert isinstance(build_vector_store(), SupabaseVectorStore)
    assert isinstance(build_document_store(), SupabaseDocumentStore)


def test_supabase_vector_and_document_roundtrip(monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "https://demo.supabase.co")
    monkeypatch.setenv("SUPABASE_SECRET_KEY", "sb_secret_test")

    put_resp = MagicMock(status_code=201)
    get_resp = MagicMock(status_code=200)
    get_resp.json.return_value = [{"content": "hello contract", "meta": {"title": "NDA"}}]
    query_resp = MagicMock(status_code=200)
    query_resp.json.return_value = [
        {
            "chunk_id": "c1",
            "contract_id": "nda_1",
            "tenant_id": "t1",
            "chunk_index": 0,
            "content": "hello contract",
            "score": 0.98,
        }
    ]

    with patch("src.storage.supabase_store.requests.request", side_effect=[put_resp, get_resp, put_resp, query_resp]) as req:
        docs = SupabaseDocumentStore()
        docs.put_text("nda_1", "hello contract", tenant_id="t1", meta={"title": "NDA"})
        assert docs.get_text("nda_1", tenant_id="t1") == "hello contract"

        vecs = SupabaseVectorStore()
        chunk = Chunk(
            chunk_id="c1",
            contract_id="nda_1",
            text="hello contract",
            start_offset=0,
            end_offset=14,
            chunk_index=0,
        )
        vecs.add_chunks([chunk], np.ones((1, 4), dtype=np.float32), tenant_id="t1")
        hits = vecs.query(np.ones(4, dtype=np.float32), top_k=3, contract_id="nda_1", tenant_id="t1")

    assert len(hits) == 1
    assert hits[0].chunk_id == "c1"
    assert hits[0].score == 0.98
    assert req.call_count == 4
