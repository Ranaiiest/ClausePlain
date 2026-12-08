from __future__ import annotations

from src.storage.base import DocumentStore, VectorRepository
from src.storage.memory import (
    MemoryDocumentStore,
    MemoryVectorStore,
    get_global_memory_docs,
    get_global_memory_vector,
)
from src.storage.supabase_store import (
    SupabaseDocumentStore,
    SupabaseVectorStore,
    supabase_configured,
)


def build_vector_store(*, shared: bool = True) -> VectorRepository:
    if shared and supabase_configured():
        return SupabaseVectorStore()
    return get_global_memory_vector() if shared else MemoryVectorStore()


def build_document_store(*, shared: bool = True) -> DocumentStore:
    if shared and supabase_configured():
        return SupabaseDocumentStore()
    return get_global_memory_docs() if shared else MemoryDocumentStore()
