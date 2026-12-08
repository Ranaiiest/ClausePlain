from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from src.preprocessing.schemas import Chunk


@dataclass
class RetrievedChunk:
    chunk_id: str
    contract_id: str
    text: str
    score: float
    chunk_index: int
    tenant_id: str = ""


class VectorRepository(Protocol):
    def add_chunks(self, chunks: list[Chunk], embeddings, *, tenant_id: str = "") -> None: ...

    def query(
        self,
        query_embedding,
        top_k: int,
        contract_id: str | None = None,
        tenant_id: str | None = None,
    ) -> list[RetrievedChunk]: ...

    def contract_has_chunks(self, contract_id: str, tenant_id: str = "") -> bool: ...

    def delete_contract(self, contract_id: str, tenant_id: str = "") -> None: ...


class DocumentStore(Protocol):
    def put_text(self, contract_id: str, text: str, *, tenant_id: str = "", meta: dict | None = None) -> None: ...

    def get_text(self, contract_id: str, tenant_id: str = "") -> str | None: ...

    def get_meta(self, contract_id: str, tenant_id: str = "") -> dict: ...

    def append_text(self, contract_id: str, text: str, *, tenant_id: str = "") -> str: ...

    def delete_contract(self, contract_id: str, tenant_id: str = "") -> None: ...
