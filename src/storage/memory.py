from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.preprocessing.schemas import Chunk
from src.storage.base import RetrievedChunk


def _key(tenant_id: str, contract_id: str) -> str:
    return f"{tenant_id or 'default'}::{contract_id}"


@dataclass
class _Row:
    chunk: Chunk
    embedding: np.ndarray
    tenant_id: str


@dataclass
class MemoryVectorStore:
    distance_metric: str = "cosine"
    _rows: dict[str, _Row] = field(default_factory=dict)

    def add_chunks(self, chunks: list[Chunk], embeddings, *, tenant_id: str = "") -> None:
        if not chunks:
            return
        arr = np.asarray(embeddings, dtype=np.float32)
        for chunk, emb in zip(chunks, arr):
            self._rows[chunk.chunk_id] = _Row(
                chunk=chunk,
                embedding=np.asarray(emb, dtype=np.float32),
                tenant_id=tenant_id or "default",
            )

    def query(
        self,
        query_embedding,
        top_k: int,
        contract_id: str | None = None,
        tenant_id: str | None = None,
    ) -> list[RetrievedChunk]:
        q = np.asarray(query_embedding, dtype=np.float32)
        qn = np.linalg.norm(q) or 1.0
        scored: list[RetrievedChunk] = []
        for row in self._rows.values():
            if contract_id and row.chunk.contract_id != contract_id:
                continue
            if tenant_id and row.tenant_id != tenant_id:
                continue
            emb = row.embedding
            denom = (np.linalg.norm(emb) * qn) or 1.0
            score = float(np.dot(q, emb) / denom)
            scored.append(
                RetrievedChunk(
                    chunk_id=row.chunk.chunk_id,
                    contract_id=row.chunk.contract_id,
                    text=row.chunk.text,
                    score=score,
                    chunk_index=row.chunk.chunk_index,
                    tenant_id=row.tenant_id,
                )
            )
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]

    def contract_has_chunks(self, contract_id: str, tenant_id: str = "") -> bool:
        tid = tenant_id or "default"
        return any(
            r.chunk.contract_id == contract_id and r.tenant_id == tid for r in self._rows.values()
        )

    def delete_contract(self, contract_id: str, tenant_id: str = "") -> None:
        tid = tenant_id or "default"
        dead = [
            cid
            for cid, r in self._rows.items()
            if r.chunk.contract_id == contract_id and r.tenant_id == tid
        ]
        for cid in dead:
            del self._rows[cid]


@dataclass
class MemoryDocumentStore:
    _texts: dict[str, str] = field(default_factory=dict)
    _meta: dict[str, dict] = field(default_factory=dict)

    def put_text(self, contract_id: str, text: str, *, tenant_id: str = "", meta: dict | None = None) -> None:
        k = _key(tenant_id, contract_id)
        self._texts[k] = text
        self._meta[k] = dict(meta or {})

    def get_text(self, contract_id: str, tenant_id: str = "") -> str | None:
        return self._texts.get(_key(tenant_id, contract_id))

    def get_meta(self, contract_id: str, tenant_id: str = "") -> dict:
        return dict(self._meta.get(_key(tenant_id, contract_id)) or {})

    def append_text(self, contract_id: str, text: str, *, tenant_id: str = "") -> str:
        k = _key(tenant_id, contract_id)
        prev = self._texts.get(k) or ""
        merged = f"{prev}\n{text}".strip() if prev else text
        self._texts[k] = merged
        return merged

    def delete_contract(self, contract_id: str, tenant_id: str = "") -> None:
        k = _key(tenant_id, contract_id)
        self._texts.pop(k, None)
        self._meta.pop(k, None)


# Process-wide singleton stores so batched ingest + analyze share state on one instance.
_GLOBAL_VECTOR: MemoryVectorStore | None = None
_GLOBAL_DOCS: MemoryDocumentStore | None = None


def get_global_memory_vector() -> MemoryVectorStore:
    global _GLOBAL_VECTOR
    if _GLOBAL_VECTOR is None:
        _GLOBAL_VECTOR = MemoryVectorStore()
    return _GLOBAL_VECTOR


def get_global_memory_docs() -> MemoryDocumentStore:
    global _GLOBAL_DOCS
    if _GLOBAL_DOCS is None:
        _GLOBAL_DOCS = MemoryDocumentStore()
    return _GLOBAL_DOCS
