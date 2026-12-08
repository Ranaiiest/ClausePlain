from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import requests
from loguru import logger

from src.preprocessing.schemas import Chunk
from src.storage.base import RetrievedChunk
from src.utils.config import resolve_secret


def _supabase_creds() -> tuple[str, str]:
    url = resolve_secret("SUPABASE_URL").rstrip("/").removesuffix("/rest/v1")
    key = resolve_secret("SUPABASE_SECRET_KEY") or resolve_secret("SUPABASE_SERVICE_ROLE_KEY")
    return url, key


def supabase_configured() -> bool:
    url, key = _supabase_creds()
    return bool(url and key)


def _vector_literal(vec) -> str:
    arr = np.asarray(vec, dtype=np.float32).tolist()
    return "[" + ",".join(f"{float(x):.6f}" for x in arr) + "]"


@dataclass
class _SupabaseClient:
    base_url: str
    secret_key: str
    timeout: float = 20.0

    @classmethod
    def from_env(cls) -> _SupabaseClient:
        url, key = _supabase_creds()
        if not url or not key:
            raise RuntimeError("SUPABASE_URL and SUPABASE_SECRET_KEY must be set.")
        return cls(base_url=url, secret_key=key)

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        headers = {
            "apikey": self.secret_key,
            "Authorization": f"Bearer {self.secret_key}",
            "Content-Type": "application/json",
        }
        if extra:
            headers.update(extra)
        return headers

    def rest(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, str] | None = None,
        json_body: object | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> requests.Response:
        url = f"{self.base_url}/rest/v1/{path.lstrip('/')}"
        resp = requests.request(
            method,
            url,
            params=params,
            json=json_body,
            headers=self._headers(extra_headers),
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp


class SupabaseVectorStore:
    """VectorRepository backed by Supabase pgvector via PostgREST."""

    def __init__(self, client: _SupabaseClient | None = None):
        self._client = client or _SupabaseClient.from_env()

    def add_chunks(self, chunks: list[Chunk], embeddings, *, tenant_id: str = "") -> None:
        if not chunks:
            return
        tid = tenant_id or "default"
        arr = np.asarray(embeddings, dtype=np.float32)
        rows = [
            {
                "chunk_id": chunk.chunk_id,
                "tenant_id": tid,
                "contract_id": chunk.contract_id,
                "chunk_index": chunk.chunk_index,
                "content": chunk.text,
                "embedding": _vector_literal(emb),
            }
            for chunk, emb in zip(chunks, arr)
        ]
        self._client.rest(
            "POST",
            "clauseplain_chunks",
            params={"on_conflict": "chunk_id"},
            json_body=rows,
            extra_headers={"Prefer": "resolution=merge-duplicates,return=minimal"},
        )

    def query(
        self,
        query_embedding,
        top_k: int,
        contract_id: str | None = None,
        tenant_id: str | None = None,
    ) -> list[RetrievedChunk]:
        payload: dict[str, object] = {
            "query_embedding": _vector_literal(query_embedding),
            "match_count": max(1, int(top_k)),
            "filter_contract_id": contract_id,
            "filter_tenant_id": tenant_id or None,
        }
        resp = self._client.rest("POST", "rpc/match_document_chunks", json_body=payload)
        items = resp.json() or []
        return [
            RetrievedChunk(
                chunk_id=row["chunk_id"],
                contract_id=row["contract_id"],
                text=row["content"],
                score=float(row.get("score") or 0.0),
                chunk_index=int(row.get("chunk_index") or 0),
                tenant_id=row.get("tenant_id") or "",
            )
            for row in items
        ]

    def contract_has_chunks(self, contract_id: str, tenant_id: str = "") -> bool:
        tid = tenant_id or "default"
        resp = self._client.rest(
            "GET",
            "clauseplain_chunks",
            params={
                "select": "chunk_id",
                "tenant_id": f"eq.{tid}",
                "contract_id": f"eq.{contract_id}",
                "limit": "1",
            },
        )
        return bool(resp.json())

    def delete_contract(self, contract_id: str, tenant_id: str = "") -> None:
        tid = tenant_id or "default"
        self._client.rest(
            "DELETE",
            "clauseplain_chunks",
            params={
                "tenant_id": f"eq.{tid}",
                "contract_id": f"eq.{contract_id}",
            },
        )

    def cleanup_expired(self, ttl_hours: int = 24) -> None:
        """Best-effort TTL purge of old documents/chunks to save free-tier space."""
        try:
            self._client.rest(
                "POST",
                "rpc/cleanup_expired_clauseplain",
                json_body={"ttl_hours": max(1, int(ttl_hours))},
            )
        except Exception as exc:
            logger.warning("Supabase TTL cleanup skipped: {}", exc)


class SupabaseDocumentStore:
    """DocumentStore backed by Supabase Postgres via PostgREST."""

    def __init__(self, client: _SupabaseClient | None = None):
        self._client = client or _SupabaseClient.from_env()

    def put_text(
        self, contract_id: str, text: str, *, tenant_id: str = "", meta: dict | None = None
    ) -> None:
        tid = tenant_id or "default"
        self._client.rest(
            "POST",
            "clauseplain_documents",
            params={"on_conflict": "tenant_id,contract_id"},
            json_body={
                "tenant_id": tid,
                "contract_id": contract_id,
                "content": text,
                "meta": dict(meta or {}),
            },
            extra_headers={"Prefer": "resolution=merge-duplicates,return=minimal"},
        )

    def get_text(self, contract_id: str, tenant_id: str = "") -> str | None:
        row = self._fetch_row(contract_id, tenant_id)
        return row.get("content") if row is not None else None

    def get_meta(self, contract_id: str, tenant_id: str = "") -> dict:
        row = self._fetch_row(contract_id, tenant_id)
        return dict((row or {}).get("meta") or {})

    def append_text(self, contract_id: str, text: str, *, tenant_id: str = "") -> str:
        row = self._fetch_row(contract_id, tenant_id)
        prev = (row or {}).get("content") or ""
        meta = (row or {}).get("meta") or {}
        merged = f"{prev}\n{text}".strip() if prev else text
        self.put_text(contract_id, merged, tenant_id=tenant_id, meta=meta)
        return merged

    def delete_contract(self, contract_id: str, tenant_id: str = "") -> None:
        tid = tenant_id or "default"
        self._client.rest(
            "DELETE",
            "clauseplain_documents",
            params={
                "tenant_id": f"eq.{tid}",
                "contract_id": f"eq.{contract_id}",
            },
        )

    def _fetch_row(self, contract_id: str, tenant_id: str = "") -> dict | None:
        tid = tenant_id or "default"
        resp = self._client.rest(
            "GET",
            "clauseplain_documents",
            params={
                "select": "content,meta",
                "tenant_id": f"eq.{tid}",
                "contract_id": f"eq.{contract_id}",
                "limit": "1",
            },
        )
        rows = resp.json() or []
        return rows[0] if rows else None
