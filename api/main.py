from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ingestion.limits import NotLegalDocumentError, UploadRejectedError
from src.product.schemas import ChatTurn
from src.product.workspace import DocumentWorkspace, make_contract_id
from src.ui.loaders import GROQ_MODELS, ollama_status
from src.utils.config import load_config, resolve_secret
from src.utils.ssl_certs import configure_ssl_for_corporate_proxy

configure_ssl_for_corporate_proxy()

app = FastAPI(title="ClausePlain API", version="1.0.0")

_extra_origins = [o.strip() for o in (os.getenv("CORS_ORIGINS") or "").split(",") if o.strip()]
_default_origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "https://*.vercel.app",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if os.getenv("CORS_ALLOW_ALL", "1") == "1" else [*_default_origins, *_extra_origins],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_workspace: DocumentWorkspace | None = None


def get_workspace() -> DocumentWorkspace:
    global _workspace
    if _workspace is None:
        _workspace = DocumentWorkspace(load_config(str(ROOT / "configs" / "config.yaml")))
    return _workspace


@app.on_event("startup")
def _startup() -> None:
    get_workspace()


class HealthResponse(BaseModel):
    status: str
    service: str
    embedding_provider: str
    storage_backend: str
    default_llm_provider: str


class ProviderStatusResponse(BaseModel):
    ollama_online: bool
    ollama_models: list[str]
    groq_ready: bool
    groq_models: list[str]
    default_provider: str


class IngestBatchRequest(BaseModel):
    tenant_id: str = "default"
    contract_id: str | None = None
    title: str = "document"
    pages: list[str] = Field(default_factory=list)
    page_start: int = 1
    page_end: int = 1
    total_pages: int = 1
    is_final: bool = False
    provider: str | None = None
    model: str | None = None


class AnalyzeRequest(BaseModel):
    tenant_id: str = "default"
    contract_id: str
    title: str | None = None
    provider: str = "ollama"
    model: str | None = None


class AskRequest(BaseModel):
    tenant_id: str = "default"
    contract_id: str
    question: str
    title: str | None = None
    history: list[dict] = Field(default_factory=list)
    provider: str = "ollama"
    model: str | None = None


def _apply_provider(ws: DocumentWorkspace, provider: str | None, model: str | None) -> None:
    if not provider:
        return
    ws.configure_llm(provider=provider, model_name=model or "")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    ws = get_workspace()
    from src.storage.supabase_store import supabase_configured

    return HealthResponse(
        status="ok",
        service="clauseplain-api",
        embedding_provider=ws.config.embedding.provider,
        storage_backend="supabase" if supabase_configured() else "memory",
        default_llm_provider=ws.config.llm.provider,
    )


@app.get("/v1/providers", response_model=ProviderStatusResponse)
def providers() -> ProviderStatusResponse:
    if os.getenv("VERCEL"):
        online, models = False, []
    else:
        online, models = ollama_status()
    groq_ready = bool(resolve_secret("GROQ_API_KEY"))
    default = "ollama" if (online and models) else "groq"
    return ProviderStatusResponse(
        ollama_online=online,
        ollama_models=models,
        groq_ready=groq_ready,
        groq_models=list(GROQ_MODELS),
        default_provider=default,
    )


@app.post("/v1/documents/ingest-batch")
def ingest_batch(body: IngestBatchRequest) -> dict:
    ws = get_workspace()
    _apply_provider(ws, body.provider, body.model)
    sample = "\n".join(body.pages)[:2000]
    contract_id = body.contract_id or make_contract_id(body.title, sample)
    try:
        result = ws.ingest_batch(
            tenant_id=body.tenant_id,
            contract_id=contract_id,
            title=body.title,
            pages=body.pages,
            page_start=body.page_start,
            page_end=body.page_end,
            total_pages=body.total_pages,
            is_final=body.is_final,
        )
    except NotLegalDocumentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except UploadRejectedError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    result["contract_id"] = contract_id
    result["tenant_id"] = body.tenant_id
    return result


@app.post("/v1/documents/analyze")
def analyze(body: AnalyzeRequest) -> dict:
    ws = get_workspace()
    _apply_provider(ws, body.provider, body.model)
    try:
        result = ws.analyze_id(
            tenant_id=body.tenant_id,
            contract_id=body.contract_id,
            title=body.title,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except NotLegalDocumentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if result.rejected or result.analysis is None:
        raise HTTPException(status_code=400, detail=result.rejection_reason or "Rejected")

    return {
        "tenant_id": body.tenant_id,
        "contract_id": body.contract_id,
        "title": result.contract.title if result.contract else body.title,
        "latency_seconds": result.latency_seconds,
        "model_name": result.model_name,
        "analysis": result.analysis.model_dump(),
        "verification": getattr(result.analysis, "verification", None),
    }


@app.post("/v1/documents/ask/stream")
def ask_stream(body: AskRequest) -> StreamingResponse:
    ws = get_workspace()
    _apply_provider(ws, body.provider, body.model)
    meta = ws.doc_store.get_meta(body.contract_id, tenant_id=body.tenant_id)
    title = body.title or meta.get("title") or body.contract_id
    if not ws.doc_store.get_text(body.contract_id, tenant_id=body.tenant_id):
        raise HTTPException(status_code=404, detail="Unknown contract_id for tenant")

    history = [
        ChatTurn(role=h.get("role", "user"), content=h.get("content", "")) for h in body.history
    ]
    events = ws.ask_stream_events(
        body.contract_id,
        title,
        body.question,
        history=history,
        tenant_id=body.tenant_id,
    )

    def event_gen() -> Iterator[str]:
        for event in events:
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@app.delete("/v1/documents/{contract_id}")
def delete_document(contract_id: str, tenant_id: str = "default") -> dict:
    ws = get_workspace()
    ws.delete_contract(contract_id, tenant_id=tenant_id)
    return {"deleted": True, "contract_id": contract_id, "tenant_id": tenant_id}


# Local ASGI entry: `uvicorn api.main:app --reload --port 8000`
