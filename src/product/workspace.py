from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from src.embeddings.embedder import get_shared_embedder
from src.guardrails.citation import verify_analysis
from src.guardrails.input import scan_and_sanitize
from src.guardrails.refusal import enforce_refusal
from src.ingestion.document_loader import load_legal_document
from src.ingestion.limits import NotLegalDocumentError
from src.ingestion.schemas import Contract
from src.llm.engine import build_llm_engine
from src.observability.tracing import annotate, configure_tracing, traceable
from src.preprocessing.chunker import AdaptiveChunker
from src.preprocessing.cleaner import TextCleaner
from src.product.analyzer import DocumentAnalyzer
from src.product.chat import DocumentChat
from src.product.prompts import PROMPT_VERSION
from src.product.schemas import ChatTurn, DocumentAnalysis
from src.storage.factory import build_document_store, build_vector_store
from src.utils.config import AppConfig, llm_config_for_provider
from src.utils.helpers import slugify, stable_hash
from src.utils.logger import get_logger
from src.utils.ssl_certs import configure_ssl_for_corporate_proxy

logger = get_logger(__name__)


@dataclass
class AnalyzeResult:
    contract: Contract | None
    analysis: DocumentAnalysis | None
    latency_seconds: float
    model_name: str
    rejected: bool
    rejection_reason: str = ""
    citations: list[dict] | None = None


class DocumentWorkspace:
    """Product pipeline optimized for serverless + dual LLM providers."""

    def __init__(self, config: AppConfig):
        self.config = config
        configure_ssl_for_corporate_proxy()
        configure_tracing(
            config.observability.langsmith_project,
            trace_inputs=config.observability.trace_inputs,
        )

        self.cleaner = TextCleaner()
        self.chunker = AdaptiveChunker(config.chunking)
        self.embedder = get_shared_embedder(config.embedding)
        self.vector_store = build_vector_store()
        self.doc_store = build_document_store()
        self.llm = build_llm_engine(config.llm)
        self.analyzer = DocumentAnalyzer(
            self.embedder,
            self.vector_store,
            self.llm,
            config.retrieval,
            analysis_max_tokens=config.llm.analysis_max_tokens,
        )
        self.chat = DocumentChat(
            self.embedder,
            self.vector_store,
            self.llm,
            config.retrieval,
            chat_max_tokens=config.llm.chat_max_tokens,
        )

    def configure_llm(
        self,
        *,
        provider: str,
        model_name: str | None = None,
        base_url: str | None = None,
    ) -> None:
        cfg = llm_config_for_provider(self.config, provider, model_name or None)
        if base_url:
            cfg = cfg.model_copy(update={"base_url": base_url.rstrip("/")})
        if (
            self.config.llm.provider == cfg.provider
            and self.config.llm.model_name == cfg.model_name
            and self.config.llm.base_url.rstrip("/") == cfg.base_url.rstrip("/")
        ):
            return
        self.config.llm = cfg
        self.llm = build_llm_engine(cfg)
        self.analyzer.llm = self.llm
        self.chat.llm = self.llm

    def load_file(self, path: str | Path, size_bytes: int | None = None) -> Contract:
        return load_legal_document(path, upload_config=self.config.upload, size_bytes=size_bytes)

    def ingest(
        self,
        contract: Contract,
        force_reembed: bool = True,
        *,
        tenant_id: str = "default",
    ) -> Contract:
        guard = scan_and_sanitize(contract.raw_text, min_words=20)
        if not guard.is_legal:
            raise NotLegalDocumentError(guard.reason, reason=guard.reason)
        text = guard.sanitized_text if self.config.guardrails.strip_injection else contract.raw_text
        cleaned = self.cleaner.clean_contract_text(contract.contract_id, text)
        contract = contract.model_copy(update={"raw_text": cleaned})
        self.doc_store.put_text(
            contract.contract_id,
            contract.raw_text,
            tenant_id=tenant_id,
            meta={"title": contract.title},
        )

        if self.vector_store.contract_has_chunks(contract.contract_id, tenant_id) and force_reembed:
            self.vector_store.delete_contract(contract.contract_id, tenant_id)
        elif self.vector_store.contract_has_chunks(contract.contract_id, tenant_id) and not force_reembed:
            return contract

        chunks = self.chunker.chunk_contract(contract)
        embeddings = self.embedder.embed_texts([c.text for c in chunks])
        self.vector_store.add_chunks(chunks, embeddings, tenant_id=tenant_id)
        logger.info("Indexed {} chunks for '{}'.", len(chunks), contract.contract_id)
        return contract

    def delete_contract(self, contract_id: str, *, tenant_id: str = "default") -> None:
        self.vector_store.delete_contract(contract_id, tenant_id=tenant_id)
        self.doc_store.delete_contract(contract_id, tenant_id=tenant_id)

    @traceable("ingest_batch")
    def ingest_batch(
        self,
        *,
        tenant_id: str,
        contract_id: str,
        title: str,
        pages: list[str],
        page_start: int,
        page_end: int,
        total_pages: int,
        is_final: bool,
    ) -> dict:
        """Append a page-text batch, chunk+embed only the new text, optionally finalize."""
        if page_start <= 1 and hasattr(self.vector_store, "cleanup_expired"):
            self.vector_store.cleanup_expired(ttl_hours=24)
        batch_text = "\n\n".join(p.strip() for p in pages if p and p.strip())
        if not batch_text:
            return {
                "contract_id": contract_id,
                "pages_indexed": 0,
                "page_start": page_start,
                "page_end": page_end,
                "total_pages": total_pages,
                "complete": is_final,
            }

        existing = self.doc_store.get_text(contract_id, tenant_id=tenant_id) or ""
        merged = self.doc_store.append_text(contract_id, batch_text, tenant_id=tenant_id)
        self.doc_store.put_text(
            contract_id,
            merged,
            tenant_id=tenant_id,
            meta={"title": title, "total_pages": total_pages},
        )

        # Chunk only the new batch for incremental indexing.
        offset = len(existing)
        temp = Contract(
            contract_id=contract_id,
            title=title,
            raw_text=batch_text,
            source_format="txt",
            source_path="",
            page_count=max(1, page_end - page_start + 1),
        )
        cleaned = self.cleaner.clean_contract_text(contract_id, batch_text)
        temp = temp.model_copy(update={"raw_text": cleaned})
        raw_chunks = self.chunker.chunk_contract(temp)
        chunks = []
        for i, ch in enumerate(raw_chunks):
            idx = offset + i
            chunks.append(
                ch.model_copy(
                    update={
                        "chunk_index": idx,
                        "chunk_id": f"{contract_id}_{idx}_{stable_hash(ch.text, 8)}",
                        "start_offset": ch.start_offset + offset,
                        "end_offset": ch.end_offset + offset,
                    }
                )
            )
        if chunks:
            embeddings = self.embedder.embed_texts([c.text for c in chunks])
            self.vector_store.add_chunks(chunks, embeddings, tenant_id=tenant_id)

        annotate(
            contract_id=contract_id,
            tenant_id=tenant_id,
            page_start=page_start,
            page_end=page_end,
            total_pages=total_pages,
            chunks_added=len(chunks),
            is_final=is_final,
        )
        complete = bool(is_final)
        if complete:
            guard = scan_and_sanitize(merged, min_words=20)
            if not guard.is_legal:
                self.delete_contract(contract_id, tenant_id=tenant_id)
                raise NotLegalDocumentError(guard.reason, reason=guard.reason)
            if guard.injection_hits and self.config.guardrails.strip_injection:
                self.doc_store.put_text(
                    contract_id,
                    guard.sanitized_text,
                    tenant_id=tenant_id,
                    meta={"title": title, "total_pages": total_pages, "sanitized": True},
                )

        return {
            "contract_id": contract_id,
            "pages_indexed": len(pages),
            "chunks_added": len(chunks),
            "page_start": page_start,
            "page_end": page_end,
            "total_pages": total_pages,
            "complete": complete,
            "char_count": len(merged),
        }

    def analyze_file(self, path: str | Path, size_bytes: int | None = None) -> AnalyzeResult:
        contract = self.load_file(path, size_bytes=size_bytes)
        contract = self.ingest(contract)
        return self.analyze_contract(contract, tenant_id="default")

    @traceable("briefing")
    def analyze_contract(
        self,
        contract: Contract,
        *,
        tenant_id: str = "default",
    ) -> AnalyzeResult:
        annotate(**self._trace_meta(contract.contract_id, tenant_id))
        analysis, latency, model = self.analyzer.analyze(
            contract.contract_id, contract.title, tenant_id=tenant_id
        )

        source = self.doc_store.get_text(contract.contract_id, tenant_id=tenant_id) or contract.raw_text
        if self.config.guardrails.enabled and self.config.guardrails.verify_citations:
            analysis = verify_analysis(analysis, source)

        if analysis.is_legal_document is False:
            return AnalyzeResult(
                contract=contract,
                analysis=analysis,
                latency_seconds=latency,
                model_name=model,
                rejected=True,
                rejection_reason=analysis.rejection_reason or "Not a legal document.",
            )
        return AnalyzeResult(
            contract=contract,
            analysis=analysis,
            latency_seconds=latency,
            model_name=model,
            rejected=False,
            citations=getattr(analysis, "verification", None),
        )

    def analyze_id(
        self,
        *,
        tenant_id: str,
        contract_id: str,
        title: str | None = None,
    ) -> AnalyzeResult:
        text = self.doc_store.get_text(contract_id, tenant_id=tenant_id)
        if not text:
            raise FileNotFoundError(f"Unknown contract_id '{contract_id}' for tenant '{tenant_id}'")
        meta = self.doc_store.get_meta(contract_id, tenant_id=tenant_id)
        contract = Contract(
            contract_id=contract_id,
            title=title or meta.get("title") or contract_id,
            raw_text=text,
            source_format="txt",
            source_path="",
            page_count=int(meta.get("total_pages") or 1),
        )
        # Ensure vectors exist (re-ingest full text if needed).
        if not self.vector_store.contract_has_chunks(contract_id, tenant_id):
            self.ingest(contract, force_reembed=True, tenant_id=tenant_id)
        return self.analyze_contract(contract, tenant_id=tenant_id)

    @traceable("retrieve_ask_context", run_type="retriever")
    def retrieve_for_question(
        self, contract_id: str, question: str, *, tenant_id: str = "default"
    ) -> tuple[str, list[dict]]:
        """Top passages for one question, scoped to tenant + contract."""
        embedding = self.embedder.embed_query(question)
        hits = self.vector_store.query(
            query_embedding=embedding,
            top_k=max(self.retrieval_top_k(), 5),
            contract_id=contract_id,
            tenant_id=tenant_id,
        )
        context = "\n\n---\n\n".join(
            f"[Passage {h.chunk_index}]\n{h.text.strip()}" for h in hits
        ) or "(No matching passages.)"
        citations = [
            {
                "chunk_id": h.chunk_id,
                "chunk_index": h.chunk_index,
                "score": round(float(h.score), 4),
                "excerpt": h.text[:280],
            }
            for h in hits
        ]
        annotate(
            contract_id=contract_id,
            tenant_id=tenant_id,
            hits=len(hits),
            top_score=citations[0]["score"] if citations else None,
        )
        return context, citations

    @traceable("ask")
    def ask(
        self,
        contract_id: str,
        title: str,
        question: str,
        history: list[ChatTurn] | None = None,
        *,
        tenant_id: str = "default",
    ) -> tuple[str, float, list[dict]]:
        annotate(**self._trace_meta(contract_id, tenant_id))
        context, citations = self.retrieve_for_question(contract_id, question, tenant_id=tenant_id)
        answer, latency = self.chat.answer_with_context(
            title=title,
            question=question,
            context=context,
            history=history,
        )
        if self.config.guardrails.enabled and self.config.guardrails.strict_refusal:
            answer = enforce_refusal(answer, context)
        return answer, latency, citations

    @traceable("ask_stream", reduce_fn=lambda events: _final_answer(events))
    def ask_stream_events(
        self,
        contract_id: str,
        title: str,
        question: str,
        history: list[ChatTurn] | None = None,
        *,
        tenant_id: str = "default",
    ) -> Iterator[dict]:
        """Yield SSE-ready events: citations → token* → replace? → done (or error)."""
        annotate(**self._trace_meta(contract_id, tenant_id))
        context, citations = self.retrieve_for_question(contract_id, question, tenant_id=tenant_id)
        yield {"type": "citations", "citations": citations}
        yield {"type": "status", "stage": "thinking"}

        prompt = self.chat.build_prompt(title, context, question, history)
        assembled: list[str] = []
        try:
            for delta in self.llm.stream(
                prompt, max_tokens=self.config.llm.chat_max_tokens, system=None
            ):
                assembled.append(delta)
                yield {"type": "token", "text": delta}
        except Exception as exc:
            annotate(tags=["llm_error"])
            yield {"type": "error", "detail": str(exc)}
            return

        final = "".join(assembled)
        if self.config.guardrails.enabled and self.config.guardrails.strict_refusal:
            checked = enforce_refusal(final, context)
            if checked != final:
                yield {"type": "replace", "text": checked}
                final = checked
        yield {"type": "done", "answer": final}

    def _trace_meta(self, contract_id: str, tenant_id: str) -> dict:
        return {
            "contract_id": contract_id,
            "tenant_id": tenant_id,
            "provider": self.config.llm.provider,
            "model": self.config.llm.model_name,
            "prompt_version": PROMPT_VERSION,
        }

    def retrieval_top_k(self) -> int:
        return self.config.retrieval.top_k


def _final_answer(events: list[dict]) -> dict:
    """Collapse streamed events into one trace output (the answer the user finally saw)."""
    answer = ""
    for event in events:
        if event.get("type") == "done":
            answer = event.get("answer", "")
        elif event.get("type") == "error":
            return {"error": event.get("detail", "")}
    return {"answer": answer}


def make_contract_id(title: str, sample_text: str = "") -> str:
    base = slugify(title) or "document"
    return f"{base}_{stable_hash(sample_text or title, 8)}"
