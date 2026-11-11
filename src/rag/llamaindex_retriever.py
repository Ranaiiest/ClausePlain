"""LlamaIndex retrieval over already-chunked contract text."""
from __future__ import annotations

from llama_index.core import Document, Settings, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from src.utils.config import EmbeddingConfig, RetrievalConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)

_INDEX_CACHE: dict[str, VectorStoreIndex] = {}
_EMBED_READY = False


def _ensure_embed_model(embedding: EmbeddingConfig) -> None:
    global _EMBED_READY
    if _EMBED_READY:
        return
    Settings.embed_model = HuggingFaceEmbedding(
        model_name=embedding.model_name,
        device=embedding.device,
    )
    Settings.chunk_size = 512
    Settings.chunk_overlap = 64
    _EMBED_READY = True
    logger.info("LlamaIndex embed model ready: {}", embedding.model_name)


def build_or_get_index(
    contract_id: str,
    text: str,
    embedding: EmbeddingConfig,
    *,
    force_rebuild: bool = False,
) -> VectorStoreIndex:
    """Index one document in-memory with LlamaIndex (per contract_id)."""
    _ensure_embed_model(embedding)
    if not force_rebuild and contract_id in _INDEX_CACHE:
        return _INDEX_CACHE[contract_id]

    doc = Document(text=text, metadata={"contract_id": contract_id})
    splitter = SentenceSplitter(chunk_size=512, chunk_overlap=64)
    nodes = splitter.get_nodes_from_documents([doc])
    index = VectorStoreIndex(nodes)
    _INDEX_CACHE[contract_id] = index
    logger.info("LlamaIndex built for '{}' ({} nodes).", contract_id, len(nodes))
    return index


def retrieve_context(
    contract_id: str,
    text: str,
    query: str,
    embedding: EmbeddingConfig,
    retrieval: RetrievalConfig,
) -> str:
    """Return top passages for a question using LlamaIndex similarity search."""
    index = build_or_get_index(contract_id, text, embedding)
    engine = index.as_retriever(similarity_top_k=max(retrieval.top_k, 5))
    nodes = engine.retrieve(query)
    if not nodes:
        return "(No matching passages.)"
    parts = []
    for i, node in enumerate(nodes):
        parts.append(f"[Passage {i} | score={node.score or 0:.3f}]\n{node.get_content().strip()}")
    return "\n\n---\n\n".join(parts)
