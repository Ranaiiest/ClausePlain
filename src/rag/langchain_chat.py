"""LangChain LCEL Q&A chain — automatically traced in LangSmith when enabled."""
from __future__ import annotations

import time

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from src.llm.langchain_llm import build_chat_model
from src.product.schemas import ChatTurn
from src.rag.llamaindex_retriever import retrieve_context
from src.utils.config import AppConfig


_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You explain legal documents in clear English. Answer only from the excerpts. "
            "Quote numbers and deadlines when present. If the answer is not in the excerpts, say so. "
            "You are not a lawyer.",
        ),
        (
            "human",
            "Document: {title}\n\nExcerpts:\n{context}\n\nConversation so far:\n{history}\n\n"
            "User question: {question}\n\nAnswer in plain English.",
        ),
    ]
)


def _format_history(history: list[ChatTurn] | None) -> str:
    if not history:
        return "(none)"
    lines = []
    for turn in history[-6:]:
        label = "User" if turn.role == "user" else "Assistant"
        lines.append(f"{label}: {turn.content}")
    return "\n".join(lines)


def answer_with_langchain(
    config: AppConfig,
    *,
    contract_id: str,
    title: str,
    document_text: str,
    question: str,
    history: list[ChatTurn] | None = None,
) -> tuple[str, float]:
    """Retrieve with LlamaIndex, answer with a LangChain chain (LangSmith-visible)."""
    start = time.perf_counter()
    context = retrieve_context(
        contract_id,
        document_text,
        question,
        config.embedding,
        config.retrieval,
    )
    llm = build_chat_model(config.llm, max_tokens=config.llm.chat_max_tokens)
    chain = _PROMPT | llm | StrOutputParser()
    answer = chain.invoke(
        {
            "title": title,
            "context": context,
            "history": _format_history(history),
            "question": question.strip(),
        }
    )
    return answer.strip(), round(time.perf_counter() - start, 4)
