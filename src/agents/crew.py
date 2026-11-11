"""Multi-agent document analysis: Scout → Clause Analyst → Risk Explainer.

Primary path uses CrewAI when the package imports (Python ≤3.13 recommended).
On Python 3.14+ (or any missing CrewAI install), the same three roles run as a
LangChain sequential chain so the product stays agentic and LangSmith-traced.
"""
from __future__ import annotations

import time
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from src.llm.langchain_llm import build_chat_model
from src.product.parser import parse_document_analysis
from src.product.prompts import ANALYSIS_SYSTEM, ANALYSIS_USER
from src.product.schemas import DocumentAnalysis
from src.utils.config import AppConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)

PipelineKind = Literal["crewai", "langchain-agents"]


def crewai_available() -> bool:
    try:
        import crewai  # noqa: F401

        return True
    except Exception:
        return False


def run_analysis_crew(
    config: AppConfig,
    *,
    title: str,
    context: str,
) -> tuple[DocumentAnalysis, float, str, PipelineKind]:
    """
    Run a 3-agent pipeline on retrieved excerpts.

    Agents (roles an interviewer can point to):
      1. Document Scout — identifies document type and parties
      2. Clause Analyst — extracts obligations, money, conditions as JSON
      3. Risk Explainer — adds watch-outs + plain-English glossary polish
    """
    if crewai_available():
        try:
            return _run_with_crewai(config, title=title, context=context)
        except Exception as exc:
            logger.warning("CrewAI kickoff failed ({}), using LangChain agents.", exc)
    return _run_with_langchain_agents(config, title=title, context=context)


def _run_with_crewai(
    config: AppConfig,
    *,
    title: str,
    context: str,
) -> tuple[DocumentAnalysis, float, str, PipelineKind]:
    from crewai import Agent, Crew, Process, Task

    start = time.perf_counter()
    llm = build_chat_model(config.llm, max_tokens=config.llm.analysis_max_tokens)

    scout = Agent(
        role="Legal Document Scout",
        goal="Identify the document type, parties, and what the file is about from excerpts only.",
        backstory=(
            "You are a careful intake paralegal. You never invent parties or dates. "
            "You only use the provided excerpts."
        ),
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )
    analyst = Agent(
        role="Contract Clause Analyst",
        goal="Extract structured clauses, obligations, money terms, and conditions as strict JSON.",
        backstory=(
            "You are a meticulous contract analyst. You copy short verbatim excerpts. "
            "You never invent legal terms that are not in the text."
        ),
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )
    explainer = Agent(
        role="Plain-Language Risk Explainer",
        goal="Polish the analysis with clear watch-outs and glossary definitions for non-lawyers.",
        backstory=(
            "You explain legal jargon in everyday English. You are not a lawyer and do not give advice."
        ),
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )

    scout_task = Task(
        description=(
            f"Document filename: {title}\n\nExcerpts:\n{context}\n\n"
            "Write a short intake note: document_type, parties list, key_dates, and a 3-sentence overview. "
            "If this is clearly not a legal instrument, say so."
        ),
        expected_output="Short intake note with type, parties, dates, overview.",
        agent=scout,
    )
    analyst_task = Task(
        description=(
            ANALYSIS_USER.format(title=title, context=context)
            + "\n\nUse the scout intake notes as hints but trust the excerpts more. "
            "Return ONLY one JSON object matching the schema in the instructions."
        ),
        expected_output="Single JSON object for DocumentAnalysis.",
        agent=analyst,
        context=[scout_task],
    )
    explainer_task = Task(
        description=(
            "Take the JSON from the clause analyst. Improve watch_outs and legal_terms "
            "(plain_english + why_it_matters) so a non-lawyer understands risks. "
            "Keep every amount, date, and party accurate. Return the FULL updated JSON only — "
            "no markdown fences, no commentary."
        ),
        expected_output="Final DocumentAnalysis JSON object only.",
        agent=explainer,
        context=[analyst_task],
    )

    crew = Crew(
        agents=[scout, analyst, explainer],
        tasks=[scout_task, analyst_task, explainer_task],
        process=Process.sequential,
        verbose=False,
    )
    raw = crew.kickoff()
    text = str(raw)
    analysis = parse_document_analysis(text, fallback_title=title)
    elapsed = round(time.perf_counter() - start, 4)
    logger.info("CrewAI analysis finished in {:.2f}s for '{}'", elapsed, title)
    return analysis, elapsed, config.llm.model_name, "crewai"


def _run_with_langchain_agents(
    config: AppConfig,
    *,
    title: str,
    context: str,
) -> tuple[DocumentAnalysis, float, str, PipelineKind]:
    """Same three roles as the CrewAI crew, chained with LangChain (LangSmith-visible)."""
    start = time.perf_counter()
    llm = build_chat_model(config.llm, max_tokens=config.llm.analysis_max_tokens)

    scout_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a Legal Document Scout (intake paralegal). "
                "Use only the excerpts. Never invent parties or dates.",
            ),
            (
                "human",
                "Document filename: {title}\n\nExcerpts:\n{context}\n\n"
                "Write a short intake note: document_type, parties list, key_dates, "
                "and a 3-sentence overview. If this is clearly not a legal instrument, say so.",
            ),
        ]
    )
    scout_note = (scout_prompt | llm | StrOutputParser()).invoke(
        {"title": title, "context": context}
    )

    analyst_messages = [
        SystemMessage(content=ANALYSIS_SYSTEM),
        HumanMessage(
            content=(
                ANALYSIS_USER.format(title=title, context=context)
                + "\n\nScout intake notes (hints only; trust excerpts more):\n"
                + scout_note
                + "\n\nReturn ONLY one JSON object matching the schema."
            )
        ),
    ]
    draft_json = llm.invoke(analyst_messages).content
    if isinstance(draft_json, list):
        draft_json = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in draft_json
        )
    draft_json = str(draft_json)

    explainer_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a Plain-Language Risk Explainer. Improve watch_outs and legal_terms "
                "so a non-lawyer understands risks. Keep amounts, dates, and parties accurate. "
                "Return the FULL updated JSON only — no markdown fences, no commentary.",
            ),
            (
                "human",
                "Draft JSON from the Clause Analyst:\n{draft}\n\n"
                "Return the complete improved DocumentAnalysis JSON object only.",
            ),
        ]
    )
    final_json = (explainer_prompt | llm | StrOutputParser()).invoke({"draft": draft_json})

    analysis = parse_document_analysis(final_json, fallback_title=title)
    elapsed = round(time.perf_counter() - start, 4)
    logger.info("LangChain multi-agent analysis finished in {:.2f}s for '{}'", elapsed, title)
    return analysis, elapsed, config.llm.model_name, "langchain-agents"
