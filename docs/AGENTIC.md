# Agentic stack — plain-English guide

Use this page when explaining ClausePlain in interviews or on a resume.

## One sentence

ClausePlain is an **agentic legal-document explainer**: a multi-agent crew writes the briefing, **LlamaIndex** finds the right passages for questions, **LangChain** answers them, and **LangSmith** can observe every LLM call.

## Libraries and where they live

| Library | Role in this app | Code |
|---|---|---|
| **LangChain** | Groq chat model wrapper; Ask Q&A chain; multi-agent fallback for analysis | `src/llm/langchain_llm.py`, `src/rag/langchain_chat.py`, `src/agents/crew.py` |
| **LlamaIndex** | Vector index + similarity retrieve for Ask | `src/rag/llamaindex_retriever.py` |
| **CrewAI** | Preferred 3-agent analysis crew (Scout → Analyst → Explainer) | `src/agents/crew.py` (`_run_with_crewai`) |
| **LangSmith** | Observability / tracing | `src/observability/langsmith_setup.py` |
| **Git** | Version control for the whole project | this repo |
| **SQL / filters** | Chroma metadata filter by `contract_id` (document-scoped retrieval) | `src/embeddings/vectordb.py` |

**MCP** is intentionally not implemented yet (next resume item).

## The three agents

1. **Document Scout** — What kind of legal file is this? Who are the parties? Short overview.
2. **Clause Analyst** — Structured JSON: money, deadlines, obligations, conditions, excerpts.
3. **Risk Explainer** — Plain-English watch-outs and glossary polish (still grounded in the text).

They run **sequentially**. The Analyst sees the Scout’s notes; the Explainer sees the Analyst’s JSON.

## Python 3.14 vs CrewAI

CrewAI’s modern wheels need **Python &lt; 3.14**. If you are on 3.14:

- The app still runs the **same three roles** with LangChain
- Briefing caption / `pipeline` shows `langchain-agents`
- To demo real CrewAI: recreate the venv with **Python 3.11** and `pip install -r requirements.txt`

## How to turn features on/off

`configs/config.yaml`:

```yaml
agentic:
  enabled: true
  use_crew_for_analysis: true
  use_llamaindex_langchain_chat: true

observability:
  langsmith_project: "clauseplain"
```

`.env` for LangSmith:

```bash
LANGCHAIN_TRACING_V2=true
LANGSMITH_API_KEY=lsv2_...
LANGCHAIN_PROJECT=clauseplain
```

Without a LangSmith key, the product still works; tracing simply stays off.

## Fallback behavior (important for reliability)

| Failure | What happens |
|---|---|
| CrewAI missing / kickoff error | LangChain multi-agent analysis |
| Multi-agent analysis throws | Classic single-pass `DocumentAnalyzer` |
| LlamaIndex / LangChain Ask throws | Classic Chroma + `DocumentChat` |

So demos stay resilient on free-tier Groq and different Python versions.

## Resume bullet examples (honest)

- Built ClausePlain, an agentic legal-doc app using **LangChain**, **LlamaIndex**, and **CrewAI** (with LangChain multi-agent fallback).
- Added **LangSmith** observability for traced RAG Q&A and multi-agent analysis runs.
- Implemented document-scoped RAG (chunk → embed → retrieve → grounded answer) with Streamlit UI and Git-based workflow.
