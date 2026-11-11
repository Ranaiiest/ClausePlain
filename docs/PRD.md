# ClausePlain — Product Requirements Document

## Problem statement

Legal documents (contracts, NDAs, offer letters, court papers) are written in dense jargon. Non-lawyers struggle to find:

- Who the parties are
- What money and deadlines apply
- What they must do (obligations)
- What happens if something goes wrong (conditions, restrictions)
- What technical legal terms actually mean

Existing tools are either full CLM suites (expensive, enterprise) or research labs that depend on labeled datasets (e.g. CUAD). Neither is a simple “upload → understand → ask” product for an individual user.

## Proposed solution

**ClausePlain** is a Streamlit web app where a user uploads one legal PDF/TXT and receives:

1. A plain-English **briefing** built by a small multi-agent crew (Scout → Analyst → Explainer)
2. A grounded **Ask** chat that retrieves with **LlamaIndex** and answers with a **LangChain** chain
3. Optional **LangSmith** traces so every LLM call can be inspected

Inference uses Groq (`openai/gpt-oss-20b` with fallback). Embeddings use local BGE-small + Chroma. No labeled dataset is required on the product path.

**Not legal advice.** The UI and docs state this clearly.

## Why the stack looks this way (job / portfolio)

The product is intentionally built so a resume can honestly list:

| Requirement | How ClausePlain shows it |
|---|---|
| Anthropic / OpenAI-style API or LangChain / LlamaIndex / CrewAI | Groq OpenAI-compatible API + LangChain + LlamaIndex + CrewAI (or LangChain multi-agent on Python 3.14) |
| LLM observability (Langfuse / LangSmith) | LangSmith via `src/observability/langsmith_setup.py` |
| Basic SQL + Git | Git throughout; Chroma metadata queries (SQL-like filters by `contract_id`) |
| MCP | Deferred (not in this release) |

## Core features

### Shipped

| Feature | Description |
|---|---|
| Upload PDF / TXT | Text-extractable PDFs via PyMuPDF; `.txt` supported |
| Size / length limits | Default 10 MB · 40 pages · 25,000 words |
| Legal-document gate | Heuristic rejects recipes, essays, etc. before indexing |
| Multi-agent briefing | CrewAI or LangChain sequential agents → structured JSON |
| Classic fallback | Single-pass Groq analyzer if the crew path fails |
| Briefing UI | Overview, parties, dates, governing law, watch-outs, tabbed detail |
| Ask chat (agentic) | LlamaIndex retrieve → LangChain answer |
| Ask chat (classic) | Chroma retrieve → Groq answer |
| LangSmith | Opt-in tracing with API key |
| Privacy copy | Session processing; excerpts to Groq; no sale of documents |
| Deploy targets | Streamlit Community Cloud + Render (`render.yaml`) |

### Planned / future

| Improvement | Why |
|---|---|
| OCR for scanned PDFs | Many real contracts are image-only |
| Multi-document compare | Diff two offers / NDAs |
| Export briefing (PDF / Markdown) | Share with HR / counsel |
| MCP tools | Job requirement deferred — connect IDE agents to this workspace |
| Stronger structured output validation | Retry on incomplete JSON |
| Citation highlights | Jump from clause card to source passage |

## Success criteria

- Upload a real offer letter / NDA → briefing in under ~1–2 minutes on free Groq
- Non-legal upload → clear **Not a legal document** message
- Oversized file → rejected before LLM spend
- Chat answers cite document facts (amounts, dates) when present
- With LangSmith key set, Ask / analysis traces appear in the LangSmith project
- UI text readable (sufficient contrast on light theme)

## Out of scope (for now)

- Lawyer-grade opinion or jurisdiction-specific advice
- Training / fine-tuning on user documents
- CUAD evaluation lab / batch dataset scoring
- MCP server (next iteration)
- Mobile-native apps
