# ClausePlain — Architecture

Written in plain English so you can explain the system in an interview.

## What the product does

1. User uploads a legal PDF or `.txt`
2. The app checks size/length and that it looks like a legal document
3. Text is cleaned, chunked, and embedded
4. A **multi-agent briefing** extracts parties, money, deadlines, obligations, and jargon
5. User can **Ask** questions; answers come only from retrieved passages in that file

## High-level diagram

```
┌─────────────────────────────────────────────────────────────────┐
│  Streamlit UI (app.py)                                          │
│  Upload → Briefing → Ask                                        │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│  DocumentWorkspace (src/product/workspace.py)                   │
│  load → gate → ingest → analyze | ask                           │
│  Turns on LangSmith when LANGSMITH_API_KEY is set               │
└───┬──────────┬──────────┬──────────┬────────────────────────────┘
    │          │          │          │
    ▼          ▼          ▼          ▼
 ingestion  legal gate  embeddings   agentic OR classic path
 PDF/TXT    cue check   BGE+Chroma   (see below)
```

## Two analysis paths (agentic is default)

Config flag: `agentic.enabled` in `configs/config.yaml` (default **true**).

### Agentic path (portfolio / resume stack)

| Step | Library | What it does |
|---|---|---|
| Observability | **LangSmith** | Traces LangChain LLM calls when `LANGSMITH_API_KEY` + tracing flag are set |
| Analysis crew | **CrewAI** (Python &lt; 3.14) **or** **LangChain multi-agent** | Three roles in order: Scout → Clause Analyst → Risk Explainer |
| Ask retrieval | **LlamaIndex** | Builds an in-memory vector index of the uploaded doc; similarity search for the question |
| Ask answer | **LangChain** LCEL chain | Prompt → Groq chat model → plain-English answer (shows in LangSmith) |

Pipeline labels returned in `AnalyzeResult.pipeline`:

- `crewai` — real CrewAI crew ran
- `langchain-agents` — same three roles via LangChain (used on Python 3.14 or if CrewAI fails)
- `classic` — single-pass analyzer (fallback or when agentic is off)

### Classic path (always kept as fallback)

Chunk → BGE embed → Chroma → multi-query retrieve → **one** Groq JSON call (`src/llm/engine.py` + `DocumentAnalyzer`). Ask uses Chroma + `DocumentChat`.

If the agentic crew or LangChain/LlamaIndex Ask fails, workspace **automatically falls back** to classic so the product still works.

## Data flow (upload → briefing)

```
User PDF/TXT
    │
    ▼
Size / page / word limits          (src/ingestion/limits.py)
    │
    ▼
Extract text                       (pdf_loader.py / document_loader.py)
    │
    ▼
Legal gate (heuristic cues)        (src/product/gate.py)
    │ reject → "Not a legal document"
    ▼
Clean + adaptive chunk             (preprocessing/)
    │
    ▼
Embed + Chroma upsert              (embeddings/)
    │  (+ optional LlamaIndex index for Ask)
    ▼
Retrieve briefing context          (analyzer.gather_context)
    │
    ▼
Multi-agent analysis               (src/agents/crew.py)
    │  Scout → Analyst → Explainer
    ▼
Parse → DocumentAnalysis           (product/parser.py)
    │
    ▼
Briefing UI                        (app.py)
```

## Data flow (Ask chat — agentic)

```
User question
    │
    ▼
LlamaIndex retrieve top passages   (src/rag/llamaindex_retriever.py)
    │
    ▼
LangChain prompt + Groq LLM        (src/rag/langchain_chat.py)
    │  (LangSmith traces this chain)
    ▼
Answer in Streamlit chat
```

## Module map

| Path | Role |
|---|---|
| `app.py` | Streamlit pages, session state, upload |
| `main.py` | CLI `analyze` entry |
| `configs/config.yaml` | Models, limits, `agentic` + `observability` flags |
| `src/product/` | Gate, analyzer, chat, workspace, prompts, schemas |
| `src/agents/crew.py` | CrewAI or LangChain 3-agent analysis |
| `src/rag/` | LlamaIndex retrieve + LangChain Ask chain |
| `src/llm/langchain_llm.py` | LangChain `ChatOpenAI` → Groq |
| `src/llm/engine.py` | Classic OpenAI-compatible Groq client |
| `src/observability/` | LangSmith env setup |
| `src/ingestion/` | PDF/text load + limits |
| `src/preprocessing/` | Clean + chunk |
| `src/embeddings/` | Sentence-Transformers + Chroma |
| `src/ui/` | Theme + status helpers |

## Tech stack

| Layer | Technology | Why |
|---|---|---|
| UI | Streamlit | Fast product UI |
| LLM | Groq `openai/gpt-oss-20b` (+ `120b` fallback) | Free key, fast open model |
| Agent orchestration | CrewAI **or** LangChain sequential agents | Multi-agent briefing |
| RAG frameworks | LlamaIndex (retrieve) + LangChain (answer) | Resume-relevant stack |
| Observability | LangSmith | Trace prompts, latency, failures |
| Embeddings | `BAAI/bge-small-en-v1.5` (CPU) | Local, no GPU |
| Vector store | ChromaDB (+ LlamaIndex in-memory for Ask) | Simple persistence |
| Config | YAML + Pydantic + `.env` | Typed settings; secrets stay out of git |

## Python / CrewAI note

Modern **CrewAI** does not install on **Python 3.14**. Recommended local setup for the full crew:

```bash
python3.11 -m venv .venv
```

On 3.14 the product still runs agentically via the LangChain Scout → Analyst → Explainer chain. That is intentional, not a broken install.

## LangSmith setup

In `.env`:

```bash
LANGCHAIN_TRACING_V2=true
LANGSMITH_API_KEY=lsv2_...
LANGCHAIN_PROJECT=clauseplain
```

Then open [smith.langchain.com](https://smith.langchain.com/) and watch Ask / analysis runs.

## Session / navigation wiring

Streamlit radio uses `key="nav"`. After analysis we set `pending_nav` and apply it in `_init_state()` **before** the radio is created (avoids SessionState API errors).

## Security / privacy

- Documents live on the host / session temp files
- Only retrieved excerpts go to Groq
- API keys via `.env` or Streamlit secrets — never committed
- Not a substitute for legal counsel
