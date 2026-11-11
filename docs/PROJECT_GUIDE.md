# ClausePlain — product guide

ClausePlain explains a **user-uploaded legal document** in plain English, then answers questions from that file.

## Journey

1. User uploads a PDF or `.txt` (max **10 MB**, **40 pages**, **25,000 words**).
2. Size and length are checked first.
3. Text is extracted (PyMuPDF). Scanned image PDFs are rejected.
4. A legal-document gate runs. Non-legal files (recipes, essays, etc.) are flagged: **Not a legal document**.
5. Legal files are chunked, embedded (BGE-small), stored in Chroma, and optionally indexed with LlamaIndex.
6. A **three-agent crew** builds the briefing:
   - Scout → type / parties / overview  
   - Analyst → structured JSON (money, deadlines, obligations, …)  
   - Explainer → watch-outs + plain-English glossary  
   (CrewAI when installed; otherwise the same roles via LangChain.)
7. Chat retrieves with LlamaIndex and answers with a LangChain chain (classic Chroma chat if that fails).
8. Optional LangSmith traces show prompts and latency when `LANGSMITH_API_KEY` is set.

## Layout

| Path | Role |
|---|---|
| `app.py` | Streamlit UI |
| `main.py` | `analyze` CLI |
| `src/product/` | Gate, analyzer, chat, workspace |
| `src/agents/` | Multi-agent briefing crew |
| `src/rag/` | LlamaIndex retrieve + LangChain Ask |
| `src/observability/` | LangSmith |
| `src/ingestion/` | PDF/text load + size limits |
| `src/preprocessing/` | Clean + chunk |
| `src/embeddings/` | BGE-small + Chroma |
| `src/llm/` | Classic Groq client + LangChain wrapper |
| `configs/config.yaml` | Models, upload limits, agentic flags |
| `docs/AGENTIC.md` | Interview / resume talking points |

## Limits (change in `configs/config.yaml`)

```yaml
upload:
  max_file_mb: 10
  max_pages: 40
  max_words: 25000
```

## Not legal advice

The product is an explainer. It can miss clauses. Users should not treat output as legal advice.
