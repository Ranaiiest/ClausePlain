# ClausePlain — Agent Memory / Decision Log

Living context for humans and other AI agents. Newest entries at the bottom of each section when possible; keep decisions durable.

---

## Product identity

- **Name:** ClausePlain
- **One-liner:** Upload a legal document → plain-English briefing → grounded Q&A
- **Not:** CUAD evaluation lab, lawyer replacement, OCR scanner (yet)
- **Repo:** `contract-intelligence-platform`
- **Entry points:** `streamlit run app.py` · `python main.py analyze <file>`

---

## Current architecture (summary)

User upload only. Default **agentic** path:

limits → extract → legal gate → clean/chunk → BGE+Chroma (+ LlamaIndex index) → retrieve context → **multi-agent analysis** (CrewAI or LangChain Scout→Analyst→Explainer) → Briefing UI.

**Ask:** LlamaIndex retrieve → LangChain chain (LangSmith-traced when key set). Classic single-pass analyzer/chat remains as automatic fallback.

Default LLM: `openai/gpt-oss-20b` on Groq (`GROQ_API_KEY`). Fallback: `openai/gpt-oss-120b` on rate limit / 404.

Upload defaults: **10 MB · 40 pages · 25,000 words** (`configs/config.yaml` → `upload:`).

See also: `docs/AGENTIC.md`, `docs/architecture.md`.

---

## Major decisions

| Decision | Choice | Why |
|---|---|---|
| Drop CUAD from product path | Removed dataset, eval UI, 41-clause loop | Large dataset made product slow; users want their own docs |
| Hosted LLM vs local Ollama | Groq API | Deployable without GPU; free developer key |
| Model ID | `openai/gpt-oss-20b` | Llama 3.x often **enterprise-only** (404 on personal `gsk_` keys); GPT-OSS is fast (~1000 t/s) |
| JSON mode on Groq GPT-OSS | **Off** (`use_json_response_format: false`) | `response_format=json_object` caused empty `failed_generation` / multi-minute hangs |
| Rate-limit handling | Switch model immediately on 429 | Sleeping/backoff burned UX and looked like “1 clause forever” |
| Analysis shape | Single structured LLM call | Old 41× clause loop exhausted free TPD |
| Legal gate | Heuristic keyword cues first | Cheap reject of recipes/essays before embed/LLM |
| Hosting | Streamlit Cloud first, Render second | One secret; Vercel WSGI stub not suitable for Streamlit |
| UI theme | Forced **light** base + custom cream/sidebar CSS | Streamlit dark mode painted white text on cream → invisible |
| Agentic stack | LangChain + LlamaIndex + CrewAI + LangSmith | Resume requirements; classic path kept as fallback |
| CrewAI on Python 3.14 | LangChain sequential agents with same 3 roles | Modern CrewAI has no 3.14 wheels; product stays agentic |
| Observability | Opt-in LangSmith via env | Works without key; traces when `LANGSMITH_API_KEY` set |
| MCP | Deferred | Explicitly out of this iteration |

---

## Blockers faced & how we fixed them

### 1. Groq Llama models 404
- **Symptom:** `llama-3.3-70b-versatile` / `llama-3.1-8b-instant` return model_not_found for free keys
- **Fix:** Default + fallbacks to GPT-OSS 20B/120B

### 2. “Clause extraction takes forever”
- **Causes:** JSON mode failures + retry loops + daily token quota (TPD) → 429 with long sleeps
- **Fix:** Disable API JSON mode; prompt+parser only; on 429 switch model without long sleep; smaller retrieval (`top_k`)

### 3. Streamlit torchvision watcher spam
- **Symptom:** Terminal flooded with `ModuleNotFoundError: torchvision` while watching HF vision modules
- **Fix:** `.streamlit/config.toml` → `fileWatcherType = "none"`

### 4. False error after successful analysis (Oct 2026)
- **Symptom:** Briefing/Ask work, but UI shows `Could not read this file` +  
  `st.session_state.nav cannot be modified after the widget with key nav is instantiated`
- **Root cause:** Radio widget created with `key="nav"`, then `_run_upload` assigned `st.session_state.nav = "Briefing"` in the **same** run. That `StreamlitAPIException` was caught by a broad `except Exception` and mislabeled as a file read failure.
- **Fix:** Set `pending_nav` instead; apply it in `_init_state()` **before** the radio is instantiated; then `st.rerun()`

### 5. Invisible fonts (metrics, tabs, chat, sidebar captions)
- **Symptom:** Light/white text on cream main pane; faint sidebar captions
- **Root cause:** Streamlit auto/dark theme text colors + incomplete CSS overrides
- **Fix:** `[theme] base = "light"` in config.toml; stronger CSS for metrics, tabs, chat markdown, sidebar muted text (`src/ui/theme.py`)

### 6. Temp filenames in UI (`tmp9zzomwht`)
- **Symptom:** Sidebar/title showed NamedTemporaryFile stem
- **Fix:** Write upload into `clauseplain_*` temp dir using sanitized original filename stem

---

## What was removed (pruning)

Intentionally deleted from the product tree (do not resurrect without a reason):

- CUAD JSON / train-test splits / category CSVs as product inputs
- `src/pipeline`, `knowledge`, `evaluation`, `extraction`, `output`, `prompts` (old clause-loop stack)
- Empty `scripts/`, `vercel.json` (wrong deploy path for Streamlit)
- Demo/export CUAD snapshots under `data/demo`, `data/exports`

Still present for docs/screenshots: `src/assets/sc1.png`, `sc2.png`.

---

## Key files to touch first

| Task | File(s) |
|---|---|
| UI / nav / upload | `app.py` |
| Colors / contrast | `src/ui/theme.py`, `.streamlit/config.toml` |
| Limits | `configs/config.yaml`, `src/ingestion/limits.py` |
| Briefing schema / prompts | `src/product/schemas.py`, `prompts.py`, `analyzer.py` |
| Multi-agent analysis | `src/agents/crew.py` |
| LlamaIndex / LangChain Ask | `src/rag/llamaindex_retriever.py`, `langchain_chat.py` |
| LangSmith | `src/observability/langsmith_setup.py` |
| Legal reject | `src/product/gate.py` |
| Groq client | `src/llm/engine.py`, `src/llm/langchain_llm.py` |
| Secrets | `.env` / Streamlit secrets `GROQ_API_KEY`, optional `LANGSMITH_API_KEY` |

---

## Env / deploy cheat sheet

```bash
# Local (prefer 3.11 for real CrewAI)
cp .env.example .env   # GROQ_API_KEY=gsk_...  (+ optional LangSmith vars)
streamlit run app.py
pytest tests/ -q       # live Groq smoke only if key set
```

Streamlit Cloud secrets:

```toml
GROQ_API_KEY = "gsk_..."
# optional:
# LANGCHAIN_TRACING_V2 = "true"
# LANGSMITH_API_KEY = "lsv2_..."
# LANGCHAIN_PROJECT = "clauseplain"
```

Python: `runtime.txt` → 3.11.x (best for CrewAI). First boot downloads BGE-small (~130MB). Prefer ≥1–2 GB RAM if embeddings OOM.

---

## Testing notes

- Unit tests: gate, parser, limits, chunker, cleaner, LLM engine (mocked)
- `tests/test_live_smoke.py` skipped without `GROQ_API_KEY`
- After UI/CSS changes: restart Streamlit (config.toml + theme cache)

---

## Changelog (agent sessions)

### 2026-09 — Product pivot
- Rebuilt as user-upload ClausePlain; removed CUAD product dependency
- Groq GPT-OSS; structured briefing + RAG chat
- Docs: README, DEPLOY, PROJECT_GUIDE

### 2026-09/10 — Prune
- Deleted unused CUAD modules/data; cleaned `.gitignore` (stop ignoring `docs/`)

### 2026-10-25 — UI bugfix + docs pack
- Fixed `pending_nav` session-state crash / false “Could not read this file”
- Forced light theme + high-contrast CSS (metrics, tabs, chat, sidebar)
- Preserve original upload filename for titles
- Filled `docs/PRD.md`, `docs/architecture.md`, `docs/memory.md`
- Guidelines: follow `docs/rules.md` (simplicity, surgical changes)

### 2026-10-25 — Home contrast pass 2
- Sidebar `code` (model name): dark ink on light chip (was cream-on-white)
- Sidebar **Start over**: force dark label on button children (sidebar text rules were painting them white)
- Hero H1: white on dark gradient; stop blanket `stMain div { color: ink }` which fought `.hero`

### 2026-11-11 — Agentic portfolio stack
- Added LangChain Groq wrapper, LlamaIndex Ask retrieval, LangChain Ask chain
- Added multi-agent analysis: CrewAI when available, else LangChain Scout→Analyst→Explainer
- Added LangSmith setup (`configure_langsmith` in workspace init)
- Config blocks: `agentic`, `observability`; sidebar status + briefing pipeline caption
- Docs: architecture, PRD, AGENTIC.md, memory, README updated in plain English
- Note: `docs/` may be gitignored locally — keep copies in sync if publishing docs

---

## Open risks / known gaps

- Scanned/image PDFs still unsupported (no OCR)
- Free Groq TPD can still exhaust; UX message could be clearer
- Heuristic legal gate can false-negative atypical legal letters
- Corporate SSL helper (`ssl_certs.py`) regenerates PEM under `data/processed/` (gitignored)
- MCP not implemented yet (intentional)
- CrewAI unavailable on Python 3.14 — LangChain agents cover the same roles
