# ClausePlain

**Understand any legal document in plain English — with every answer grounded in your file.**

Upload a contract, offer letter, NDA, lease, or court notice. ClausePlain gives you a structured briefing (parties, money, dates, obligations, watch-outs) and lets you ask follow-up questions that are answered only from your document, with citations.

![Live Demo](https://img.shields.io/badge/Live%20Demo-Vercel-black?logo=vercel)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-15-000000?logo=nextdotjs)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![LangSmith](https://img.shields.io/badge/Traced%20with-LangSmith-1C3C3C)

> ⚠️ ClausePlain is an explainer, not a lawyer. Output is informational only and is not legal advice.

---

## Table of contents

- [Core features](#core-features)
- [Screenshots](#screenshots)
- [Live demo](#live-demo)
- [Eval results](#eval-results)
- [Tech stack](#tech-stack)
- [Run locally](#run-locally)

---

## Core features

| Feature | Why it beats pasting into ChatGPT / Gemini / Claude |
|---|---|
| **Grounded Q&A with citations** | Every answer comes only from your document with clickable source passages; a general chatbot freely blends in outside knowledge. |
| **Refuses instead of guessing** | If the document doesn't say it, ClausePlain says so; a general chatbot tends to produce a confident-sounding guess. |
| **Verified numbers and dates** | Every extracted amount, date, and quote is checked against the source text and dropped if it isn't there; a chatbot's figures go unchecked. |
| **Structured legal briefing** | One click gives parties, money, deadlines, obligations, and watch-outs in a fixed layout, with no prompt engineering. |
| **Whole-document coverage** | Long PDFs are chunked and retrieved section by section, so clauses buried on page 30 aren't lost to a context window. |
| **Legal-document gate** | Recipes, blogs, and READMEs are rejected before any model call, so it stays a focused tool instead of a generic chatbot. |
| **Prompt-injection protection** | Hidden instructions inside an uploaded file are stripped before the model sees them; a plain chat window passes them straight through. |
| **Private, browser-side parsing** | PDFs are parsed in your browser and only relevant excerpts reach the model; uploaded sessions are auto-deleted after 24 hours. |
| **Runs fully offline** | Swap Groq for a local Ollama model and no document text leaves your machine, which a hosted chatbot can't offer. |
| **Measured, not vibes** | An eval suite and LangSmith traces score accuracy, groundedness, and refusals on every prompt change; a chatbot gives you no such numbers. |

---

## Screenshots



| Upload & legal check | Briefing & grounded Q&A |
|---|---|
| ![Upload screen](assets/sc1.png) | ![Briefing and Q&A screen](assets/sc2.png) |

---

## Live demo

**👉 [clauseplain on Vercel](https://YOUR-VERCEL-URL.vercel.app)**

- Production runs Groq (`openai/gpt-oss-20b`, with `120b` as a fallback) and Supabase `pgvector` storage.
- Try it with the sample documents in [`eval/fixtures/docs/`](eval/fixtures/docs/), for example `nda_acme.txt` or `offer_letter_riya.txt`.
- Limits: 10 MB, 40 pages, 25,000 words per document. Text-based PDFs and `.txt` files only (no scanned images).

---

## Eval results

Measured on a hand-built corpus of **12 documents** in [`eval/fixtures/`](eval/fixtures/): 8 legal documents (NDA, MSA, SOW, DPA, lease, employment agreement, offer letter, court notice) and 4 non-legal distractors (recipe, blog post, news article, product README), with 11 question/answer pairs.

| Area | Metric | Score |
|---|---|---|
| Legal gate | Precision / Recall / F1 | **100% / 100% / 100%** |
| Retrieval | Hit@5 / MRR | **100% / 1.000** |
| Extraction | Field accuracy (parties, money, dates) | **96.9%** |
| Q&A | Groundedness | **81.2%** |
| Q&A | Refusal accuracy on unanswerable questions | 50.0% |
| Latency | Briefing p50 / p95 | 51.2s / 70.5s |
| Latency | Ask p50 / p95 | 1.4s / 1.9s |

Live metrics were measured locally with Ollama `qwen2.5:7b`, prompt `v1`. Groq is faster in production. Full report: [`eval/results/latest.md`](eval/results/latest.md).

**Next target:** raise refusal accuracy above 80% by using LangSmith traces to find missed refusals and comparing prompt versions as experiments.

```bash
python eval/run_eval.py                            # offline: legal gate + retrieval (no LLM needed)
python eval/run_eval.py --live --provider ollama   # live: extraction, groundedness, refusal, latency
python eval/langsmith_experiment.py --provider ollama  # same corpus as LangSmith experiments
```

---

## Tech stack

| Layer | Technology | Why |
|---|---|---|
| Frontend | Next.js, React, Tailwind CSS, `pdfjs-dist` | Browser-side PDF parsing keeps uploads small and private |
| API | FastAPI, Server-Sent Events | One codebase for local dev and Vercel serverless, with streamed answers |
| LLMs | Groq (`gpt-oss-20b` / `120b`) · Ollama (`qwen2.5:7b`) | Fast hosted inference in production, fully offline locally |
| Retrieval | Custom chunker + hash / OpenAI / Ollama embeddings | Lightweight; no PyTorch in the serverless bundle |
| Storage | Supabase `pgvector` (in-memory fallback) | Persistent, tenant-scoped vectors with 24-hour auto-cleanup |
| Guardrails | Custom input gate, injection scrub, citation verifier, refusal policy | Rules I control and can test, not a black box |
| Observability | LangSmith SDK (traces + experiments) | Debug ungrounded answers and compare prompt versions |
| Quality | `pytest`, `ruff`, GitHub Actions | Tests, lint, offline eval, and the web build run on every push |

LangChain and LlamaIndex were evaluated and deliberately left out. They duplicated retrieval and LLM code that already existed, without a measured quality gain.

---

## Run locally

### Prerequisites

- Python 3.11+
- Node.js 18+
- **One** LLM option:
  - [Ollama](https://ollama.com) with `ollama pull qwen2.5:7b` (free, offline), **or**
  - a [Groq API key](https://console.groq.com/keys)

### 1. Clone and configure

```bash
git clone <your-repo-url> clauseplain
cd clauseplain
cp .env.example .env
```

This single root `.env` configures both the API and the web UI. There is no separate `web/.env.local`. Edit it and set the options you need:

```bash
LLM_PROVIDER=ollama                            # or: groq
GROQ_API_KEY=gsk_...                           # only if using Groq
NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000 # where the UI finds the API locally
LANGSMITH_API_KEY=lsv2_...                     # optional: enables tracing
SUPABASE_URL=...                               # optional: persistent storage (run supabase/schema.sql first)
SUPABASE_SECRET_KEY=...                        # optional
```

With nothing optional set, the app runs with Ollama, in-memory storage, and tracing off. If you change `NEXT_PUBLIC_API_BASE_URL`, restart `npm run dev` to pick it up.

### 2. Start the backend

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn api.main:app --reload --port 8000
```

Check it at <http://127.0.0.1:8000/health>.

### 3. Start the frontend

```bash
cd web
npm install
npm run dev
```

Open **<http://localhost:3000>** and upload a document.

### 4. Tests and lint

```bash
pytest -q
ruff check src api eval tests
cd web && npm run build
```

---
