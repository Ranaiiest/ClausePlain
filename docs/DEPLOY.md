# Deploy ClausePlain

Inference is **Groq GPT-OSS 20B** via `GROQ_API_KEY`. Key: [https://console.groq.com/keys](https://console.groq.com/keys).

## Streamlit Community Cloud (recommended)

1. Push to GitHub (`.env`, `.venv`, and `data/processed` are gitignored).
2. [share.streamlit.io](https://share.streamlit.io) → New app → `app.py`.
3. Secrets:

```toml
GROQ_API_KEY = "gsk_..."
```

`runtime.txt` requests Python 3.11. First boot downloads the embedding model.

If memory is tight, use Render with **2 GB RAM**.

## Render

Use `render.yaml`. Set `GROQ_API_KEY`. Start command is already configured.

## Do not

- Commit `.env`
- Expect Llama 3.x Groq IDs to work on a free personal key
- Upload scanned image PDFs (no OCR)
- Exceed 10 MB / 40 pages / 25,000 words (configured in `configs/config.yaml`)
