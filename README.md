# AI Research Assistant �🔬

RAG-powered chatbot for researchers: upload up to **50 documents** (PDF / DOCX /
TXT / MD), then ask questions and get cited answers strictly from those documents.

## Setup

```bash
# 1. Environment (one-time)
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. API key — free at https://aistudio.google.com/apikey
cp .env.example .env      # then paste your key into .env

# 3. OCR support (optional, for scanned PDFs)
sudo apt install tesseract-ocr poppler-utils
.venv/bin/pip install pytesseract pdf2image

# 4. Run
.venv/bin/uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000

## Architecture

```
Upload ─▶ parse (pypdf/docx [+OCR]) ─▶ chunk (1200 chars, 200 overlap)
       ─▶ embed (text-embedding-004) ─▶ ChromaDB

Question ─▶ embed ─▶ cosine search top-6 chunks
         ─▶ prompt LLM (gemini-2.0-flash) with excerpts
         ─_streamed answer + 🔎 source citations
```

Provider switch: set `PROVIDER=openai` + `OPENAI_API_KEY` in `.env`.
