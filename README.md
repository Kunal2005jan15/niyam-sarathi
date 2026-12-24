# Niyam Sarathi - basic prototype

Cited Q&A over public PDFs. Says "not found" when evidence is weak.

## Run (Windows, from the project folder)
    cd backend
    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    copy .env.example .env
    :: put public PDFs (PNGRB, OISD, ...) in backend\data\public
    python -m app.ingest
    uvicorn app.main:app --reload
Open http://127.0.0.1:8000

LLM: set LLM_BACKEND=gemini and GEMINI_API_KEY in .env (free key from Google AI Studio).
With LLM_BACKEND=none it shows the best matching passage.
After adding PDFs while the server runs: POST /admin/ingest (or rerun ingest and restart).

## Prototype shortcuts vs the blueprint
SQLite + BM25 (not Postgres/pgvector + embeddings + reranker), plain HTML (not React),
no OCR, voice, web modes, alerts, MCP, login, evals yet.
