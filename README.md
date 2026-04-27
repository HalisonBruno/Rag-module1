# RAG Module 1 — Document Ingestion Pipeline

Document ingestion module with semantic vector search. Part of a larger intelligent automation system combining RAG + n8n + AI agents.

## What this module does

Takes documents (local PDFs or Google Drive), extracts text, splits into chunks, generates embeddings via OpenAI, and stores them in Supabase with pgvector. Exposes a `search(query)` function that downstream modules use to retrieve relevant context before calling the LLM.

## Stack

- Python 3.11+
- OpenAI `text-embedding-3-small`
- Supabase + pgvector
- Google Drive API (optional)

## Structure

```
rag-module1/
├── config.py                        # centralized configuration
├── ingest.py                        # ingestion entry point
├── test_search.py                   # validates search after ingestion
├── requirements.txt
├── .env.example                     # environment variables template
├── docs/
│   └── samples/                     # place your PDFs here
└── src/
    ├── retriever.py                 # public interface → used by Module 2
    ├── ingestion/
    │   ├── pdf_loader.py            # local PDF extraction
    │   ├── drive_loader.py          # Google Drive download and extraction
    │   └── chunker.py               # token-aware text chunking
    ├── embeddings/
    │   └── openai_embedder.py       # batched embedding generation
    └── vectordb/
        └── supabase_client.py       # insert, search, delete, stats
```

## Setup

### 1. Clone and install

```bash
git clone https://github.com/your-username/rag-module1.git
cd rag-module1

python -m venv .venv

# Linux/Mac
source .venv/bin/activate

# Windows
.venv\Scripts\activate.bat

pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
cp .env.example .env
# fill in your keys
```

| Variable | Where to find |
|---|---|
| `OPENAI_API_KEY` | platform.openai.com → API Keys |
| `SUPABASE_URL` | Supabase → Settings → API → Project URL |
| `SUPABASE_SERVICE_KEY` | Supabase → Settings → API → Secret key |
| `GOOGLE_CREDENTIALS_FILE` | Google Cloud Console → OAuth2 credentials (optional) |

### 3. Create the table in Supabase

In the Supabase dashboard, go to **SQL Editor** and run the SQL inside the `SETUP_SQL` variable in `src/vectordb/supabase_client.py`.

This enables `pgvector`, creates the `documents` table, and sets up the similarity search function.

### 4. Test the connection

```bash
python -c "from src.vectordb.supabase_client import get_stats; print(get_stats())"
# expected: {'total_chunks': 0, 'by_source': {}}
```

## Usage

### Ingest local PDFs

Place files in `docs/samples/` and run:

```bash
python ingest.py --source local
```

### Ingest from Google Drive

```bash
python ingest.py --source drive --folder-id YOUR_FOLDER_ID
```

### Ingest both sources

```bash
python ingest.py --source all --folder-id YOUR_FOLDER_ID
```

### Re-index from scratch

```bash
python ingest.py --source local --reindex
```

### Test the search

```bash
python test_search.py "your question here"
python test_search.py "your question here" --threshold 0.3
python test_search.py "your question here" --top-k 3 --fonte local_pdf
```

## Module 2 interface

```python
from src.retriever import buscar

results = buscar("how to request a reimbursement?", top_k=5)

for r in results:
    print(r["similarity"], r["content"])
```

## Chunking parameters

Configurable in `config.py`:

| Parameter | Default | Description |
|---|---|---|
| `CHUNK_SIZE` | 512 tokens | Size of each chunk |
| `CHUNK_OVERLAP` | 80 tokens | Overlap between chunks |
| `CHUNK_MIN_LENGTH` | 50 chars | Minimum length to keep a chunk |

## Part of a larger project

This is the first module in a series:

- **Module 1** — Ingestion and RAG ← you are here
- Module 2 — LLM query agent
- Module 3 — n8n workflow automation
- Module 4 — External integrations (CRM, ERP, APIs)
- Module 5 — Agent with memory and orchestration
- Final project — Unified system
