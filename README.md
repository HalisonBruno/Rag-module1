# Módulo 1 — Ingestão e RAG

Pipeline completo de ingestão de documentos com busca vetorial.  
**Stack:** Python · OpenAI Embeddings · Supabase pgvector

---

## Estrutura

```
rag-module1/
├── config.py                        # todas as configurações centralizadas
├── ingest.py                        # entry point da ingestão
├── test_search.py                   # testa a busca após ingestão
├── requirements.txt
├── .env.example                     # copie para .env e preencha
├── docs/
│   └── samples/                     # coloque seus PDFs aqui para testar
└── src/
    ├── retriever.py                 # ← interface pública (usa no Módulo 2)
    ├── ingestion/
    │   ├── pdf_loader.py            # extração de PDFs locais
    │   ├── drive_loader.py          # download e extração do Google Drive
    │   └── chunker.py               # divisão em chunks com contagem de tokens
    ├── embeddings/
    │   └── openai_embedder.py       # geração de embeddings em batch
    └── vectordb/
        └── supabase_client.py       # insert, search, delete, stats
```

---

## Setup (passo a passo)

### 1. Instalar dependências

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configurar variáveis de ambiente

```bash
cp .env.example .env
# edite o .env com suas chaves
```

### 3. Criar a tabela no Supabase

1. Acesse [app.supabase.com](https://app.supabase.com) → seu projeto → **SQL Editor**
2. Cole e execute o conteúdo de `SETUP_SQL` em `src/vectordb/supabase_client.py`

O SQL vai:
- Habilitar a extensão `pgvector`
- Criar a tabela `documents` com coluna `vector(1536)`
- Criar índice HNSW para busca rápida
- Criar a função `search_documents`

### 4. (Opcional) Configurar Google Drive

1. Acesse [console.cloud.google.com](https://console.cloud.google.com)
2. Crie um projeto → habilite a **Google Drive API**
3. Crie credenciais OAuth2 do tipo "Desktop app"
4. Baixe o `credentials.json` e coloque na raiz do projeto
5. Na primeira execução, um browser vai abrir para autenticação

---

## Uso

### Ingerir PDFs locais

```bash
# coloque PDFs em ./docs/samples e rode:
python ingest.py --source local
```

### Ingerir do Google Drive

```bash
# pegue o folder_id da URL do Drive:
# https://drive.google.com/drive/folders/FOLDER_ID_AQUI
python ingest.py --source drive --folder-id 1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs
```

### Ingerir ambas as fontes

```bash
python ingest.py --source all --folder-id SEU_FOLDER_ID
```

### Reindexar (apaga e reinicia)

```bash
python ingest.py --source local --reindex
```

### Testar a busca

```bash
python test_search.py "como solicitar reembolso?"
python test_search.py "política de férias" --top-k 3
python test_search.py "onboarding" --fonte local_pdf --threshold 0.6
```

---

## Interface para o Módulo 2

O Módulo 2 só precisa desta importação:

```python
from src.retriever import buscar

# busca simples
resultados = buscar("como solicitar reembolso?", top_k=5)

# cada resultado tem:
# {
#   "content":    "trecho do documento...",
#   "similarity": 0.92,
#   "metadata":   { "filename": "manual.pdf", "source": "local_pdf", ... }
# }

# montar contexto para o LLM
contexto = "\n---\n".join([r["content"] for r in resultados])
```

---

## Parâmetros de chunking (config.py)

| Parâmetro | Valor padrão | Quando ajustar |
|---|---|---|
| `CHUNK_SIZE` | 512 tokens | Aumente para docs longos e densos; reduza para respostas mais precisas |
| `CHUNK_OVERLAP` | 80 tokens | Aumente se as respostas estiverem cortando contexto importante |
| `CHUNK_MIN_LENGTH` | 50 chars | Aumente para descartar mais ruído |

---

## Próximo passo

Com o índice funcionando, passe para o **Módulo 2 — Agente de consulta com LLM**,  
que vai receber a função `buscar()` e construir respostas usando Claude/OpenAI.
